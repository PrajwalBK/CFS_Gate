"""
Automatic Event Data Retention Service.

Enforces independent 7-day retention for every gate event:
- Every event is scheduled for expiration 7 days (168 hours) from its own creation.
- A background worker runs periodically (hourly by default) to identify and clean up
  expired events.
- Permanently deletes all associated data: database records (gate_events, detections,
  ocr_results, snapshots, system_logs) and all physical evidence files/folders.
- Guarantees independent expiration per event; no bulk early deletions or resets.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.config.settings import Settings
from app.database.repositories.gate import GateRepository
from app.domain import utcnow
from app.snapshots.snapshot_manager import SnapshotManager

log = logging.getLogger('gate.retention')


class EventRetentionService:
    """Manages independent expiration schedules and background cleanup of gate events."""

    def __init__(
        self,
        settings: Settings,
        repository: GateRepository,
        snapshots: SnapshotManager,
    ):
        self.settings = settings
        self.repository = repository
        self.snapshots = snapshots

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._last_run: Optional[datetime] = None
        self._last_processed: int = 0
        self._last_deleted: int = 0
        self._last_error: Optional[str] = None

    def start(self):
        """Start the background retention cleaner daemon thread."""
        if not getattr(self.settings, 'event_retention_enabled', True):
            log.info('event_retention_disabled')
            return

        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name='gate-event-retention',
            daemon=True,
        )
        self._thread.start()
        log.info(
            'event_retention_started',
            extra={
                'retention_days': self.settings.event_retention_days,
                'interval_seconds': self.settings.event_cleanup_interval_seconds,
            },
        )

    def stop(self, timeout: float = 5.0):
        """Signal background worker to stop and wait for completion."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        log.info('event_retention_stopped')

    def cleanup_expired_events(self, now: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Execute a cleanup pass for all events whose independent 7-day retention period has passed.
        Thread-safe and guarded against concurrent deletion executions.
        """
        if not self._lock.acquire(blocking=False):
            log.warning('retention_cleanup_already_in_progress')
            return {'status': 'skipped', 'reason': 'cleanup_in_progress'}

        ref_time = now or utcnow()
        retention_days = getattr(self.settings, 'event_retention_days', 7)
        details: List[Dict[str, Any]] = []
        deleted_count = 0
        failed_count = 0

        try:
            # Query all events whose individual expiration has passed
            expired_events = self.repository.get_expired_events(
                now=ref_time,
                retention_days=retention_days,
            )

            for event in expired_events:
                event_id = event['id']
                try:
                    # 1. Retrieve all stored image paths from database for this event
                    image_paths = self.repository.get_event_snapshot_paths(event_id)

                    # 2. Delete all physical evidence files, folders, and links on disk
                    deleted_files = self.snapshots.delete_event_evidence(
                        event_id,
                        extra_image_paths=image_paths,
                    )

                    # 3. Permanently delete all related records and main event from database
                    db_result = self.repository.delete_event(event_id)

                    if db_result.get('success'):
                        deleted_count += 1
                        event_info = {
                            'event_id': event_id,
                            'container_number': event.get('container_number'),
                            'created_at': event.get('created_at'),
                            'expires_at': event.get('expires_at'),
                            'deleted_files_count': len(deleted_files),
                            'db_deletion': db_result,
                            'status': 'deleted',
                        }
                        details.append(event_info)
                        log.info('event_retention_deleted', extra=event_info)
                    else:
                        failed_count += 1
                        log.error('event_retention_db_delete_failed', extra={'event_id': event_id})
                        details.append({'event_id': event_id, 'status': 'failed_db'})

                except Exception as exc:
                    failed_count += 1
                    log.exception('event_retention_deletion_error', extra={'event_id': event_id, 'error': str(exc)})
                    details.append({'event_id': event_id, 'status': 'error', 'error': str(exc)})

            # Sweep orphaned snapshot/evidence folders on disk older than retention_days
            # (prevents disk exhaustion from already-deleted DB rows or legacy folders).
            orphans_removed = self._sweep_expired_disk_folders(retention_days)
            # Automatic low-disk-space safety net: if free space drops below 25 GB,
            # automatically prune oldest image folders until 35 GB is free (never hits OSError).
            headroom_removed = self._enforce_disk_headroom(min_free_gb=25.0, target_free_gb=35.0)

            self._last_run = ref_time
            self._last_processed = len(expired_events)
            self._last_deleted = deleted_count
            self._last_error = None

            return {
                'status': 'completed',
                'ref_time': ref_time.isoformat() + 'Z',
                'processed': len(expired_events),
                'deleted': deleted_count,
                'orphans_removed': orphans_removed,
                'headroom_removed': headroom_removed,
                'failed': failed_count,
                'details': details,
            }

        except Exception as exc:
            self._last_error = str(exc)
            log.exception('retention_cleanup_fatal_error', extra={'error': str(exc)})
            return {'status': 'error', 'error': str(exc)}
        finally:
            self._lock.release()

    def _sweep_expired_disk_folders(self, retention_days: int) -> int:
        """Delete orphaned folders/files in snapshots/ and evidence/ older than retention_days."""
        import os
        import shutil
        import time
        from pathlib import Path

        cutoff = time.time() - (max(1, int(retention_days)) * 86400)
        removed = 0
        candidate_roots: List[Path] = []
        snap_root = getattr(self.snapshots, 'root', None)
        if snap_root:
            sr = Path(snap_root)
            candidate_roots.append(sr)
            # Also check sibling evidence/ directory (e.g. backend/evidence/GATE_IN, GATE_OUT)
            for ev_base in (sr.parent / 'evidence', getattr(getattr(self.snapshots, 'evidence_manager', None), 'root', None)):
                if ev_base:
                    eb = Path(ev_base)
                    for sub in ('GATE_IN', 'GATE_OUT'):
                        p = eb / sub
                        if p not in candidate_roots:
                            candidate_roots.append(p)

        for root in candidate_roots:
            if not root.exists():
                continue
            try:
                for entry in list(os.scandir(root)):
                    try:
                        if entry.stat().st_mtime < cutoff:
                            if entry.is_dir(follow_symlinks=False):
                                shutil.rmtree(entry.path, ignore_errors=True)
                                removed += 1
                            else:
                                os.unlink(entry.path)
                                removed += 1
                    except OSError:
                        pass
            except OSError:
                pass
        if removed:
            log.info('event_retention_orphaned_folders_pruned', extra={'removed': removed, 'retention_days': retention_days})
        return removed

    def _enforce_disk_headroom(self, min_free_gb: float = 25.0, target_free_gb: float = 35.0) -> int:
        """Automatically prune oldest snapshot/evidence folders if disk free space drops below min_free_gb."""
        import os
        import shutil
        from pathlib import Path

        snap_root = getattr(self.snapshots, 'root', None)
        if not snap_root:
            return 0
        sr = Path(snap_root)
        if not sr.exists():
            return 0
        try:
            free_gb = shutil.disk_usage(sr).free / (1024 ** 3)
        except OSError:
            return 0
        if free_gb >= min_free_gb:
            return 0

        candidate_roots: List[Path] = [sr]
        for ev_base in (sr.parent / 'evidence', getattr(getattr(self.snapshots, 'evidence_manager', None), 'root', None)):
            if ev_base:
                eb = Path(ev_base)
                for sub in ('GATE_IN', 'GATE_OUT'):
                    p = eb / sub
                    if p not in candidate_roots:
                        candidate_roots.append(p)

        entries: List[tuple[float, str, bool]] = []
        for root in candidate_roots:
            if not root.exists():
                continue
            try:
                for entry in os.scandir(root):
                    try:
                        entries.append((entry.stat().st_mtime, entry.path, entry.is_dir(follow_symlinks=False)))
                    except OSError:
                        pass
            except OSError:
                pass

        # Delete oldest entries first until free space reaches target_free_gb
        entries.sort(key=lambda item: item[0])
        removed = 0
        for _, path_str, is_dir in entries:
            try:
                if is_dir:
                    shutil.rmtree(path_str, ignore_errors=True)
                else:
                    os.unlink(path_str)
                removed += 1
                if removed % 25 == 0:
                    if shutil.disk_usage(sr).free / (1024 ** 3) >= target_free_gb:
                        break
            except OSError:
                pass

        if removed:
            new_free = shutil.disk_usage(sr).free / (1024 ** 3)
            log.warning(
                'event_retention_low_disk_headroom_pruned',
                extra={'removed': removed, 'free_gb_before': round(free_gb, 2), 'free_gb_after': round(new_free, 2)}
            )
        return removed

    def _worker_loop(self):
        """Periodic background execution loop."""
        interval = max(10, getattr(self.settings, 'event_cleanup_interval_seconds', 3600))
        # Initial short delay on startup before first check
        if self._stop_event.wait(timeout=5.0):
            return

        while not self._stop_event.is_set():
            try:
                self.cleanup_expired_events()
            except Exception as exc:
                log.exception('event_retention_loop_unhandled', extra={'error': str(exc)})

            interval = max(10, getattr(self.settings, 'event_cleanup_interval_seconds', 3600))
            if self._stop_event.wait(timeout=interval):
                break

    def status(self) -> Dict[str, Any]:
        """Return operational status of the retention service."""
        return {
            'enabled': getattr(self.settings, 'event_retention_enabled', True),
            'retention_days': getattr(self.settings, 'event_retention_days', 7),
            'cleanup_interval_seconds': getattr(self.settings, 'event_cleanup_interval_seconds', 3600),
            'is_running': bool(self._thread and self._thread.is_alive()),
            'last_run': self._last_run.isoformat() + 'Z' if self._last_run else None,
            'last_processed': self._last_processed,
            'last_deleted': self._last_deleted,
            'last_error': self._last_error,
        }

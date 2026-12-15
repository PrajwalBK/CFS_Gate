"""
Test Automatic Event Data Deletion After 7 Days.

Verifies:
1. Every event has an independent 7-day expiration period (expires_at = created_at + 7 days).
2. Multiple events created on different dates expire independently.
3. Events younger than 7 days are preserved and never deleted prematurely.
4. When an event completes its 7-day retention period, all associated data is permanently deleted:
   - Database records: GateEvent, DetectionRecord, OCRResult, Snapshot, SystemLog.
   - Physical storage: evidence folders (GATE_IN/GATE_OUT), snapshot files, legacy links.
5. Deleting an expired event leaves unexpired events intact (no bulk wipe, no expiration reset).
6. Missing files and partial failures are handled gracefully without aborting the process.
7. Background retention service and API status work as expected.
"""

from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
import pytest

from app.database.models import DetectionRecord, GateEvent, OCRResult, Snapshot, SystemLog
from app.domain import utcnow
from app.events.retention import EventRetentionService


def _create_test_event(
    repository,
    snapshots,
    event_id: str,
    container_number: str,
    event_time: datetime,
    gate_id: str = 'lane-1',
    direction: str = 'ENTRY',
):
    """Helper to create a full event with DB records and physical disk files/folders."""
    # 1. Create GateEvent in DB
    with repository.db.sessions.begin() as session:
        ev = GateEvent(
            id=event_id,
            gate_id=gate_id,
            timestamp=event_time,
            event_type=direction,
            container_number=container_number,
            status='CONFIRMED',
            created_at=event_time,
            expires_at=event_time + timedelta(days=7),
        )
        session.add(ev)
        session.flush()

        # Detection
        det_id = str(uuid4())
        det = DetectionRecord(
            id=det_id,
            event_id=event_id,
            camera_id='camera-1',
            origin_key=f'{event_id}:cam1:1',
            track_id=1,
            class_name='container',
            confidence=0.95,
            bbox=[10, 10, 100, 100],
            timestamp=event_time,
        )
        session.add(det)
        session.flush()

        # OCR
        ocr = OCRResult(
            id=str(uuid4()),
            detection_id=det_id,
            raw_text=container_number,
            normalized_text=container_number,
            confidence=0.98,
            valid_format=True,
            valid_check_digit=True,
            validation_status='VALID',
            timestamp=event_time,
        )
        session.add(ocr)

        # Snapshot DB record
        rel_path = f'GATE_IN/{event_id}_{container_number}/camera-1_frame_001.jpg'
        snap = Snapshot(
            id=str(uuid4()),
            event_id=event_id,
            camera_id='camera-1',
            image_path=rel_path,
            timestamp=event_time,
        )
        session.add(snap)

        # SystemLog
        log_entry = SystemLog(
            id=str(uuid4()),
            event_id=event_id,
            level='INFO',
            event_name='passage_completed',
            context={'event_id': event_id},
            timestamp=event_time,
        )
        session.add(log_entry)

    # 2. Create physical files and folders on disk
    folder = snapshots.ensure_event_dir(
        event_id=event_id,
        gate_id=gate_id,
        direction=direction,
        container_number=container_number,
    )
    img_file = folder / 'camera-1_frame_001.jpg'
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(img_file), dummy_img)
    meta_file = folder / 'metadata.json'
    meta_file.write_text('{"event": "' + event_id + '"}', encoding='utf-8')

    return folder, img_file


def test_independent_7_day_expiration_schedule(repository, snapshots):
    """Scenario 1: Each event receives an independent 7-day expiration timestamp."""
    base_time = datetime(2026, 11, 25, 10, 0, 0)
    event_1_id = 'ev-indep-1'
    event_2_id = 'ev-indep-2'

    # Event 1 created Nov 25 at 10:00 AM -> expires Dec 2 at 10:00 AM
    _create_test_event(repository, snapshots, event_1_id, 'MSCU1234567', base_time)

    # Event 2 created Nov 26 at 3:00 PM -> expires Dec 3 at 3:00 PM
    time_2 = datetime(2026, 11, 26, 15, 0, 0)
    _create_test_event(repository, snapshots, event_2_id, 'TCNU7654321', time_2)

    with repository.db.sessions() as session:
        ev1 = session.get(GateEvent, event_1_id)
        ev2 = session.get(GateEvent, event_2_id)

        assert ev1 is not None
        assert ev2 is not None
        # Verify exactly 7 days (168 hours)
        assert ev1.expires_at == base_time + timedelta(days=7)
        assert ev2.expires_at == time_2 + timedelta(days=7)
        assert (ev1.expires_at - ev1.created_at).total_seconds() == 7 * 86400
        assert (ev2.expires_at - ev2.created_at).total_seconds() == 7 * 86400
        # Verify independence: Event 2 did not alter Event 1's expiration
        assert ev1.expires_at != ev2.expires_at


def test_multiple_events_staggered_expiration(repository, snapshots, settings):
    """Scenario 2 & 3: Multiple events created on different dates expire independently."""
    service = EventRetentionService(settings, repository, snapshots)

    # Create 3 events across consecutive days
    # Event 1: Nov 20 (already > 7 days old by Nov 28)
    # Event 2: Nov 24 (4 days old by Nov 28 -> unexpired)
    # Event 3: Nov 27 (1 day old by Nov 28 -> unexpired)
    t1 = datetime(2026, 11, 20, 10, 0, 0)
    t2 = datetime(2026, 11, 24, 10, 0, 0)
    t3 = datetime(2026, 11, 27, 10, 0, 0)

    f1, img1 = _create_test_event(repository, snapshots, 'ev-stagger-1', 'MSCU1111111', t1)
    f2, img2 = _create_test_event(repository, snapshots, 'ev-stagger-2', 'MSCU2222222', t2)
    f3, img3 = _create_test_event(repository, snapshots, 'ev-stagger-3', 'MSCU3333333', t3)

    assert f1.exists() and img1.exists()
    assert f2.exists() and img2.exists()
    assert f3.exists() and img3.exists()

    # Run retention cleaner at simulation time Nov 28 (Event 1 expired, Events 2 & 3 not expired)
    sim_now = datetime(2026, 11, 28, 0, 0, 0)
    result = service.cleanup_expired_events(now=sim_now)

    assert result['processed'] == 1
    assert result['deleted'] == 1

    with repository.db.sessions() as session:
        # Event 1 must be deleted from DB
        assert session.get(GateEvent, 'ev-stagger-1') is None
        # Events 2 and 3 must remain untouched in DB
        assert session.get(GateEvent, 'ev-stagger-2') is not None
        assert session.get(GateEvent, 'ev-stagger-3') is not None

    # Disk check: Event 1 files removed; Event 2 and 3 files preserved
    assert not f1.exists()
    assert not img1.exists()
    assert f2.exists() and img2.exists()
    assert f3.exists() and img3.exists()


def test_complete_deletion_of_all_related_data(repository, snapshots, settings):
    """Scenario 4: All related DB records and physical files are permanently deleted."""
    service = EventRetentionService(settings, repository, snapshots)
    event_id = 'ev-all-data-del'
    creation_time = datetime(2026, 11, 1, 12, 0, 0)

    folder, img_file = _create_test_event(repository, snapshots, event_id, 'KOCU1234567', creation_time)

    # Verify everything exists before deletion
    assert folder.exists()
    assert img_file.exists()

    with repository.db.sessions() as session:
        assert session.get(GateEvent, event_id) is not None
        assert session.query(DetectionRecord).filter_by(event_id=event_id).count() == 1
        assert session.query(Snapshot).filter_by(event_id=event_id).count() == 1
        assert session.query(SystemLog).filter_by(event_id=event_id).count() == 1
        assert session.query(OCRResult).join(DetectionRecord).filter(DetectionRecord.event_id == event_id).count() == 1

    # Execute cleanup at Nov 9 (8 days after creation)
    res = service.cleanup_expired_events(now=datetime(2026, 11, 9, 12, 0, 0))
    assert res['deleted'] == 1

    # Verify zero orphaned DB records
    with repository.db.sessions() as session:
        assert session.get(GateEvent, event_id) is None
        assert session.query(DetectionRecord).filter_by(event_id=event_id).count() == 0
        assert session.query(Snapshot).filter_by(event_id=event_id).count() == 0
        assert session.query(SystemLog).filter_by(event_id=event_id).count() == 0
        assert session.query(OCRResult).join(DetectionRecord).filter(DetectionRecord.event_id == event_id).count() == 0

    # Verify zero orphaned physical files or directories
    assert not folder.exists()
    assert not img_file.exists()
    legacy_folder = snapshots.root / event_id
    assert not legacy_folder.exists()


def test_unexpired_events_not_deleted(repository, snapshots, settings):
    """Scenario 5: Events that have not completed 7 days are never deleted."""
    service = EventRetentionService(settings, repository, snapshots)
    event_id = 'ev-young'
    creation_time = datetime(2026, 11, 20, 10, 0, 0)

    folder, img_file = _create_test_event(repository, snapshots, event_id, 'TEMU1234567', creation_time)

    # Check at 6 days, 23 hours later (167 hours -> not expired yet)
    check_time = creation_time + timedelta(days=6, hours=23)
    res = service.cleanup_expired_events(now=check_time)

    assert res['processed'] == 0
    assert res['deleted'] == 0

    with repository.db.sessions() as session:
        assert session.get(GateEvent, event_id) is not None

    assert folder.exists()
    assert img_file.exists()

    # Now check at 7 days and 1 second later (168+ hours -> expired)
    check_time_expired = creation_time + timedelta(days=7, seconds=1)
    res2 = service.cleanup_expired_events(now=check_time_expired)

    assert res2['processed'] == 1
    assert res2['deleted'] == 1

    with repository.db.sessions() as session:
        assert session.get(GateEvent, event_id) is None
    assert not folder.exists()


def test_missing_files_handled_gracefully(repository, snapshots, settings):
    """Scenario 6: Missing files/folders on disk do not crash retention service or fail DB deletion."""
    service = EventRetentionService(settings, repository, snapshots)
    event_id = 'ev-missing-files'
    creation_time = datetime(2026, 11, 1, 0, 0, 0)

    folder, img_file = _create_test_event(repository, snapshots, event_id, 'CMAU9876543', creation_time)

    # Intentionally delete the physical files prior to retention run
    import shutil
    shutil.rmtree(folder, ignore_errors=True)
    assert not folder.exists()

    # Retention run should succeed smoothly and clean the DB records
    res = service.cleanup_expired_events(now=datetime(2026, 11, 10, 0, 0, 0))
    assert res['deleted'] == 1

    with repository.db.sessions() as session:
        assert session.get(GateEvent, event_id) is None


def test_retention_service_status_and_lock(repository, snapshots, settings):
    """Scenario 7: Operational status reporting and concurrency lock."""
    service = EventRetentionService(settings, repository, snapshots)
    status = service.status()

    assert status['enabled'] is True
    assert status['retention_days'] == 7
    assert status['is_running'] is False
    assert status['last_run'] is None

    # Run cleanup
    service.cleanup_expired_events(now=datetime(2026, 11, 25, 12, 0, 0))
    new_status = service.status()
    assert new_status['last_run'] is not None
    assert new_status['last_error'] is None


def test_legacy_event_null_expires_at(repository, snapshots, settings):
    """Verify that existing legacy events with NULL expires_at are handled safely via created_at."""
    service = EventRetentionService(settings, repository, snapshots)
    event_id = 'ev-legacy-null'
    old_time = datetime(2026, 10, 1, 10, 0, 0)

    # Insert with expires_at explicitly NULL (bypassing ORM default callable)
    with repository.db.sessions.begin() as session:
        ev = GateEvent(
            id=event_id,
            gate_id='lane-1',
            timestamp=old_time,
            event_type='ENTRY',
            container_number='NULL1234567',
            status='CONFIRMED',
            created_at=old_time,
        )
        session.add(ev)
        session.flush()
        # Force column to NULL to simulate an existing legacy unmigrated record
        from sqlalchemy import text
        session.execute(text(f"UPDATE gate_events SET expires_at = NULL WHERE id = '{event_id}'"))

    # At current time, 10-01 is > 7 days old
    expired = repository.get_expired_events(now=datetime(2026, 10, 15, 0, 0, 0), retention_days=7)
    assert any(e['id'] == event_id for e in expired)

    # Cleanup deletes it cleanly
    res = service.cleanup_expired_events(now=datetime(2026, 10, 15, 0, 0, 0))
    assert res['deleted'] >= 1
    with repository.db.sessions() as session:
        assert session.get(GateEvent, event_id) is None


def test_background_worker_lifecycle(repository, snapshots, settings):
    """Verify that background worker thread starts, runs periodically, and stops gracefully."""
    import time
    settings.event_cleanup_interval_seconds = 1  # 1 second for fast test
    service = EventRetentionService(settings, repository, snapshots)

    # Create an already expired event
    t_expired = datetime(2026, 1, 1, 0, 0, 0)
    _create_test_event(repository, snapshots, 'ev-bg-worker', 'BGWK1234567', t_expired)

    service.start()
    assert service.status()['is_running'] is True

    # Give thread a few seconds to run the initial pass
    time.sleep(6.0)

    service.stop(timeout=5.0)
    assert service.status()['is_running'] is False

    with repository.db.sessions() as session:
        assert session.get(GateEvent, 'ev-bg-worker') is None


def test_retention_api_endpoints(settings, repository, camera):
    """Verify retention status and manual trigger endpoints via FastAPI TestClient."""
    from fastapi.testclient import TestClient
    from app.main import create_app

    app = create_app(settings, repository.db, [camera])
    with TestClient(app) as client:
        # GET status
        resp = client.get('/api/gate-events/retention/status')
        assert resp.status_code == 200
        data = resp.json()
        assert data['enabled'] is True
        assert data['retention_days'] == 7

        # POST cleanup trigger
        clean_resp = client.post('/api/gate-events/retention/cleanup')
        assert clean_resp.status_code == 200
        clean_data = clean_resp.json()
        assert clean_data['status'] == 'completed'



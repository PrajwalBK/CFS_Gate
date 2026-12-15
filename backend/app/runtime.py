from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
from queue import Queue, Empty, Full
from pathlib import Path
import threading
import time
import json
import math
import cv2
import numpy as np
from uuid import uuid4

from app.camera.camera_manager import CameraManager
from app.camera.camera_worker import CameraWorker
from app.camera.video_library import VideoLibrary
from app.camera.source_assignments import SourceAssignments
from app.camera.discovery import probe, stream_uri
from app.config.settings import CameraSourceConfig
from app.config.settings import resolve_source
from app.detection.tracker import TemporalTracker, iou
from app.detection.yolo_detector import YoloDetector
from app.domain import Frame, Detection, OCRRead, Validation, utcnow
from app.events.cloud_dispatcher import CloudOutboxDispatcher
from app.events.event_manager import EventManager
from app.events.gate_logic import update_direction
from app.events.occupancy import ViewOccupancy, containment, Occupancy, ContainerSlot
from app.events.passages import PassageCollector
from app.metrics import Metrics
from app.ocr.container_ocr import crop_identification
from app.ocr.ocr_engine import EasyOCREngine, create_ocr_engine
from app.ocr.validator import ContainerValidator, extract_iso_size_code, recover_boxed_check_digit, recover_zero_o_confusion, recover_visual_confusion
from app.ocr.job_store import OCRJobStore
from app.ocr.fast_selector import FastFrameSelector
from app.events.pipeline_profiler import PipelineProfiler, LatencyRecord
from app.events.passage_session import PassageSessionManager
from app.events.passage_outbox import PassageOutbox
from app.events.retention import EventRetentionService

log = logging.getLogger('gate')


@dataclass(frozen=True)
class OCRJob:
    origin_key: str
    gate_id: str
    track_id: int
    detection: Detection
    frame: Frame
    direction: str
    started_at: datetime
    roi: tuple
    all_detections: tuple[Detection, ...] = ()
    role: str = 'UNASSIGNED'
    companion_frames: dict = field(default_factory=dict)
    slot_position: str = 'FRONT'
    event_id: str | None = None
    is_stationary: bool = True
    entrance_complete: bool = True
    is_twin: bool = False
    passage_id: str | None = None
    region_id: str | None = None
    passage_metadata: dict = field(default_factory=dict)



class GateRuntime:
    def __init__(self, settings, cameras, repository, snapshots, manager=None, detector_factory=YoloDetector,
                 ocr_factory=None, camera_sources=None):
        self.settings, self.cameras = settings, cameras
        self.manager = manager or CameraManager(cameras, settings)
        self.videos = VideoLibrary(settings.upload_directory)
        self.camera_sources = camera_sources or []
        self._sources_by_id = {source.id: source for source in self.camera_sources}
        self._default_source_by_slot = {camera.id: source.id for camera, source in zip(cameras, self.camera_sources)}
        self.source_assignments = SourceAssignments(settings.upload_directory)
        self.role_assignments = SourceAssignments(settings.upload_directory, 'camera-roles.json')
        self._registry_lock = threading.RLock()
        self._discovered = {}
        self._discovery_wake = threading.Event()
        self.discovery_status = {'state': 'WAITING', 'found': 0, 'message': 'Waiting for camera discovery'}
        for index, camera in enumerate(self.cameras):
            saved_role = self.role_assignments.get(camera.id)
            if saved_role:
                updated = type(camera).model_validate({**camera.model_dump(), **saved_role})
                self.cameras[index] = updated
                self.manager.workers[camera.id].config = updated
        self._camera_locks = {c.id: threading.RLock() for c in cameras}
        self._model_lock = threading.Lock()
        self.repository, self.snapshots = repository, snapshots
        self.detector_factory = detector_factory
        self.ocr_factory = ocr_factory or create_ocr_engine
        self.metrics = Metrics()
        self.alerts = deque(maxlen=30)
        self.retention = EventRetentionService(settings, repository=self.repository, snapshots=self.snapshots)
        self.dispatcher = CloudOutboxDispatcher(settings, self.metrics, repository=self.repository, snapshots=self.snapshots, runtime=self)
        self.events = EventManager(settings, repository, snapshots, dispatcher=self.dispatcher, runtime=self)
        self.validator = ContainerValidator()
        self.tracker = {c.id: TemporalTracker(settings.track_ttl_seconds) for c in cameras}
        self.queue = Queue(maxsize=settings.ocr_queue_size)
        self.profiler = PipelineProfiler(self.metrics)
        self.ocr_store = OCRJobStore(settings.upload_directory / 'ocr-spool', settings.ocr_spool_max_mb,
                                     image_root=snapshots.root)
        self.ocr_spool_error = None
        self._stop = threading.Event()
        self._accelerator = threading.RLock()
        self._state_lock = threading.Lock()
        self.occupancy = {c.id: ViewOccupancy(settings) for c in cameras}
        self.passages = PassageCollector(settings)
        self.passage_outbox = PassageOutbox(settings.upload_directory / 'ocr-spool')
        self._passage_commit_lock = threading.Lock()
        self.passage_sessions = PassageSessionManager(
            settings, target_frames_per_camera=getattr(settings, 'passage_target_frames_per_camera', 10),
            outbox=self.passage_outbox,
            evidence_manager=getattr(self.snapshots, 'evidence_manager', None)
        )
        self._gate_cameras = {gate_id: [c.id for c in cameras if c.gate_id == gate_id and getattr(c, 'enabled', True)]
                              for gate_id in {c.gate_id for c in cameras}}
        self._calibration_path = Path(settings.snapshot_directory).parent / 'lane_calibration.json'
        self._calibrations = self._load_calibrations()
        for camera in cameras:
            self._apply_calibration(camera.id)
        self._threads = []
        self._recent = deque(maxlen=300)
        self._preview_detections = {}
        self._tracks = {}
        self._pending_event_saves = {}
        self._confirmed_origins: set[str] = set()
        self._active_lane_events: dict[str, dict] = {}
        self._full_frame_scans: set[str] = set()
        self._run_id = str(uuid4())
        self.detector = None
        self.ocr = None
        self.model_status = {'detector': 'DISABLED', 'ocr': 'DISABLED', 'error_type': None}
        self.last_processing_error = None

    def start(self):
        self._recover_passages()
        writer = threading.Thread(target=self._save_ocr_loop, name='gate-ocr-save', daemon=True)
        self._threads.append(writer)
        writer.start()
        retry_thread = threading.Thread(target=self._passage_retry_loop, name='gate-passage-retry', daemon=True)
        self._threads.append(retry_thread)
        retry_thread.start()
        for camera in self.cameras:
            saved = self.videos.info(camera.id)
            if saved and saved.get('active') and self.videos.path(saved['stored_name']).is_file():
                try:
                    self.activate_video(camera.id, saved)
                except Exception as exc:
                    log.warning('saved_video_unavailable', extra={'camera_id': camera.id, 'error_type': type(exc).__name__})
            else:
                selected = self.source_assignments.get(camera.id)
                if selected in self._sources_by_id:
                    self._install_camera_source(camera.id, selected, persist=False)
                else:
                    self.manager.workers[camera.id].start()
        if self.settings.pipeline_enabled:
            self.start_processing()
        self.dispatcher.start()
        self.retention.start()
        if self.settings.camera_discovery_enabled and self.settings.deployment_mode != 'test':
            thread = threading.Thread(target=self._discovery_loop, name='gate-camera-discovery', daemon=True)
            self._threads.append(thread)
            thread.start()
        else:
            self.discovery_status = {'state': 'DISABLED', 'found': 0, 'message': 'Automatic discovery disabled'}

    def start_processing(self):
        with self._model_lock:
            if self.model_status['detector'] in ('READY', 'LOADING') and self.model_status['ocr'] in ('READY', 'LOADING'):
                return
            self.settings.pipeline_enabled = True
            self.model_status = {'detector': 'LOADING', 'ocr': 'LOADING', 'error_type': None}
            thread = threading.Thread(target=self._initialize_pipeline, name='gate-model-loader', daemon=True)
            self._threads.append(thread)
            thread.start()

    def emit_alert(self, alert_type: str, title: str, message: str, level: str = 'WARNING',
                   container_number: str | None = None, event_id: str | None = None,
                   buzzer: bool = True):
        from app.api.alerts import trigger_hardware_buzzer
        alert = {
            'id': str(uuid4()),
            'alert_type': alert_type,
            'level': level,
            'title': title,
            'message': message,
            'container_number': container_number,
            'event_id': event_id,
            'timestamp': datetime.now(timezone.utc).isoformat() + 'Z'
        }
        with self._state_lock:
            self.alerts.appendleft(alert)
        if buzzer:
            trigger_hardware_buzzer('gate_out' if alert_type == 'GATE_OUT' else 'cloud_error')

    def camera_status(self):
        result = self.manager.status()
        for camera in result:
            video = self.videos.info(camera['id'])
            camera['video'] = {k: v for k, v in video.items() if k != 'stored_name'} if video else None
            selected = self.source_assignments.get(camera['id']) or self._default_source_by_slot.get(camera['id'])
            source = self._sources_by_id.get(selected)
            camera['active_source_id'] = source.id if source else None
            active_name = source.name if source else None
            if source and active_name:
                url = self._source_url(source)
                if url:
                    try:
                        from urllib.parse import urlsplit
                        h = urlsplit(url).hostname
                        if h and h not in active_name:
                            active_name = f"{active_name} — {h}"
                    except Exception:
                        pass
            camera['active_source_name'] = active_name
            with self._state_lock:
                camera['occupancy'] = self.occupancy[camera['id']].status()
                camera['calibration'] = self.calibration(camera['id'])
                camera['passage_tracking'] = self.passages.status(camera['id'])
        return result

    def _load_calibrations(self):
        try:
            if self._calibration_path.is_file():
                value = json.loads(self._calibration_path.read_text(encoding='utf-8'))
                return value if isinstance(value, dict) else {}
        except Exception as exc:
            log.warning('lane_calibration_load_failed', extra={'error_type': type(exc).__name__})
        return {}

    def calibration(self, camera_id):
        camera = next((item for item in self.cameras if item.id == camera_id), None)
        if camera is None:
            raise ValueError('Camera not found')
        saved = self._calibrations.get(camera_id, {})
        roi = saved.get('occupancy_roi', list(camera.occupancy_roi))
        return {
            'camera_id': camera_id,
            'occupancy_roi': roi,
            'lanes': [lane.model_dump() for lane in camera.lanes],
            'entry_line': saved.get('entry_line', 0.10),
            'exit_line': saved.get('exit_line', camera.gate_exit_position),
            'gate_exit_axis': saved.get('gate_exit_axis', camera.gate_exit_axis),
            'gate_exit_positive': saved.get('gate_exit_positive', camera.gate_exit_positive),
            'gate_clear_seconds': self.settings.gate_clear_seconds,
            'version': saved.get('version', 1),
        }

    def save_calibration(self, camera_id, payload):
        camera = next((item for item in self.cameras if item.id == camera_id), None)
        if camera is None:
            raise ValueError('Camera not found')
        roi = tuple(float(v) for v in payload['occupancy_roi'])
        if len(roi) != 4 or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
            raise ValueError('occupancy_roi must be normalized as [x1,y1,x2,y2]')
        value = {
            'lanes': payload.get('lanes', []),
            'occupancy_roi': list(roi),
            'entry_line': float(payload.get('entry_line', 0.10)),
            'exit_line': float(payload.get('exit_line', camera.gate_exit_position)),
            'gate_exit_axis': payload.get('gate_exit_axis', camera.gate_exit_axis),
            'gate_exit_positive': bool(payload.get('gate_exit_positive', camera.gate_exit_positive)),
            'version': 1,
        }
        from app.config.settings import LaneRegion
        lanes = [LaneRegion.model_validate(lane) for lane in value['lanes']]
        if len(lanes) > 2 or len({lane.id for lane in lanes}) != len(lanes):
            raise ValueError('Use at most two uniquely named lanes')
        camera.lanes = lanes
        self._calibrations[camera_id] = value
        camera.occupancy_roi = roi
        camera.gate_exit_position = value['exit_line']
        camera.gate_exit_axis = value['gate_exit_axis']
        camera.gate_exit_positive = value['gate_exit_positive']
        self._calibration_path.parent.mkdir(parents=True, exist_ok=True)
        self._calibration_path.write_text(json.dumps(self._calibrations, indent=2), encoding='utf-8')
        return self.calibration(camera_id)

    def _apply_calibration(self, camera_id):
        saved = self._calibrations.get(camera_id)
        if not saved:
            return
        try:
            camera = next(item for item in self.cameras if item.id == camera_id)
            from app.config.settings import LaneRegion
            camera.lanes = [LaneRegion.model_validate(lane) for lane in saved.get('lanes', [])]
            camera.occupancy_roi = tuple(saved['occupancy_roi'])
            camera.gate_exit_position = float(saved.get('exit_line', camera.gate_exit_position))
            camera.gate_exit_axis = saved.get('gate_exit_axis', camera.gate_exit_axis)
            camera.gate_exit_positive = bool(saved.get('gate_exit_positive', camera.gate_exit_positive))
        except (StopIteration, KeyError, TypeError, ValueError):
            log.warning('lane_calibration_invalid', extra={'camera_id': camera_id})

    def available_camera_sources(self):
        from urllib.parse import urlsplit
        with self._registry_lock:
            claimed_hosts = set()
            for source in self.camera_sources:
                if source.id not in self._discovered:
                    url = resolve_source(source)
                    if url:
                        try:
                            host = urlsplit(url).hostname
                            if host:
                                claimed_hosts.add(host)
                        except Exception:
                            pass

            result = []
            for source in self.camera_sources:
                if not source.enabled:
                    continue
                # Skip duplicate discovered camera if its IP is already mapped to a channel
                if source.id in self._discovered:
                    dev_host = self._discovered.get(source.id, {}).get('host')
                    if dev_host in claimed_hosts:
                        continue

                url = self._source_url(source)
                host = ''
                if url:
                    try:
                        host = urlsplit(url).hostname or ''
                    except Exception:
                        pass

                result.append({
                    'id': source.id,
                    'name': source.name,
                    'host': host,
                    'configured': bool(url),
                    'discovered': source.id in self._discovered,
                    'connection_hint': self._discovered.get(source.id, {}).get('status', '')
                })
            return result

    def _source_url(self, source):
        return self._discovered.get(source.id, {}).get('uri', '') or resolve_source(source)

    def _discovery_loop(self):
        while not self._stop.is_set():
            self._discovery_wake.clear()
            self.discovery_status = {'state': 'SEARCHING', 'found': len(self._discovered), 'message': 'Searching connected networks for cameras…'}
            try:
                devices = probe(self._stop)
                for device in devices:
                    if self._stop.is_set():
                        return
                    passwords_to_try = []
                    configured_pw = self.settings.camera_onvif_password.get_secret_value()
                    if configured_pw:
                        passwords_to_try.append(configured_pw)
                    for candidate in ['Admin@123', 'Prosper@123']:
                        if candidate not in passwords_to_try:
                            passwords_to_try.append(candidate)

                    user = self.settings.camera_onvif_username or 'admin'
                    for pw in passwords_to_try:
                        try:
                            device['uri'] = stream_uri(device, user, pw)
                            device['status'] = 'Stream available'
                            break
                        except Exception:
                            continue
                    else:
                        device['uri'] = ''
                        device['status'] = 'Found — check ONVIF credentials/settings'
                    self._register_discovered(device)
                self.discovery_status = {'state': 'COMPLETE', 'found': len(devices),
                    'message': f'{len(devices)} cameras found on this scan' if devices else 'No ONVIF cameras found. Check PoE network and camera discovery settings.'}
            except Exception as exc:
                log.warning('camera_discovery_failed', extra={'error_type': type(exc).__name__})
                self.discovery_status = {'state': 'ERROR', 'found': 0, 'message': 'Camera discovery failed; retrying automatically'}
            self._discovery_wake.wait(self.settings.camera_discovery_interval_seconds)

    def _register_discovered(self, device):
        with self._registry_lock:
            if device['id'] not in self._discovered and len(self._discovered) >= 32:
                return
            old_uri = self._discovered.get(device['id'], {}).get('uri')
            self._discovered[device['id']] = device
            from urllib.parse import urlsplit
            already_claimed = any(
                urlsplit(resolve_source(s)).hostname == device.get('host')
                for s in self.camera_sources if s.id not in self._discovered and resolve_source(s)
            )
            if not already_claimed and device['id'] not in self._sources_by_id:
                source = CameraSourceConfig(id=device['id'], name=device['name'], source_env='DISCOVERED_CAMERA_UNUSED')
                self.camera_sources.append(source)
                self._sources_by_id[source.id] = source
        # Restore stable device IDs after restart; never overwrite operator choices.
        assigned = [c for c in self.cameras if self.source_assignments.get(c.id) == device['id']]
        if not device.get('uri'):
            return
        for camera in assigned:
            with self._camera_locks[camera.id]:
                worker = self.manager.workers[camera.id]
                if worker.config.source_type != 'file' and old_uri != device['uri']:
                    self._install_camera_source(camera.id, device['id'], persist=False)
        if assigned:
            return
        from urllib.parse import urlsplit
        if any(urlsplit(resolve_source(source)).hostname == device['host']
               for source in self.camera_sources if source.id not in self._discovered):
            return  # Existing configured camera already owns its view.
        for camera in list(self.cameras):
            with self._camera_locks[camera.id]:
                worker = self.manager.workers[camera.id]
                if (self.source_assignments.get(camera.id) or resolve_source(camera)
                        or worker.config.source_type == 'file' or not camera.enabled):
                    continue
                self.configure_role(camera.id, 'UNASSIGNED', 'UNKNOWN')
                self._install_camera_source(camera.id, device['id'], persist=True)
                break

    def configure_role(self, camera_id, role, direction):
        with self._camera_locks[camera_id]:
            index = next(i for i, c in enumerate(self.cameras) if c.id == camera_id)
            original = self.cameras[index]
            default_lane = 'lane-in' if 'in' in camera_id.lower() else ('lane-out' if 'out' in camera_id.lower() else 'lane-in')
            lane = {'ENTRY': 'lane-in', 'EXIT': 'lane-out'}.get(direction, default_lane)
            values = {'role': role, 'direction': direction, 'gate_id': lane,
                      'name': f"View {index + 1} · {direction} · {role.replace('_', ' ').title()}",
                      'line_axis': None, 'ocr_roi': (0, 0, 1, 1)}
            self.role_assignments.set(camera_id, values)
            updated = original.model_copy(update=values)
            self.cameras[index] = updated
            worker = self.manager.workers[camera_id]
            worker.config = worker.config.model_copy(update=values)
            worker.source_id = str(uuid4())  # Reject queued observations using previous calibration.
            worker.take()
            self.tracker[camera_id] = TemporalTracker(self.settings.track_ttl_seconds)

    def select_camera_source(self, camera_id, source_id):
        if source_id not in self._sources_by_id or not self._sources_by_id[source_id].enabled:
            raise ValueError('Camera source is not available')
        self._install_camera_source(camera_id, source_id, persist=True)

    def _install_camera_source(self, camera_id, source_id, persist):
        with self._camera_locks[camera_id]:
            original = next(c for c in self.cameras if c.id == camera_id)
            source = self._sources_by_id[source_id]
            previous = self.manager.workers[camera_id]
            previous.stop()
            if not previous.join():
                raise RuntimeError('Previous source is still shutting down; retry shortly')
            saved = self.videos.info(camera_id)
            if saved:
                self.videos.assign(camera_id, {**saved, 'active': False})
            replacement = CameraWorker(original.model_copy(update={'source_type': 'rtsp'}), self._source_url(source), self.settings, previous.stream_factory)
            self.manager.workers[camera_id] = replacement
            self.tracker[camera_id] = TemporalTracker(self.settings.track_ttl_seconds)
            if persist:
                self.source_assignments.set(camera_id, source_id)
            replacement.start()

    def activate_video(self, camera_id, info):
        with self._camera_locks[camera_id]:
            original = next(c for c in self.cameras if c.id == camera_id)
            previous = self.manager.workers[camera_id]
            config = original.model_copy(update={'source_type': 'file', 'enabled': True, 'loop_file': True})
            replacement = CameraWorker(config, str(self.videos.path(info['stored_name'])), self.settings, previous.stream_factory)
            replacement.prepare_video()
            previous.stop()
            if not previous.join():
                raise RuntimeError('Previous source is still shutting down; retry shortly')
            self.videos.assign(camera_id, {**info, 'active': True})
            self.manager.workers[camera_id] = replacement
            self.tracker[camera_id] = TemporalTracker(self.settings.track_ttl_seconds)
            self.occupancy[camera_id] = ViewOccupancy(self.settings)
            with self._state_lock:
                self._tracks = {k: v for k, v in self._tracks.items() if not k.startswith(f'{camera_id}:')}

    def control_video(self, camera_id, action):
        with self._camera_locks[camera_id]:
            worker = self.manager.workers[camera_id]
            if action == 'restore-camera':
                selected = self.source_assignments.get(camera_id) or self._default_source_by_slot.get(camera_id)
                if selected not in self._sources_by_id:
                    raise ValueError('Select a configured camera source')
                self._install_camera_source(camera_id, selected, persist=False)
            elif worker.config.source_type != 'file':
                raise ValueError('Add a video to this camera slot first')
            elif action == 'pause':
                worker.pause()
            elif action in ('play', 'restart'):
                if action == 'restart' or worker.status()['reason'] == 'file_completed':
                    saved = self.videos.info(camera_id)
                    if not saved:
                        raise ValueError('Restart is available for uploaded videos')
                    self.activate_video(camera_id, saved)
                self.manager.workers[camera_id].play()

    def activate_lane_video(self, gate_id, info):
        target_cameras = [c for c in self.cameras if c.gate_id == gate_id]
        if not target_cameras:
            raise ValueError(f'No cameras found for gate {gate_id}')
        for cam in target_cameras:
            self.activate_video(cam.id, info)

    def control_lane_video(self, gate_id, action):
        target_cameras = [c for c in self.cameras if c.gate_id == gate_id]
        if not target_cameras:
            raise ValueError(f'No cameras found for gate {gate_id}')
        for cam in target_cameras:
            try:
                self.control_video(cam.id, action)
            except Exception:
                pass

    def _process_current(self, camera_id, next_at):
        if not self._accelerator.acquire(timeout=0.1):
            return
        try:
            self._process_latest(camera_id, next_at)
        finally:
            self._accelerator.release()

    def _process_latest(self, camera_id, next_at):
        with self._camera_locks[camera_id]:
            camera = self.manager.workers[camera_id].config
            now = time.monotonic()
            if now < next_at[camera_id]:
                return
            worker = self.manager.workers[camera_id]
            if worker.status()['playback_status'] == 'PAUSED':
                return
            frame = worker.take()
            if frame is None:
                return
            if frame.sequence % (camera.frame_skip + 1):
                self.metrics.increment('frames_skipped')
                return
            next_at[camera_id] = now + 1 / (camera.inference_fps or self.settings.inference_fps)
            self.process_frame(camera, frame)

    def _initialize_pipeline(self):
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                self.detector = self.detector_factory(self.settings)
                self.model_status['detector'] = 'READY'
                self.ocr = self.ocr_factory(self.settings)
                self.model_status['ocr'] = 'READY'
                self.model_status['error_type'] = None
                if self._stop.is_set():
                    return
                log.info('models_loaded')
                infer_thread = threading.Thread(target=self._inference_loop, name='gate-inference', daemon=True)
                self._threads.append(infer_thread)
                infer_thread.start()
                # One consumer owns event evidence and durable job completion.
                # Multiple next_id readers can otherwise process the same job.
                for idx in range(1, 2):
                    ocr_thread = threading.Thread(target=self._ocr_loop, name=f'gate-ocr-{idx}', daemon=True)
                    self._threads.append(ocr_thread)
                    ocr_thread.start()
                return  # success
            except Exception as exc:
                if self.detector is None:
                    self.model_status['detector'] = 'ERROR'
                self.model_status['ocr'] = 'ERROR'
                self.model_status['error_type'] = type(exc).__name__
                if attempt < max_attempts and not self._stop.is_set():
                    log.warning('model_load_retry', extra={'attempt': attempt,
                                 'error_type': type(exc).__name__}, exc_info=True)
                    self._stop.wait(5)  # wait for GPU memory to be released
                    self.detector = None  # reset so next attempt re-creates
                    continue
                log.error('model_load_failed', extra={'error_type': type(exc).__name__}, exc_info=True)

    def stop(self):
        self._stop.set()
        self._discovery_wake.set()
        self.retention.stop()
        self.dispatcher.stop()
        cameras_stopped = self.manager.stop()
        for thread in list(self._threads):
            thread.join(timeout=10)
        closer = getattr(self.ocr, 'close', None)
        if closer:
            closer()
        clean = cameras_stopped and not any(t.is_alive() for t in self._threads)
        if not clean:
            log.error('worker_shutdown_timeout')
        return clean

    def recent_detections(self, limit=50, camera_id=None):
        with self._state_lock:
            values = list(reversed(self._recent))
        return [d for d in values if camera_id is None or d['camera_id'] == camera_id][:limit]

    def _inference_loop(self):
        next_at = {c.id: 0. for c in self.cameras}
        while not self._stop.is_set():
            for camera in self.cameras:
                if self._stop.is_set():
                    break
                try:
                    self._process_current(camera.id, next_at)
                except Exception as exc:
                    self.metrics.increment('inference_errors')
                    self.last_processing_error = type(exc).__name__
                    log.error('inference_failed', extra={'camera_id': camera.id, 'error_type': type(exc).__name__, 'error': str(exc)}, exc_info=True)
            self._stop.wait(.005)

    def process_frame(self, camera, frame):
        if self.detector is None:
            return
        t_frame_start = time.perf_counter()
        with self._accelerator:
            started = time.monotonic()
            detections = self.detector.detect(frame)
            # Non-container vehicle/truck detection disabled: only container objects are detected and processed.
            # if camera.lanes and hasattr(self.detector, 'detect_vehicles'):
            #     detections += self.detector.detect_vehicles(frame)
            # Enforce container-only processing: do not detect, classify, track, OCR, or process
            # trucks, vehicles, people, trailers, cars, or any other non-container objects.
            # The system detects and focuses exclusively on container objects, container numbers, and ISO codes.
            from dataclasses import replace
            filtered_detections = []
            for d in detections:
                cname = (getattr(d, 'class_name', '') or '').lower()
                if cname in ('truck', 'trailer', 'person', 'car', 'vehicle', 'pedestrian', 'bus', 'bicycle'):
                    continue
                if cname == 'container_object':
                    cname = 'container'
                elif cname == 'cointainer':
                    cname = 'container_number'
                elif cname == 'feet':
                    cname = 'iso_code'
                if cname in ('container', 'container_number', 'iso_code'):
                    if d.class_name != cname:
                        d = replace(d, class_name=cname)
                    filtered_detections.append(d)
            detections = filtered_detections
            self.metrics.latency('inference', time.monotonic() - started)
        self.metrics.inference(camera.id)
        self.metrics.increment('inferences')
        det_ms = (time.perf_counter() - t_frame_start) * 1000.0

        if camera.lanes:
            with self._state_lock:
                self._preview_detections[camera.id] = (frame.source_id, frame.timestamp, tuple(detections))
                self.passages.update(camera, frame, detections)
                self._queue_passage_candidates()
            return

        t_track_start = time.perf_counter()
        tracks = self.tracker[camera.id].update(detections, frame.timestamp)
        track_ms = (time.perf_counter() - t_track_start) * 1000.0

        with self._state_lock:
            occupant = self.occupancy[camera.id]
            selected = occupant.update(camera, frame, detections)
            self._preview_detections[camera.id] = (frame.source_id, frame.timestamp, tuple(detections))
            for detection in detections:
                self._recent.append({**asdict(detection), 'frame_timestamp': detection.frame_timestamp.isoformat() + 'Z'})
            cutoff = self.settings.track_ttl_seconds * 4
            self._tracks = {key: value for key, value in self._tracks.items()
                            if value['pending'] or (frame.timestamp - value['seen']).total_seconds() <= cutoff}
        # Multi-camera multi-frame passage session recording:
        # Detect and track EVERY physical container independently (1 container, or 2 x 20ft containers on trailer).
        # A camera ONLY captures frames when a container is physically present in THAT camera's view!
        # Strictly reject pedestrians, cars, and non-container objects.
        h_frame, w_frame = frame.image.shape[:2]
        primary_containers = [
            d for d in detections
            if getattr(d, 'class_name', '') in ('container', 'container_object')
            and len(getattr(d, 'bbox', [])) == 4
            and (d.bbox[2] - d.bbox[0]) >= 30.0
            and (d.bbox[3] - d.bbox[1]) >= 20.0
            and ((d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])) >= 1000.0
            and (
                (d.bbox[0] <= 5.0 or d.bbox[1] <= 5.0 or d.bbox[2] >= (w_frame - 5.0) or d.bbox[3] >= (h_frame - 5.0))
                or ((d.bbox[2] - d.bbox[0]) / max(d.bbox[3] - d.bbox[1], 1.0)) >= 0.20
            )
        ]
        # Sort primary containers along camera direction/axis so CONTAINER_1 and CONTAINER_2 are consistent
        if len(primary_containers) >= 2:
            if camera.gate_exit_axis == 'x':
                reverse_sort = bool(camera.gate_exit_positive)
                primary_containers.sort(key=lambda c: (c.bbox[0] + c.bbox[2]) / 2.0, reverse=reverse_sort)
            elif camera.gate_exit_axis == 'y':
                reverse_sort = bool(camera.gate_exit_positive)
                primary_containers.sort(key=lambda c: (c.bbox[1] + c.bbox[3]) / 2.0, reverse=reverse_sort)
            else:
                primary_containers.sort(key=lambda c: (c.bbox[0] + c.bbox[2]) / 2.0)

        gate_cams = self._gate_cameras.get(camera.gate_id, [camera.id])

        if primary_containers:
            for idx, c_det in enumerate(primary_containers):
                slot_key = f"CONTAINER_{idx + 1}"
                c_track = next((t for t in tracks if t.detection == c_det or iou(t.detection.bbox, c_det.bbox) >= 0.25), None)
                c_track_id = c_track.id if c_track else idx + 1
                if len(primary_containers) == 1 and hasattr(self, 'passage_sessions'):
                    s1 = self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_1')
                    s2 = self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_2')
                    if s2 and (c_track_id in s2.tracks_by_camera.get(camera.id, set()) or c_track_id == s2.track_id):
                        slot_key = 'CONTAINER_2'
                    elif s1 and (c_track_id not in s1.tracks_by_camera.get(camera.id, set()) and c_track_id != s1.track_id):
                        if s1.confirmed_container_number or s1.confirmed_iso_code in ('22G1', '20G1', '20FT') or s1.clear_since is not None:
                            slot_key = 'CONTAINER_2'

                c_box = c_det.bbox
                c_dets = [c_det]
                for d in detections:
                    if d.class_name in ('container_number', 'iso_code'):
                        db = d.bbox
                        dcx, dcy = (db[0] + db[2]) / 2.0, (db[1] + db[3]) / 2.0
                        my_dist = ((dcx - (c_box[0] + c_box[2]) / 2.0)**2 + (dcy - (c_box[1] + c_box[3]) / 2.0)**2)**0.5
                        is_closest = True
                        for other_c in primary_containers:
                            if other_c is not c_det:
                                ob = other_c.bbox
                                other_dist = ((dcx - (ob[0] + ob[2]) / 2.0)**2 + (dcy - (ob[1] + ob[3]) / 2.0)**2)**0.5
                                if other_dist < my_dist:
                                    is_closest = False
                                    break
                        if is_closest:
                            c_dets.append(d)

                self.passage_sessions.record_frame(
                    camera.id, camera.gate_id, camera.direction,
                    frame.image, frame.timestamp, c_dets,
                    gate_cameras=gate_cams, camera_role=camera.role,
                    container_slot=slot_key,
                    track_id=c_track_id, source_id=frame.source_id, frame_sequence=frame.sequence
                )
        else:
            # If no primary container box was isolated, but container detections exist (e.g. container_number, iso_code, or boundary container):
            container_dets = [
                d for d in detections
                if d.class_name in ('container', 'container_number', 'iso_code')
                and len(getattr(d, 'bbox', [])) == 4
                and (d.bbox[2] - d.bbox[0]) >= 20.0
                and (d.bbox[3] - d.bbox[1]) >= 10.0
            ]
            has_cntr_number = any(d.class_name == 'container_number' for d in container_dets)
            target_slot = None
            if tracks:
                t_id = tracks[0].id
                s1 = self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_1')
                s2 = self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_2')
                if s1 and t_id in s1.tracks_by_camera.get(camera.id, set()):
                    target_slot = 'CONTAINER_1'
                elif s2 and t_id in s2.tracks_by_camera.get(camera.id, set()):
                    target_slot = 'CONTAINER_2'
                elif s2 and s2.track_id == t_id:
                    target_slot = 'CONTAINER_2'
                elif s1 and s1.track_id == t_id:
                    target_slot = 'CONTAINER_1'
            if not target_slot:
                active_slot_session = self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_1')
                if not active_slot_session or (active_slot_session.clear_since is not None and self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_2')):
                    active_slot_session = self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_2')
                target_slot = active_slot_session.container_slot if active_slot_session else 'CONTAINER_1'
            else:
                active_slot_session = self.passage_sessions.get_active_session(camera.gate_id, container_slot=target_slot)

            # Record if container detections exist
            if container_dets:
                self.passage_sessions.record_frame(
                    camera.id, camera.gate_id, camera.direction,
                    frame.image, frame.timestamp, detections,
                    gate_cameras=gate_cams, camera_role=camera.role,
                    container_slot=target_slot,
                    track_id=tracks[0].id if tracks else 1, source_id=frame.source_id, frame_sequence=frame.sequence
                )
            else:
                lane_occupied = any(
                    (c.gate_id == camera.gate_id and self.occupancy.get(c.id) and self.occupancy[c.id].current and self.occupancy[c.id].current.clear_since is None)
                    for c in self.cameras
                )
                time_since_seen = abs((frame.timestamp - active_slot_session.last_seen).total_seconds()) if active_slot_session else 999.0
                cross_window = max(float(getattr(self.settings, 'cross_camera_view_window_seconds', 2.5) or 2.5), float(getattr(self.settings, 'gate_clear_seconds', 2.0)))
                if not lane_occupied and (not active_slot_session or time_since_seen >= float(getattr(self.settings, 'gate_clear_seconds', 2.0))):
                    self.passage_sessions.mark_clearing(camera.gate_id, frame.timestamp)

        # Check and finalize ready passage sessions
        ready_sessions = self.passage_sessions.check_and_finalize(
            frame.timestamp, gate_clear_seconds=self.settings.gate_clear_seconds
        )
        for ps in ready_sessions:
            self._finalize_passage_session(ps)

        selected_set = set(getattr(occupant, 'selected_detections', []) or [])
        if selected is not None:
            selected_set.add(selected)

        for track in tracks:
            is_valid_track = False
            if not selected_set:
                is_valid_track = True
            elif track.detection in selected_set:
                is_valid_track = True
            else:
                tb = track.detection.bbox
                tcx = (tb[0] + tb[2]) / 2.0
                tcy = (tb[1] + tb[3]) / 2.0
                for sd in selected_set:
                    sb = sd.bbox
                    if iou(tb, sb) >= 0.20:
                        is_valid_track = True
                        break
                    if track.detection.class_name in ('container_number', 'iso_code'):
                        if (sb[0] <= tcx <= sb[2] and sb[1] <= tcy <= sb[3]) or containment(tb, sb) > 0.3:
                            is_valid_track = True
                            break
            if not is_valid_track:
                continue

            direction = update_direction(camera, track, frame.image.shape)
            with self._state_lock:
                occupancy = occupant.current
                if occupancy is None:
                    active_sess = self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_1') if hasattr(self, 'passage_sessions') else None
                    if active_sess:
                        base_orig = f'dwell:{camera.id}:{active_sess.session_id}'
                        slots = {'FRONT': ContainerSlot('SINGLE', f'{base_orig}:single', (0.0, 0.0, 1.0, 1.0), (0.5, 0.5), frame.timestamp, frame.timestamp, frame.timestamp, event_id=active_sess.event_id)}
                        occupancy = occupant.current = Occupancy(
                            frame.source_id, base_orig, (0.0, 0.0, 1.0, 1.0), (0.5, 0.5),
                            active_sess.created_at, frame.timestamp, frame.timestamp,
                            event_id=active_sess.event_id, is_twin=False, slots=slots, active_slot='SINGLE',
                            provisional_event_id=active_sess.event_id, provisional_event_ids={'CONTAINER_1': active_sess.event_id}
                        )
                    else:
                        continue

                slot_pos = 'CONTAINER_1'
                if len(primary_containers) >= 2:
                    tb = track.detection.bbox
                    tcx = (tb[0] + tb[2]) / 2.0
                    tcy = (tb[1] + tb[3]) / 2.0
                    best_match_idx = 0
                    min_dist = float('inf')
                    for c_idx, pc in enumerate(primary_containers):
                        pb = pc.bbox
                        if pb[0] <= tcx <= pb[2] and pb[1] <= tcy <= pb[3]:
                            best_match_idx = c_idx
                            break
                        pcx = (pb[0] + pb[2]) / 2.0
                        pcy = (pb[1] + pb[3]) / 2.0
                        dist = ((tcx - pcx)**2 + (tcy - pcy)**2)**0.5
                        if dist < min_dist:
                            min_dist = dist
                            best_match_idx = c_idx
                    slot_pos = f"CONTAINER_{best_match_idx + 1}"
                else:
                    slot_pos = getattr(occupancy, 'active_slot', 'CONTAINER_1')
                    if slot_pos in ('SINGLE', 'FRONT'):
                        slot_pos = 'CONTAINER_1'
                    s1 = self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_1') if hasattr(self, 'passage_sessions') else None
                    s2 = self.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_2') if hasattr(self, 'passage_sessions') else None
                    if s2 and (track.id in s2.tracks_by_camera.get(camera.id, set()) or track.id == s2.track_id):
                        slot_pos = 'CONTAINER_2'
                    elif s1 and (track.id not in s1.tracks_by_camera.get(camera.id, set()) and track.id != s1.track_id):
                        if s1.confirmed_container_number or s1.confirmed_iso_code in ('22G1', '20G1', '20FT') or s1.clear_since is not None:
                            slot_pos = 'CONTAINER_2'
                        else:
                            slot_pos = 'CONTAINER_1'
                    else:
                        slot_pos = getattr(occupancy, 'active_slot', 'CONTAINER_1')
                        if slot_pos in ('SINGLE', 'FRONT'):
                            slot_pos = 'CONTAINER_1'

                active_slot_obj = getattr(occupancy, 'slots', {}).get(slot_pos)
                if active_slot_obj and active_slot_obj.closed and getattr(occupancy, 'clear_since', None) is not None:
                    continue
                if occupancy.closed and getattr(occupancy, 'clear_since', None) is not None and (not occupancy.is_twin or all(s.closed for s in occupancy.slots.values())):
                    continue

                # Each physical track maintains its own unique origin so Container 1 and Container 2 never collide
                origin = f"{occupancy.origin}:track_{track.id}"

                active_session = self.passage_sessions.get_active_session(camera.gate_id, container_slot=slot_pos)
                if slot_pos == 'CONTAINER_1':
                    active_lane = self._active_lane_events.get(f"{camera.gate_id}:{slot_pos}") or self._active_lane_events.get(camera.gate_id)
                else:
                    active_lane = self._active_lane_events.get(f"{camera.gate_id}:{slot_pos}")
                active_event_id = None
                if active_session:
                    active_event_id = active_session.event_id
                elif active_lane and not active_lane.get('finalized_at'):
                    time_since_seen = abs((frame.timestamp - active_lane['last_seen']).total_seconds())
                    if time_since_seen <= max(self.settings.cross_camera_view_window_seconds, 35.0):
                        active_event_id = active_lane.get('event_id')

                if getattr(occupancy, 'closed', False):
                    gate_event_id = active_event_id
                else:
                    if slot_pos == 'CONTAINER_1':
                        gate_event_id = active_event_id or getattr(occupancy, 'event_id', None)
                    else:
                        slot_obj = getattr(occupancy, 'slots', {}).get(slot_pos)
                        gate_event_id = active_event_id or (getattr(slot_obj, 'event_id', None) if slot_obj else None)

                if not gate_event_id:
                    for other_cam in self.cameras:
                        if other_cam.gate_id == camera.gate_id and other_cam.id != camera.id:
                            if (getattr(camera, 'source_type', 'live') == 'file' and
                                    getattr(other_cam, 'source_type', 'live') == 'file' and
                                    not getattr(self.settings, 'allow_file_cross_camera_fusion', False)):
                                continue
                            other_occ = self.occupancy[other_cam.id].current
                            if other_occ:
                                time_gap = abs((frame.timestamp - other_occ.first_seen).total_seconds()) if other_occ.first_seen else 999.0
                                if time_gap <= max(self.settings.cross_camera_view_window_seconds, 35.0) and other_occ.clear_since is None:
                                    other_prov_ids = getattr(other_occ, 'provisional_event_ids', {}) or {}
                                    cand = other_prov_ids.get(slot_pos)
                                    if not cand and slot_pos == 'CONTAINER_1':
                                        cand = getattr(other_occ, 'event_id', None) or getattr(other_occ, 'provisional_event_id', None)
                                    if cand:
                                        gate_event_id = cand
                                        break
                prov_ids = getattr(occupancy, 'provisional_event_ids', None)
                if prov_ids is None:
                    prov_ids = occupancy.provisional_event_ids = {}
                event_id = gate_event_id or prov_ids.get(slot_pos)
                if not event_id and slot_pos == 'CONTAINER_1':
                    event_id = getattr(occupancy, 'provisional_event_id', None)
                if not event_id:
                    event_id = str(uuid4())
                prov_ids[slot_pos] = event_id
                if slot_pos == 'CONTAINER_1':
                    occupancy.provisional_event_id = event_id

                self._active_lane_events[f"{camera.gate_id}:{slot_pos}"] = {
                    'event_id': event_id,
                    'last_seen': frame.timestamp,
                    'camera_id': camera.id
                }
                if slot_pos == 'CONTAINER_1':
                    self._active_lane_events[camera.gate_id] = self._active_lane_events[f"{camera.gate_id}:{slot_pos}"]

                state = self._tracks.setdefault(origin, {'pending': False, 'done': False, 'last_ocr': 0., 'seen': frame.timestamp, 'samples': 0, 'last_ocr_ts': None})
                state['seen'] = frame.timestamp
                wall_since_last = time.monotonic() - state['last_ocr']
                if state.get('last_ocr_ts') is not None:
                    diff = frame.timestamp - state['last_ocr_ts']
                    ts_since_last = diff.total_seconds() if hasattr(diff, 'total_seconds') else float(diff)
                else:
                    ts_since_last = float('inf')
                if state['pending'] or state['done']:
                    continue

                # Early-stop for text crops: if active passage session already confirmed container number / iso code,
                # stop queueing redundant text crops of the same code!
                active_sess = None
                if hasattr(self, 'passage_sessions'):
                    if event_id:
                        active_sess = self.passage_sessions.get_session_by_event_id(event_id)
                    if not active_sess:
                        active_sess = self.passage_sessions.get_active_session(camera.gate_id, container_slot=slot_pos)
                if active_sess:
                    if active_sess.finalized:
                        continue
                    # Only early-stop container_number OCR once cross-camera verified (2+ cameras or 3+ high-conf frames)
                    # so Camera 2 and Camera 3 ALWAYS cross-verify Camera 1 and catch single-camera misreads!
                    is_verified = active_sess.is_cross_camera_verified() if hasattr(active_sess, 'is_cross_camera_verified') else bool(active_sess.confirmed_container_number)
                    if track.detection.class_name == 'container_number' and is_verified:
                        continue
                    if track.detection.class_name == 'iso_code' and active_sess.confirmed_iso_code:
                        continue
                    is_sess_track = (
                        track.id in active_sess.tracks_by_camera.get(camera.id, set())
                        or track.id == active_sess.track_id
                        or not active_sess.tracks_by_camera.get(camera.id)
                    )
                    if is_sess_track:
                        if track.detection.class_name == 'container_number' and is_verified:
                            continue
                        if track.detection.class_name == 'iso_code' and active_sess.confirmed_iso_code:
                            continue
                is_stat = bool((active_slot_obj and active_slot_obj.stationary) or getattr(occupancy, 'stationary', False))
                effective_interval = 0.20 if not is_stat else self.settings.ocr_interval_seconds
                if state.get('last_ocr_ts') is not None and ts_since_last < effective_interval:
                    continue
                if getattr(camera, 'source_type', 'live') != 'file' and getattr(frame, 'source_id', '') not in ('test', 'file') and wall_since_last < effective_interval:
                    continue
                if state.get('done'):
                    continue
                has_text_det = any(d.class_name in ('container_number', 'iso_code') for d in detections)
                if track.detection.class_name == 'container':
                    if has_text_det and state.get('samples', 0) >= 2:
                        continue
                    if not has_text_det and state.get('samples', 0) >= 3:
                        continue
                else:
                    has_confirmed = bool(active_sess and active_sess.confirmed_container_number)
                    max_samples = min(6, self.settings.ocr_max_attempts + 2) if has_confirmed else 16
                    if state.get('samples', 0) >= max_samples:
                        continue
                min_hits = 1 if track.detection.class_name in ('container_number', 'iso_code') else min(2, self.settings.min_track_hits)
                if track.hits < min_hits:
                    continue
                if track.detection.class_name not in self.settings.ocr_classes:
                    continue
                # Physical minimum dimensions (aligned with detector limits to avoid discarding valid crops)
                t_bw = max(0.0, track.detection.bbox[2] - track.detection.bbox[0])
                t_bh = max(0.0, track.detection.bbox[3] - track.detection.bbox[1])
                if track.detection.class_name == 'container_number' and (t_bw < 20.0 or t_bh < 8.0):
                    continue
                if track.detection.class_name == 'iso_code' and (t_bw < 12.0 or t_bh < 6.0):
                    continue
                if camera.line_axis and direction == 'UNKNOWN':
                    continue

                # Fast Frame Quality & Blur Filtering: skip blurry frames when we already have candidate samples
                t_filt_start = time.perf_counter()
                is_usable, quality_score, crop_bbox = FastFrameSelector.evaluate_candidate(
                    frame.image, track.detection.bbox, detections, min_blur_threshold=28.0
                )
                filt_ms = (time.perf_counter() - t_filt_start) * 1000.0
                if not is_usable and state.get('samples', 0) > 0:
                    self.metrics.increment('frames_blur_skipped')
                    continue

                # Other cameras create their own exact-frame evidence.
                companion_frames = {}

                is_stat = bool((active_slot_obj and active_slot_obj.stationary) or getattr(occupancy, 'stationary', False))
                ent_done = bool(getattr(occupancy, 'entrance_complete', False) or is_stat)

                job = OCRJob(origin, camera.gate_id, track.id, track.detection, frame, direction,
                             occupancy.first_seen, camera.ocr_roi, tuple(detections), camera.role,
                             companion_frames=companion_frames, slot_position=slot_pos,
                             event_id=event_id, is_stationary=is_stat, entrance_complete=ent_done,
                             is_twin=bool(getattr(occupancy, 'is_twin', False)))

                profiler_rec = self.profiler.new_record(origin)
                profiler_rec.detection_ms = det_ms
                profiler_rec.tracking_ms = track_ms
                profiler_rec.filtering_ms = filt_ms

                try:
                    self.queue.put_nowait(job)
                    self._pending_event_saves[event_id] = self._pending_event_saves.get(event_id, 0) + 1
                    state['pending'] = True
                    state['samples'] = state.get('samples', 0) + 1
                    if active_slot_obj and active_slot_obj.stationary:
                        state['stationary_samples'] = state.get('stationary_samples', 0) + 1
                    state['last_ocr'] = time.monotonic()
                    state['last_ocr_ts'] = frame.timestamp
                except Full:
                    self.metrics.increment('ocr_queue_dropped')

    def _save_ocr_loop(self):
        """Disk I/O is isolated from capture and YOLO. Retry the current write."""
        while not self._stop.is_set():
            try:
                job = self.queue.get(timeout=.2)
            except Empty:
                continue
            try:
                crop = crop_identification(job.frame.image, job.detection.bbox, job.roi)
                while not self._stop.is_set():
                    try:
                        self.ocr_store.save(job, crop)
                        with self._state_lock:
                            if job.event_id in self._pending_event_saves:
                                self._pending_event_saves[job.event_id] = max(0, self._pending_event_saves[job.event_id] - 1)
                        self.ocr_spool_error = None
                        self.metrics.increment('ocr_jobs_saved')
                        with self._state_lock:
                            if job.origin_key in self._tracks:
                                self._tracks[job.origin_key]['pending'] = False
                        break
                    except Exception as exc:
                        self.ocr_spool_error = type(exc).__name__
                        self.metrics.increment('ocr_spool_write_errors')
                        self._stop.wait(1)
            except Exception as exc:
                self.ocr_spool_error = type(exc).__name__
                self.metrics.increment('ocr_spool_write_errors')
                with self._state_lock:
                    if job.origin_key in self._tracks:
                        self._tracks[job.origin_key]['pending'] = False
            finally:
                self.queue.task_done()

    def _queue_passage_candidates(self):
        # Caller holds state lock; at most one in-flight read per text region.
        for passage in self.passages.passages.values():
            if passage.saved:
                continue
            for region in passage.regions:
                if (region.pending or not region.candidates or
                        region.attempts >= self.settings.ocr_max_attempts or
                        max(region.votes.values(), default=0) >= self.settings.ocr_confirmations):
                    continue
                _, frame, detection, detections = region.candidates[0]
                visit_id = passage.visit_id or passage.id
                job = OCRJob(f'passage:{passage.id}:{region.id}', passage.gate_id,
                             passage.track_id, detection, frame, passage.direction,
                             passage.started, (0,0,1,1), detections,
                             event_id=visit_id, passage_id=passage.id, region_id=region.id,
                             passage_metadata={'lane_id':passage.lane_id,'bbox':passage.bbox,
                                               'source_type':passage.source_type})
                try:
                    self.queue.put_nowait(job)
                except Full:
                    return
                region.candidates.pop(0)
                region.pending += 1
                region.attempts += 1

    def _recover_passages(self):
        from app.events.passages import Passage, Region
        for row in self.ocr_store.passage_jobs():
            meta = json.loads(row['metadata'])
            identity = meta.get('passage_id')
            if not identity or self.repository.event(row.get('event_id') or identity):
                continue
            job, _, validation = self.ocr_store.load(row['id'])
            passage = self.passages.passages.setdefault(identity, Passage(identity,
                job.detection.camera_id, job.frame.source_id, job.gate_id,
                job.passage_metadata['lane_id'], job.direction, job.started_at,
                job.frame.timestamp, job.track_id, tuple(job.passage_metadata['bbox']),
                closed=True, ambiguous=True, source_type=job.passage_metadata.get('source_type','file')))
            region = next((r for r in passage.regions if r.id == job.region_id), None)
            if region is None:
                region = Region(id=job.region_id)
                passage.regions.append(region)
            region.attempts += 1
            if row['state'] == 'PENDING':
                region.pending += 1
            elif validation:
                # result decrements pending: preserve outstanding work count.
                region.pending += 1
                self.passages.result(identity, region.id, validation, job)

    def _finalize_passages(self):
        from dataclasses import replace
        with self._state_lock:
            self._queue_passage_candidates()
            ready = [group for group in self.passages.groups() if all(p.closed and not p.saved and
                     all(not r.pending and (not r.candidates or r.attempts >= self.settings.ocr_max_attempts or
                         max(r.votes.values(), default=0) >= self.settings.ocr_confirmations) for r in p.regions) for p in group)]
        for group in ready:
            if any(self.ocr_store.passage_pending(p.id) for p in group):
                continue
            first = min(group, key=lambda p:(p.started,p.id))
            passage = replace(first, id=(first.visit_id or first.id), regions=[r for p in group for r in p.regions],
                              ambiguous=any(p.ambiguous for p in group))
            self.repository.save_passage(passage, self.snapshots, self.settings.ocr_confirmations)
            with self._state_lock:
                for p in group:
                    p.saved = True
                    self.passages.passages.pop(p.id, None)
                    self.ocr_store.link_passage(p.id, passage.id)

    def _execute_ocr(self, job, crop=None, profiler_record=None):
        started = time.monotonic()
        read = None
        validation = None
        targeted_text_seen = False
        t_iso_total = 0.0

        if crop is None and getattr(job, 'frame', None) and getattr(job.frame, 'image', None) is not None:
            crop = crop_identification(job.frame.image, job.detection.bbox, job.roi)

        # 1. DIRECT TARGETED TEXT OCR:
        # If YOLO already detected the text box (container_number / iso_code), run OCR
        # directly on that small cropped region first.
        if getattr(job, 'all_detections', None) and getattr(job, 'frame', None) and getattr(job.frame, 'image', None) is not None:
            c_box = job.detection.bbox
            c_w = max(1.0, c_box[2] - c_box[0])
            c_h = max(1.0, c_box[3] - c_box[1])
            margin = 0 if job.detection.class_name in ("container", "container_object") else 80

            cointainer_candidates = []
            feet_candidates = []

            for d in job.all_detections:
                if d.camera_id != job.frame.camera_id or d.frame_timestamp != job.frame.timestamp:
                    continue
                cls_name = d.class_name.lower()
                fc_x = (d.bbox[0] + d.bbox[2]) / 2
                fc_y = (d.bbox[1] + d.bbox[3]) / 2
                within = (
                    c_box[0] - margin <= fc_x <= c_box[2] + margin and
                    c_box[1] - margin <= fc_y <= c_box[3] + margin
                )
                if not within:
                    continue

                if cls_name == 'container_number':
                    cointainer_candidates.append(d)
                elif cls_name == 'iso_code':
                    feet_candidates.append(d)

            # Enforce reasonable physical dimensions (at least 30px wide, 10px high)
            cointainer_candidates = [
                d for d in cointainer_candidates
                if (d.bbox[2] - d.bbox[0]) >= 30.0 and (d.bbox[3] - d.bbox[1]) >= 10.0
            ]
            cointainer_candidates.sort(
                key=lambda d: (d.confidence or 0.8) * math.sqrt(max(1.0, d.bbox[2]-d.bbox[0]) * max(1.0, d.bbox[3]-d.bbox[1])),
                reverse=True
            )
            feet_candidates = [
                d for d in feet_candidates
                if (d.bbox[2] - d.bbox[0]) >= 16.0 and (d.bbox[3] - d.bbox[1]) >= 8.0
            ]
            feet_candidates.sort(key=lambda d: d.confidence, reverse=True)
            targeted_text_seen = bool(cointainer_candidates or feet_candidates)

            img_h, img_w = job.frame.image.shape[:2]

            # Direct OCR on 'container_number' text crops first
            for d in cointainer_candidates:
                bw = max(1.0, d.bbox[2] - d.bbox[0])
                bh = max(1.0, d.bbox[3] - d.bbox[1])
                pad_x = max(25, int(bw * 0.15))
                pad_y = max(15, int(bh * 0.25))
                y1 = max(0, int(d.bbox[1]) - pad_y)
                y2 = min(img_h, int(d.bbox[3]) + pad_y)
                x1 = max(0, int(d.bbox[0]) - pad_x)
                x2 = min(img_w, int(d.bbox[2]) + pad_x)
                sub_crop = job.frame.image[y1:y2, x1:x2]
                if sub_crop.size > 0:
                    sub_r = self.ocr.read(sub_crop)
                    t_val0 = time.perf_counter()
                    sub_v = self.validator.validate(sub_r)
                    t_iso_total += (time.perf_counter() - t_val0) * 1000.0
                    if not sub_v.valid_check_digit:
                        rec_text = recover_boxed_check_digit(sub_crop, sub_r.raw_text)
                        if rec_text != sub_r.raw_text:
                            sub_r = OCRRead(rec_text, sub_r.confidence)
                            sub_v = self.validator.validate(sub_r)
                    if not sub_v.valid_check_digit:
                        vis_text = recover_visual_confusion(sub_r.raw_text)
                        if vis_text != sub_r.raw_text:
                            sub_r = OCRRead(vis_text, sub_r.confidence)
                            sub_v = self.validator.validate(sub_r)
                    if not sub_v.valid_check_digit:
                        zero_text = recover_zero_o_confusion(sub_r.raw_text)
                        if zero_text != sub_r.raw_text:
                            sub_r = OCRRead(zero_text, sub_r.confidence)
                            sub_v = self.validator.validate(sub_r)
                    if not sub_v.valid_check_digit and (sub_crop.shape[0] >= 1.2 * sub_crop.shape[1] or not sub_r.raw_text.strip()):
                        import cv2
                        for rot_code in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
                            rot_crop = cv2.rotate(sub_crop, rot_code)
                            rot_r = self.ocr.read(rot_crop)
                            t_val0 = time.perf_counter()
                            rot_v = self.validator.validate(rot_r)
                            t_iso_total += (time.perf_counter() - t_val0) * 1000.0
                            if not rot_v.valid_check_digit:
                                vis_rot = recover_visual_confusion(rot_r.raw_text)
                                if vis_rot != rot_r.raw_text:
                                    rot_r = OCRRead(vis_rot, rot_r.confidence)
                                    rot_v = self.validator.validate(rot_r)
                            if rot_v.valid_check_digit or (not sub_v.valid_check_digit and rot_v.confidence > sub_v.confidence and len(rot_v.normalized_text) >= 4):
                                sub_r, sub_v = rot_r, rot_v
                                if sub_v.valid_check_digit:
                                    break
                    if sub_v.valid_check_digit:
                        read = sub_r
                        validation = sub_v
                        break
                    elif validation is None or (sub_v.confidence > validation.confidence and len(sub_v.normalized_text) >= 4):
                        read = sub_r
                        validation = sub_v

            # Read ISO code if not yet identified
            if not (validation and validation.size_type) and feet_candidates:
                for fd in feet_candidates:
                    pad = 10
                    fy1 = max(0, int(fd.bbox[1]) - pad)
                    fy2 = min(img_h, int(fd.bbox[3]) + pad)
                    fx1 = max(0, int(fd.bbox[0]) - pad)
                    fx2 = min(img_w, int(fd.bbox[2]) + pad)
                    f_crop = job.frame.image[fy1:fy2, fx1:fx2]
                    if f_crop.size > 0:
                        iso_reader = getattr(self.ocr, 'read_iso', self.ocr.read)
                        f_r = iso_reader(f_crop)
                        iso_c, human_s = extract_iso_size_code(f_r.raw_text)
                        if iso_c:
                            if validation:
                                validation = Validation(
                                    raw_text=f"{validation.raw_text} {f_r.raw_text}",
                                    normalized_text=validation.normalized_text,
                                    confidence=validation.confidence,
                                    valid_format=validation.valid_format,
                                    valid_check_digit=validation.valid_check_digit,
                                    validation_status=validation.validation_status,
                                    size_type=iso_c
                                )
                            else:
                                validation = Validation(
                                    raw_text=f_r.raw_text, normalized_text='', confidence=f_r.confidence,
                                    valid_format=True, valid_check_digit=False,
                                    validation_status='VALID_SIZE_CODE', size_type=iso_c
                                )
                            break

            # (feet_candidates are strictly for ISO size codes, never container numbers)

        # 2. FALLBACK TO MAIN CONTAINER CROP
        if (validation is None or not validation.valid_check_digit) and crop is not None:
            main_read = self.ocr.read(crop)
            t_val0 = time.perf_counter()
            main_val = self.validator.validate(main_read)
            t_iso_total += (time.perf_counter() - t_val0) * 1000.0
            if not main_val.valid_check_digit:
                rec_text = recover_boxed_check_digit(crop, main_read.raw_text)
                if rec_text != main_read.raw_text:
                    main_read = OCRRead(rec_text, main_read.confidence)
                    main_val = self.validator.validate(main_read)
            if not main_val.valid_check_digit:
                zero_text = recover_zero_o_confusion(main_read.raw_text)
                if zero_text != main_read.raw_text:
                    main_read = OCRRead(zero_text, main_read.confidence)
                    main_val = self.validator.validate(main_read)
            if validation is None or main_val.valid_check_digit or main_val.confidence > validation.confidence:
                if validation and validation.size_type and main_val.valid_check_digit:
                    main_val = Validation(
                        raw_text=f"{main_val.raw_text} {validation.raw_text}",
                        normalized_text=main_val.normalized_text,
                        confidence=main_val.confidence,
                        valid_format=main_val.valid_format,
                        valid_check_digit=main_val.valid_check_digit,
                        validation_status=main_val.validation_status,
                        size_type=validation.size_type
                    )
                read = main_read
                validation = main_val

        # 3. FULL FRAME SCAN FALLBACK:
        # Prioritize targeted number crops over full-frame scans.
        # Only run full-frame scan AT MOST ONCE per vehicle passage if targeted crops found no number.
        passage_key = str(getattr(job, 'event_id', None) or getattr(job, 'passage_id', None) or job.origin_key)
        already_full_scanned = passage_key in self._full_frame_scans

        # Also skip if container number is already confirmed for this passage
        is_already_confirmed = False
        if getattr(job, 'event_id', None) and self.repository:
            try:
                ev_check = self.repository.event(job.event_id)
                if ev_check and ev_check.get('status') == 'CONFIRMED' and ev_check.get('container_number'):
                    is_already_confirmed = True
            except Exception:
                pass

        if (validation is None or not validation.valid_check_digit) and not already_full_scanned and not is_already_confirmed and getattr(job, 'frame', None) and getattr(job.frame, 'image', None) is not None:
            self._full_frame_scans.add(passage_key)
            if len(self._full_frame_scans) > 2000:
                self._full_frame_scans.clear()
            full_img = job.frame.image
            full_read = self.ocr.read(full_img)
            t_val0 = time.perf_counter()
            full_val = self.validator.validate(full_read)
            t_iso_total += (time.perf_counter() - t_val0) * 1000.0
            if full_val.valid_check_digit:
                read = full_read
                validation = full_val

        ocr_duration = time.monotonic() - started
        self.metrics.latency('ocr', ocr_duration)
        if profiler_record:
            profiler_record.ocr_ms = ocr_duration * 1000.0
            profiler_record.iso_validation_ms = t_iso_total

        return read, validation

    def _process_saved_ocr(self, job_id):
        try:
            job, crop, validation = self.ocr_store.load(job_id)
        except (FileNotFoundError, OSError) as exc:
            log.warning('ocr_spool_image_missing', extra={'job_id': job_id,
                         'error_type': type(exc).__name__}, exc_info=False)
            self.ocr_store.complete(job_id)
            return
        if job.passage_id and job.passage_id not in self.passages.passages:
            from app.events.passages import Passage, Region
            with self._state_lock:
                passage = Passage(job.passage_id, job.detection.camera_id, job.frame.source_id,
                    job.gate_id, job.passage_metadata['lane_id'], job.direction, job.started_at,
                    job.frame.timestamp, job.track_id, tuple(job.passage_metadata['bbox']),
                    closed=True, ambiguous=True, source_type=job.passage_metadata.get('source_type','file'),
                    visit_id=getattr(job, 'event_id', None) or job.passage_id)
                self.passages.passages[job.passage_id] = passage
        if job.passage_id:
            from app.events.passages import Region
            with self._state_lock:
                passage = self.passages.passages[job.passage_id]
                if not any(r.id == job.region_id for r in passage.regions):
                    passage.regions.append(Region(id=job.region_id, pending=1))
        with self._state_lock:
            track_state = self._tracks.get(job.origin_key)
            if (track_state and track_state.get('done')) or job.origin_key in self._confirmed_origins:
                prior = self.ocr_store.evidence(job.origin_key, self.settings.ocr_max_attempts)
                self.ocr_store.complete(job_id, prior.event_id or getattr(job, 'event_id', None))
                return


        prior = self.ocr_store.evidence(job.origin_key, self.settings.ocr_max_attempts)
        if prior.event_id:
            prior_ev = self.repository.event(prior.event_id)
            if prior_ev and prior_ev.get('status') == 'CONFIRMED':
                if not prior_ev.get('iso_code_1') and not prior_ev.get('container_size'):
                    pass
                elif prior_ev.get('container_number'):
                    self.ocr_store.complete(job_id, prior.event_id)
                    self._confirm_occupancy(job, prior.event_id)
                    return
        if validation is None:
            read, validation = self._execute_ocr(job, crop=crop)
            self.ocr_store.save_validation(job_id, validation)
        if job.passage_id:
            with self._state_lock:
                self.passages.result(job.passage_id, job.region_id, validation, job)
            self.ocr_store.complete(job_id, job.passage_id)
            return

        self.events.evidence[job.origin_key] = self.ocr_store.evidence(job.origin_key, self.settings.ocr_max_attempts)
        result = None
        try:
            expected = getattr(validation, 'normalized_text', None) if (validation and getattr(validation, 'valid_check_digit', False)) else None
            additional = {}
            slot_pos = job.slot_position or 'CONTAINER_1'
            target_session = None
            if getattr(job, 'event_id', None) and hasattr(self, 'passage_sessions'):
                target_session = self.passage_sessions.get_session_by_event_id(job.event_id)
            if not target_session and hasattr(self, 'passage_sessions'):
                cand_sess = self.passage_sessions.get_active_session(job.gate_id, container_slot=slot_pos)
                if cand_sess and not cand_sess.finalized:
                    target_session = cand_sess
            active_session = target_session

            if hasattr(self, 'manager') and hasattr(self.manager, 'workers'):
                for c in self.cameras:
                    if c.gate_id == job.gate_id and c.id != job.frame.camera_id and getattr(c, 'enabled', True):
                        # 1. Strictly prefer best frame captured DURING this specific container's passage session
                        if target_session and target_session.captured_frames.get(c.id):
                            from app.database.repositories.gate import is_distinct_container
                            exp_num = expected or getattr(target_session, 'confirmed_container_number', None)
                            if exp_num and getattr(target_session, 'confirmed_container_number', None):
                                if is_distinct_container(exp_num, target_session.confirmed_container_number):
                                    continue

                            c_candidates = []
                            for f in target_session.captured_frames[c.id]:
                                if getattr(f, 'image', None) is None:
                                    continue
                                if exp_num and getattr(f, 'ocr_read', None):
                                    c_val = f.ocr_read if hasattr(f.ocr_read, 'normalized_text') else getattr(f.ocr_read, 'normalized_text', '')
                                    c_read = getattr(c_val, 'normalized_text', '') or str(c_val)
                                    if c_read and len(c_read) == 11 and is_distinct_container(exp_num, c_read):
                                        continue
                                c_candidates.append(f)

                            if c_candidates:
                                def _c_sort_key(cand_f):
                                    m_id = 0
                                    if exp_num and getattr(cand_f, 'ocr_read', None):
                                        r_val = getattr(cand_f.ocr_read, 'normalized_text', '')
                                        if r_val == exp_num:
                                            m_id = 1
                                    c_area = 0.0
                                    has_c = 0
                                    for d in (cand_f.detections or []):
                                        c_name = getattr(d, 'class_name', '').lower()
                                        if c_name in ('container', 'cointainer', 'container_object', 'container_number', 'iso_code'):
                                            has_c = 1
                                            bbox = getattr(d, 'bbox', None)
                                            if bbox and len(bbox) == 4:
                                                area = max(0.0, float(bbox[2] - bbox[0])) * max(0.0, float(bbox[3] - bbox[1]))
                                                c_area = max(c_area, area)
                                    prominent = 1 if c_area >= 30000.0 else 0
                                    return (m_id, prominent, has_c, c_area, cand_f.quality_score)

                                best_c = max(c_candidates, key=_c_sort_key)
                                if any(getattr(d, 'class_name', '').lower() in ('container', 'cointainer', 'container_object', 'container_number', 'iso_code') for d in (best_c.detections or [])):
                                    additional[c.id] = best_c.image
                                    continue

                        # 2. Only fallback to live worker frame if strictly contemporaneous (<= 0.4s) and lane session has not cleared.
                        # Strict container isolation: NEVER pull live worker frame if multiple containers/twin trailers are active!
                        has_multiple_containers = bool(
                            getattr(self, 'passage_sessions', None) and
                            self.passage_sessions.get_active_session(job.gate_id, container_slot='CONTAINER_1') and
                            self.passage_sessions.get_active_session(job.gate_id, container_slot='CONTAINER_2')
                        )
                        w = self.manager.workers.get(c.id)
                        if w and not has_multiple_containers and (not target_session or (target_session.clear_since is None and not target_session.finalized)):
                            latest_f = w.latest()
                            if latest_f and getattr(latest_f, 'image', None) is not None:
                                time_delta = abs((latest_f.timestamp - job.frame.timestamp).total_seconds())
                                if time_delta <= 0.4:
                                    prev = self._preview_detections.get(c.id)
                                    prev_dets = prev[2] if prev and len(prev) >= 3 else ()
                                    has_cntr = any(
                                        getattr(d, 'class_name', '') in ('container', 'container_object')
                                        for d in prev_dets
                                    )
                                    if has_cntr:
                                        additional[c.id] = latest_f.image
            expected = validation.normalized_text if validation and validation.valid_check_digit else None
            proof = self.ocr_store.best_proof(job.origin_key, job_id, expected) or job
            ongoing = job.event_id
            # A delayed job owns its original event. Never bind it to the current
            # lane occupant or a different container slot.
            self.passage_sessions.record_ocr_result(job.gate_id, validation,
                container_slot=slot_pos, event_id=job.event_id, proof_job=job)
            if not ongoing and active_session:
                if not active_session.event_id:
                    active_session.event_id = str(uuid4())
                ongoing = active_session.event_id
            if not ongoing:
                with self._state_lock:
                    if slot_pos == 'CONTAINER_1':
                        active_lane = self._active_lane_events.get(f"{job.gate_id}:{slot_pos}") or self._active_lane_events.get(job.gate_id)
                    else:
                        active_lane = self._active_lane_events.get(f"{job.gate_id}:{slot_pos}")
                    if active_lane and active_lane.get('event_id'):
                        is_recent = True
                        if active_lane.get('finalized_at'):
                            is_recent = (time.monotonic() - active_lane['finalized_at']) <= max(getattr(self.settings, 'dedup_seconds', 35.0), 35.0)
                        if is_recent:
                            lane_num = active_lane.get('container_number')
                            val_num = validation.normalized_text if (validation and validation.valid_check_digit) else None
                            from app.database.repositories.gate import is_distinct_container
                            if lane_num and val_num and is_distinct_container(lane_num, val_num):
                                ongoing = None
                            else:
                                lane_ts = active_lane.get('last_seen')
                                frame_ts = getattr(getattr(job, 'frame', None), 'timestamp', None)
                                time_diff = abs((frame_ts - lane_ts).total_seconds()) if (lane_ts and frame_ts) else 999.0
                                if time_diff <= 5.0:
                                    ongoing = active_lane.get('event_id')
                                else:
                                    ongoing = None
            result = self.events.observe(job, validation, additional_frames=additional,
                                         proof_job=proof, ongoing_event_id=ongoing)
            self.ocr_store.complete(job_id, result[0] if result else None)
        finally:
            self.events.evidence.pop(job.origin_key, None)
        with self._state_lock:
            state = self._tracks.get(job.origin_key)
            if state:
                state['pending'] = False
                ev = self.repository.event(result[0]) if result else None
                if ev:
                    state['done'] = bool(ev.get('container_number'))
                else:
                    state['done'] = False
        if result:
            self._confirm_occupancy(job, result[0])
            ev = self.repository.event(result[0])
            if ev and ev.get('status') == 'CONFIRMED':
                is_done = bool(ev.get('container_number'))
                if is_done:
                    with self._state_lock:
                        self._confirmed_origins.add(job.origin_key)
                    self.ocr_store.cancel_pending(job.origin_key, result[0])
            self.metrics.increment('events_created' if result[1] else 'evidence_associated')
            self.metrics.latency('event', (utcnow() - job.started_at).total_seconds())

    def _confirm_occupancy(self, job, event_id):
        event = self.repository.event(event_id)
        if event and event['status'] == 'CONFIRMED':
            with self._state_lock:
                num = event.get('container_number')
                for view in self.cameras:
                    if view.gate_id == job.gate_id and view.id in self.occupancy:
                        self.occupancy[view.id].confirm(job.origin_key, event_id, num)
                slot_pos = getattr(job, 'slot_position', 'CONTAINER_1') or 'CONTAINER_1'
                self._active_lane_events[f"{job.gate_id}:{slot_pos}"] = {
                    'event_id': event_id,
                    'container_number': num,
                    'last_seen': job.frame.timestamp,
                    'camera_id': job.detection.camera_id
                }
                if slot_pos == 'CONTAINER_1':
                    self._active_lane_events[job.gate_id] = self._active_lane_events[f"{job.gate_id}:{slot_pos}"]

    def _finalize_passage_session(self, session):
        # Stage before touching event DB. A crash/failure leaves the entire
        # session available to the restart-safe worker, including best images.
        self.passage_outbox.save(session)
        self._retry_passage_finalizations()
        with self._state_lock:
            # Retain finalized event info for the dedup window so trailing OCR jobs in flight bind to it
            self._active_lane_events[f"{session.gate_id}:{session.container_slot}"] = {
                'event_id': session.event_id,
                'container_number': session.confirmed_container_number,
                'last_seen': session.last_seen,
                'finalized_at': time.monotonic(),
                'camera_id': session.cameras[0] if session.cameras else None
            }
            if session.container_slot == 'CONTAINER_1':
                self._active_lane_events[session.gate_id] = self._active_lane_events[f"{session.gate_id}:{session.container_slot}"]
            for view in self.cameras:
                if view.gate_id == session.gate_id and view.id in self.occupancy:
                    occ = self.occupancy[view.id].current
                    if occ and (getattr(occ, 'event_id', None) == session.event_id or getattr(occ, 'provisional_event_id', None) == session.event_id):
                        other_active = self.passage_sessions.get_active_session(session.gate_id,
                            container_slot='CONTAINER_2' if session.container_slot == 'CONTAINER_1' else 'CONTAINER_1')
                        if not other_active:
                            self.occupancy[view.id].current = None

    def _retry_passage_finalizations(self):
        with self._passage_commit_lock:
            for session in self.passage_outbox.ready():
                with self._state_lock:
                    saving = self._pending_event_saves.get(session.event_id, 0)
                if saving or self.ocr_store.event_pending(session.event_id):
                    continue
                self._commit_passage_session(session)

    def _passage_retry_loop(self):
        while not self._stop.is_set():
            try:
                self._retry_passage_finalizations()
            except Exception as exc:
                log.warning('passage_retry_store_error', extra={'error_type': type(exc).__name__})
            self._stop.wait(1)

    def _commit_passage_session(self, session):
        try:
            # Multi-camera fallback OCR sweep: if no container number was confirmed during transit,
            # run OCR on the sharpest frames recorded from all camera angles on this gate.
            if not session.confirmed_container_number and self.ocr:
                for cam_id, cand_list in (session.captured_frames or {}).items():
                    if session.confirmed_container_number:
                        break
                    for f_cand in sorted(cand_list, key=lambda f: f.quality_score, reverse=True):
                        if f_cand.image is None or getattr(f_cand.image, 'size', 0) == 0:
                            continue
                        img_h, img_w = f_cand.image.shape[:2]
                        # 1. First try any container_number text crops detected on this sharp frame
                        num_dets = [d for d in (f_cand.detections or []) if getattr(d, 'class_name', '') == 'container_number']
                        for nd in num_dets:
                            pad_x = max(20, int((nd.bbox[2] - nd.bbox[0]) * 0.15))
                            pad_y = max(15, int((nd.bbox[3] - nd.bbox[1]) * 0.25))
                            y1 = max(0, int(nd.bbox[1]) - pad_y)
                            y2 = min(img_h, int(nd.bbox[3]) + pad_y)
                            x1 = max(0, int(nd.bbox[0]) - pad_x)
                            x2 = min(img_w, int(nd.bbox[2]) + pad_x)
                            crop = f_cand.image[y1:y2, x1:x2]
                            if crop.size > 0:
                                r = self.ocr.read(crop)
                                val = self.validator.validate(r)
                                if val and not val.valid_check_digit:
                                    rec_box = recover_boxed_check_digit(crop, r.raw_text)
                                    if rec_box and rec_box != r.raw_text:
                                        rec_v = self.validator.validate(OCRRead(rec_box, r.confidence))
                                        if rec_v and rec_v.valid_check_digit:
                                            val = rec_v
                                    if not val.valid_check_digit:
                                        vis_txt = recover_visual_confusion(r.raw_text) or recover_zero_o_confusion(r.raw_text)
                                        if vis_txt and vis_txt != r.raw_text:
                                            rec_v = self.validator.validate(OCRRead(vis_txt, r.confidence))
                                            if rec_v and rec_v.valid_check_digit:
                                                val = rec_v
                                if val and (val.valid_check_digit or (len(val.normalized_text or '') == 11 and val.confidence >= 0.40)):
                                    session.add_ocr_candidate(val)
                                    if session.confirmed_container_number:
                                        break
                        if session.confirmed_container_number:
                            break
                        # 2. Next try targeted ISO 6346 identification zones and container crops on this sharp frame
                        cntr_dets = [d for d in (f_cand.detections or []) if getattr(d, 'class_name', '') in ('container', 'container_object')]
                        for cd in cntr_dets:
                            cy1 = max(0, int(cd.bbox[1]))
                            cy2 = min(img_h, int(cd.bbox[3]))
                            cx1 = max(0, int(cd.bbox[0]))
                            cx2 = min(img_w, int(cd.bbox[2]))
                            cw = cx2 - cx1
                            ch = cy2 - cy1
                            # Sub-crops prioritized by ISO 6346 marking standards:
                            # Zone 1: Top-Right Quadrant (standard container number & ISO code position)
                            # Zone 2: Mid/Lower-Right (door center markings)
                            # Zone 3: Full container body crop
                            crops_to_try = []
                            if cw >= 80 and ch >= 60:
                                crops_to_try.append(f_cand.image[cy1:min(img_h, cy1 + int(ch * 0.50)), max(0, cx1 + int(cw * 0.45)):cx2])
                                crops_to_try.append(f_cand.image[max(0, cy1 + int(ch * 0.35)):min(img_h, cy1 + int(ch * 0.85)), max(0, cx1 + int(cw * 0.45)):cx2])
                            crops_to_try.append(f_cand.image[cy1:cy2, cx1:cx2])

                            for c_crop in crops_to_try:
                                if c_crop is not None and getattr(c_crop, 'size', 0) > 0:
                                    r = self.ocr.read(c_crop)
                                    val = self.validator.validate(r)
                                    if val and not val.valid_check_digit:
                                        rec_box = recover_boxed_check_digit(c_crop, r.raw_text)
                                        if rec_box and rec_box != r.raw_text:
                                            rec_v = self.validator.validate(OCRRead(rec_box, r.confidence))
                                            if rec_v and rec_v.valid_check_digit:
                                                val = rec_v
                                        if not val.valid_check_digit:
                                            vis_txt = recover_visual_confusion(r.raw_text) or recover_zero_o_confusion(r.raw_text)
                                            if vis_txt and vis_txt != r.raw_text:
                                                rec_v = self.validator.validate(OCRRead(vis_txt, r.confidence))
                                                if rec_v and rec_v.valid_check_digit:
                                                    val = rec_v
                                    if val and (val.valid_check_digit or (len(val.normalized_text or '') == 11 and val.confidence >= 0.40)):
                                        session.add_ocr_candidate(val)
                                        if session.confirmed_container_number:
                                            break
                                if session.confirmed_container_number:
                                    break
                            if session.confirmed_container_number:
                                break
                        if session.confirmed_container_number:
                            break

            event_id = self.repository.finalize_passage_session(session, self.snapshots)
            self.passage_outbox.complete(session.event_id)
            self.passage_sessions.acknowledge(session.event_id)
            # Unconditionally cancel pending OCR crops for this finalized passage so the queue stays lean
            self.ocr_store.cancel_event_pending(session.event_id)
            if event_id and event_id != session.event_id:
                self.ocr_store.cancel_event_pending(event_id)
            event = self.repository.event(event_id)
            if event and event.get('status') == 'CONFIRMED' and event.get('container_number'):
                if hasattr(self.dispatcher, 'mark_evidence_ready'):
                    self.dispatcher.mark_evidence_ready(event_id)
                stage = 'PUT' if event.get('cloud_event_id') else 'POST'
                self.dispatcher.enqueue(None, event_id, stage=stage)
                self.metrics.increment('passage_sessions_finalized')
                if event_id == session.event_id and session.direction in ('EXIT', 'OUT', 'GATE_OUT'):
                    try:
                        self.emit_alert(
                            alert_type='GATE_OUT',
                            title='Gate OUT Movement',
                            message=f'Container {event.get("container_number")} exiting on lane {session.gate_id}',
                            level='WARNING',
                            container_number=event.get('container_number'),
                            event_id=event_id,
                            buzzer=True
                        )
                    except Exception:
                        pass
                log.info('multi_camera_passage_session_completed', extra={
                    'session_id': session.session_id,
                    'event_id': event_id,
                    'gate_id': session.gate_id,
                    'container_number': event.get('container_number'),
                    'snapshot_count': len(event.get('snapshots') or [])
                })
        except Exception as exc:
            err_name = type(exc).__name__
            if err_name == 'IntegrityError':
                # Permanent DB constraint error (e.g. duplicate/retired session) — retire poison pill
                self.passage_outbox.complete(session.event_id)
                log.warning('passage_session_finalization_retired_integrity_error',
                            extra={'event_id': session.event_id, 'error': str(exc)[:200]})
            else:
                self.passage_outbox.retry(session.event_id, err_name)
                log.warning('passage_session_finalization_error',
                            extra={'event_id': session.event_id, 'error': str(exc)[:200]})

    def _ocr_loop(self):
        while not self._stop.is_set():
            job_id = None
            try:
                job_id = self.ocr_store.next_id()
                self._finalize_passages()
                if job_id is None:
                    try:
                        with self._state_lock:
                            protected = tuple(v.current.origin for v in self.occupancy.values() if v.current)
                            protected += tuple(f'passage:{p.id}:{r.id}' for p in self.passages.passages.values() for r in p.regions)
                        self.ocr_store.clean_completed(max_age_seconds=10, protected_origins=protected)
                    except Exception:
                        pass
                    self._stop.wait(.05)
                    continue
                self._process_saved_ocr(job_id)
                self.last_processing_error = None
            except Exception as exc:
                self.last_processing_error = type(exc).__name__
                self.metrics.increment('ocr_job_errors')
                log.error('saved_ocr_failed', extra={'error_type': type(exc).__name__}, exc_info=True)
                if job_id is not None:
                    try:
                        self.ocr_store.retry(job_id, type(exc).__name__)
                    except Exception:
                        self.ocr_spool_error = 'RetryWriteFailed'
                self._stop.wait(.05)

import pytest
from datetime import datetime, timedelta
import numpy as np
from unittest.mock import MagicMock

from app.config.settings import CameraConfig, Settings
from app.domain import Detection, Frame, OCRRead, Validation
from app.runtime import GateRuntime


def create_mock_frame(camera_id, t, sequence=1):
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    return Frame(camera_id, t, sequence, img, 'live')


def test_sequential_twin_20ft_containers(settings, camera, repository, snapshots):
    """
    Test trailer with two 20ft containers passing SEQUENTIALLY across the camera:
    Frames 0-5: Container 1 (ABCU1234560, 22G1) passes through. Only C1 in frame.
    Frames 6-7: Small gap between containers.
    Frames 8-13: Container 2 (XYZU7654323, 22G1) passes through. Only C2 in frame.
    Frames 14-20: Truck clears gate.
    
    MUST produce 2 independent confirmed events:
    Event 1: ABCU1234560 (CONTAINER_1)
    Event 2: XYZU7654323 (CONTAINER_2)
    """
    camera.gate_exit_axis = 'x'
    camera.gate_exit_positive = True
    camera.occupancy_roi = (0.0, 0.0, 1.0, 1.0)
    repository.sync_cameras([camera])

    runtime = GateRuntime(settings, [camera], repository, snapshots)
    runtime.dispatcher = MagicMock()
    runtime.dispatcher.enqueue = MagicMock()

    def mock_ocr(job, crop=None, **kwargs):
        # Identify by slot_position
        slot = getattr(job, 'slot_position', 'CONTAINER_1') or 'CONTAINER_1'
        if slot == 'CONTAINER_1':
            if job.detection.class_name == 'iso_code':
                return OCRRead('22G1', 0.95), Validation('22G1', '22G1', 0.95, False, False, 'VALID_SIZE_CODE', size_type='22G1')
            return OCRRead('ABCU1234560', 0.98), Validation('ABCU1234560', 'ABCU1234560', 0.98, True, True, 'VALID', size_type='22G1')
        else:
            if job.detection.class_name == 'iso_code':
                return OCRRead('22G1', 0.94), Validation('22G1', '22G1', 0.94, False, False, 'VALID_SIZE_CODE', size_type='22G1')
            return OCRRead('XYZU7654323', 0.97), Validation('XYZU7654323', 'XYZU7654323', 0.97, True, True, 'VALID', size_type='22G1')

    runtime._execute_ocr = mock_ocr

    base_time = datetime(2026, 9, 15, 10, 0, 0)

    # 1. Container 1 passes (Track 1) moving forward
    for frame_idx in range(6):
        t = base_time + timedelta(milliseconds=frame_idx * 200)
        frame = create_mock_frame(camera.id, t, sequence=frame_idx + 1)
        dx = frame_idx * 30.0
        dets = [
            Detection(camera.id, t, 'container', 0.95, (200.0 + dx, 100.0, 500.0 + dx, 380.0)),
            Detection(camera.id, t, 'container_number', 0.93, (250.0 + dx, 150.0, 450.0 + dx, 190.0)),
            Detection(camera.id, t, 'iso_code', 0.90, (250.0 + dx, 200.0, 350.0 + dx, 230.0)),
        ]
        class FrameDetector:
            def __init__(self, d): self.d = d
            def detect(self, f): return self.d

        runtime.detector = FrameDetector(dets)
        runtime.process_frame(camera, frame)

    # Process saved OCR jobs so Container 1 is confirmed
    while not runtime.queue.empty():
        job = runtime.queue.get_nowait()
        from app.ocr.container_ocr import crop_identification
        crop = crop_identification(job.frame.image, job.detection.bbox, job.roi)
        job_id = runtime.ocr_store.save(job, crop)
        runtime._pending_event_saves[job.event_id] = max(0, runtime._pending_event_saves.get(job.event_id, 0) - 1)
        runtime._process_saved_ocr(job_id)
        runtime.queue.task_done()

    # 2. Container 2 enters (Track 2) trailing behind
    for frame_idx in range(6, 12):
        t = base_time + timedelta(milliseconds=frame_idx * 200)
        frame = create_mock_frame(camera.id, t, sequence=frame_idx + 1)
        dx = (frame_idx - 6) * 30.0
        dets = [
            Detection(camera.id, t, 'container', 0.95, (10.0 + dx, 100.0, 310.0 + dx, 380.0)),
            Detection(camera.id, t, 'container_number', 0.93, (50.0 + dx, 150.0, 250.0 + dx, 190.0)),
            Detection(camera.id, t, 'iso_code', 0.90, (50.0 + dx, 200.0, 150.0 + dx, 230.0)),
        ]
        runtime.detector = FrameDetector(dets)
        runtime.process_frame(camera, frame)
        curr_tracks = [t.id for t in runtime.tracker[camera.id].tracks.values()]
        s1 = runtime.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_1')
        s2 = runtime.passage_sessions.get_active_session(camera.gate_id, container_slot='CONTAINER_2')
        print(f"Frame {frame_idx}: tracks={curr_tracks}, s1={s1.session_id if s1 else None}, s2={s2.session_id if s2 else None}")

    # Process saved OCR jobs for Container 2
    while not runtime.queue.empty():
        job = runtime.queue.get_nowait()
        crop = crop_identification(job.frame.image, job.detection.bbox, job.roi)
        job_id = runtime.ocr_store.save(job, crop)
        runtime._pending_event_saves[job.event_id] = max(0, runtime._pending_event_saves.get(job.event_id, 0) - 1)
        runtime._process_saved_ocr(job_id)
        runtime.queue.task_done()

    # 3. Truck clears gate
    clear_start = base_time + timedelta(seconds=4)
    for clear_idx in range(8):
        t_clear = clear_start + timedelta(seconds=clear_idx + 1)
        clear_frame = Frame(camera.id, t_clear, 100 + clear_idx, np.zeros((480, 640, 3), dtype=np.uint8), 'live')
        runtime.detector = FrameDetector([])
        runtime.process_frame(camera, clear_frame)

    events_data = repository.events(limit=10)
    items = events_data['items']
    print('Events items:', [(it['container_number'], it['status']) for it in items])
    nums = [it.get('container_number') for it in items]
    assert 'ABCU1234560' in nums, f"Container 1 missing in {nums}"
    assert 'XYZU7654323' in nums, f"Container 2 missing in {nums}"

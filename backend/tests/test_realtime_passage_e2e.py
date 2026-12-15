import tempfile
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass
import numpy as np
import cv2
import pytest

from app.config.settings import Settings
from app.database.database import Database
from app.database.repositories.gate import GateRepository
from app.snapshots.evidence_manager import EvidenceFolderManager
from app.snapshots.snapshot_manager import SnapshotManager
from app.events.passage_session import PassageSessionManager, CapturedFrameCandidate
from app.ocr.validator import ContainerValidator
from app.domain import OCRRead


@dataclass
class DummyDetection:
    class_name: str
    bbox: tuple
    camera_id: str = ""
    frame_timestamp: datetime = None


def test_realtime_container_passage_with_all_cameras_and_evidence():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_path = tmp_path / "test_gate.db"
        snapshots_dir = tmp_path / "snapshots"
        evidence_dir = tmp_path / "evidence"
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        evidence_dir.mkdir(parents=True, exist_ok=True)

        settings = Settings(
            gate_clear_seconds=2.0,
            cross_camera_view_window_seconds=2.5,
            passage_target_frames_per_camera=4,
        )
        database = Database(f"sqlite+pysqlite:///{db_path}")
        database.initialize()
        from app.database.models import Camera
        with database.sessions.begin() as s:
            for c_id in ["gate-in-1", "gate-in-2", "gate-in-3"]:
                s.add(Camera(id=c_id, name=c_id, gate_id="lane-in", source_env="", enabled=True, configuration={}))
        repo = GateRepository(database)
        snap_mgr = SnapshotManager(snapshots_dir, evidence_root=evidence_dir)
        ev_mgr = EvidenceFolderManager(root=evidence_dir, legacy_root=snapshots_dir)

        mgr = PassageSessionManager(
            settings=settings,
            target_frames_per_camera=4,
            evidence_manager=ev_mgr,
        )

        now = datetime.now()
        gate_cams = ["gate-in-1", "gate-in-2", "gate-in-3"]

        # 1. Container arrives at Gate IN: start passage session
        session = mgr.get_or_create_session(
            gate_id="lane-in",
            direction="ENTRY",
            timestamp=now,
            gate_cameras=gate_cams,
            track_id=42,
        )
        assert session is not None
        event_id = session.event_id

        # 2. Camera 1 (Front/Top) captures frame with container
        frame1 = np.full((480, 640, 3), 120, dtype=np.uint8)
        cv2.putText(frame1, "FRONT TOP", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        det1 = DummyDetection(class_name="container", bbox=(10, 10, 600, 450), camera_id="gate-in-1", frame_timestamp=now)
        cand1 = CapturedFrameCandidate(
            camera_id="gate-in-1",
            image=frame1,
            timestamp=now,
            quality_score=15.0,
            detections=[det1],
            role="FRONT_TOP",
        )
        session.captured_frames.setdefault("gate-in-1", []).append(cand1)

        # 3. Camera 2 (Left side) captures frame + OCR read with valid BIC check digit
        frame2 = np.full((480, 640, 3), 140, dtype=np.uint8)
        cv2.putText(frame2, "SEKU6020862", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        det2 = DummyDetection(class_name="container", bbox=(20, 20, 620, 460), camera_id="gate-in-2", frame_timestamp=now + timedelta(seconds=0.5))
        ocr_val = ContainerValidator().validate(OCRRead("SEKU6020862 45G1", 0.96))
        cand2 = CapturedFrameCandidate(
            camera_id="gate-in-2",
            image=frame2,
            timestamp=now + timedelta(seconds=0.5),
            quality_score=20.0,
            detections=[det2],
            ocr_read=ocr_val,
            role="LEFT",
        )
        session.add_ocr_candidate(ocr_val)
        session.captured_frames.setdefault("gate-in-2", []).append(cand2)

        # 4. Camera 3 (Rear door) captures frame
        frame3 = np.full((480, 640, 3), 160, dtype=np.uint8)
        cv2.putText(frame3, "REAR DOOR", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        det3 = DummyDetection(class_name="container", bbox=(30, 30, 610, 440), camera_id="gate-in-3", frame_timestamp=now + timedelta(seconds=1.0))
        cand3 = CapturedFrameCandidate(
            camera_id="gate-in-3",
            image=frame3,
            timestamp=now + timedelta(seconds=1.0),
            quality_score=25.0,
            detections=[det3],
            role="REAR",
        )
        session.captured_frames.setdefault("gate-in-3", []).append(cand3)

        # Verify OCR consensus resolved
        assert session.confirmed_container_number == "SEKU6020862"
        assert session.confirmed_iso_code == "45G1"

        # 5. Check passage finalization after 2 seconds clearance
        advance_time = now + timedelta(seconds=3.1)
        session.last_seen = now + timedelta(seconds=1.0)
        assert session.is_ready_to_finalize(advance_time, gate_clear_seconds=2.0) is True

        try:
            # 6. Execute production finalization via GateRepository
            final_event_id = repo.finalize_passage_session(session, snapshots=snap_mgr)
            assert final_event_id == event_id

            # 7. Query repository to verify UI data delivery
            queried = repo.event(event_id)
            assert queried is not None
            assert queried["container_number"] == "SEKU6020862"
            assert queried.get("iso_code_1") == "45G1"
            assert queried["status"] == "CONFIRMED"
            assert len(queried["snapshots"]) == 3

            # Verify all snapshots exist on disk and are readable
            for snap in queried["snapshots"]:
                snap_path = snap_mgr.path(snap["image_path"])
                assert snap_path.is_file(), f"Snapshot file missing: {snap['image_path']}"
                assert snap_path.stat().st_size > 0
        finally:
            database.close()

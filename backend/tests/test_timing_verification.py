from datetime import datetime, timedelta
import pytest
from app.events.passage_session import ContainerPassageSession, PassageSessionManager
from app.config.settings import Settings


def test_2_second_gate_clear_timing():
    settings = Settings(gate_clear_seconds=2.0, cross_camera_view_window_seconds=2.5)
    now = datetime.now()

    session = ContainerPassageSession(
        session_id="test-session-timing",
        gate_id="lane-in",
        direction="ENTRY",
        cameras=["gate-in-1", "gate-in-2", "gate-in-3"],
        created_at=now - timedelta(seconds=10),
    )
    session.confirmed_container_number = "MSKU9876543"

    # Case 1: Only 1.0 second idle -> NOT ready
    session.last_seen = now - timedelta(seconds=1.0)
    assert session.is_ready_to_finalize(now, gate_clear_seconds=2.0) is False

    # Case 2: Only 1.9 seconds idle -> NOT ready
    session.last_seen = now - timedelta(seconds=1.9)
    assert session.is_ready_to_finalize(now, gate_clear_seconds=2.0) is False

    # Case 3: Exactly 2.1 seconds idle -> READY!
    session.last_seen = now - timedelta(seconds=2.1)
    assert session.is_ready_to_finalize(now, gate_clear_seconds=2.0) is True


def test_clear_since_2_second_timing():
    now = datetime.now()
    session = ContainerPassageSession(
        session_id="test-session-cleared",
        gate_id="lane-in",
        direction="ENTRY",
        cameras=["gate-in-1", "gate-in-2", "gate-in-3"],
        created_at=now - timedelta(seconds=10),
    )
    # Container left lane, clear_since set
    session.clear_since = now - timedelta(seconds=1.2)
    assert session.is_ready_to_finalize(now, gate_clear_seconds=2.0) is False

    session.clear_since = now - timedelta(seconds=2.1)
    assert session.is_ready_to_finalize(now, gate_clear_seconds=2.0) is True


def test_passage_session_manager_finalization():
    settings = Settings(gate_clear_seconds=2.0, cross_camera_view_window_seconds=2.5)
    mgr = PassageSessionManager(settings=settings)
    now = datetime.now()

    session = mgr.get_or_create_session(
        gate_id="lane-in",
        direction="ENTRY",
        timestamp=now - timedelta(seconds=10),
        gate_cameras=["gate-in-1", "gate-in-2", "gate-in-3"],
        track_id=101,
    )
    session.confirmed_container_number = "SEKU6020862"
    session.confirmed_confidence = 0.95

    # At 1.0 second idle: should not finalize
    session.last_seen = now - timedelta(seconds=1.0)
    ready = mgr.check_and_finalize(now, gate_clear_seconds=2.0)
    assert len(ready) == 0

    # At 2.1 seconds idle: finalized!
    session.last_seen = now - timedelta(seconds=2.1)
    ready = mgr.check_and_finalize(now, gate_clear_seconds=2.0)
    assert len(ready) == 1
    assert ready[0].confirmed_container_number == "SEKU6020862"

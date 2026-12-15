"""End-to-end verification tests for zero-missed-containers, accurate OCR,
strict ISO size-type codes, respective evidence proof, and single-event multi-camera consensus."""

import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from pydantic import SecretStr

from app.config.settings import CameraConfig
from app.domain import Detection, Observation, Validation
from app.events.cloud_dispatcher import CloudOutboxDispatcher
from app.events.passage_session import ContainerPassageSession
from app.ocr.consensus import CharacterConsensus
from app.ocr.validator import (
    KNOWN_BIC_PREFIXES,
    extract_iso_size_code,
    is_valid_iso_size_code,
)


@pytest.fixture(autouse=True)
def _register_test_cameras(repository):
    cams = [
        CameraConfig(id='gate-in-1', name='Gate In 1', gate_id='lane-in', source_env='C1', source_type='rtsp', role='FRONT_TOP', direction='ENTRY'),
        CameraConfig(id='gate-in-2', name='Gate In 2', gate_id='lane-in', source_env='C2', source_type='rtsp', role='LEFT', direction='ENTRY'),
        CameraConfig(id='gate-in-3', name='Gate In 3', gate_id='lane-in', source_env='C3', source_type='rtsp', role='REAR', direction='ENTRY'),
        CameraConfig(id='gate-out-1', name='Gate Out 1', gate_id='lane-out', source_env='C4', source_type='rtsp', role='FRONT_TOP', direction='EXIT'),
        CameraConfig(id='gate-out-2', name='Gate Out 2', gate_id='lane-out', source_env='C5', source_type='rtsp', role='LEFT', direction='EXIT'),
        CameraConfig(id='gate-out-3', name='Gate Out 3', gate_id='lane-out', source_env='C6', source_type='rtsp', role='REAR', direction='EXIT'),
    ]
    repository.sync_cameras(cams)


def _sharp_frame(label: str) -> np.ndarray:
    img = np.full((360, 480, 3), 120, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (440, 320), (240, 240, 240), 3)
    cv2.putText(img, label, (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return img


def test_iso_size_code_whitelist_and_normalization():
    # Bogus OCR noise from production DB must all be rejected
    for bogus in ('16G1', '35G4', '46G1', '15G1', 'L4BN', '10PJ', '42G8', '29U7', '22GB', '12G1'):
        assert not is_valid_iso_size_code(bogus), f'Expected {bogus} to be rejected'
        code, _ = extract_iso_size_code(bogus)
        assert code is None, f'Expected extract_iso_size_code({bogus}) -> None, got {code}'

    # Valid standard codes & common 4th-char OCR confusions must succeed
    assert extract_iso_size_code('45G1')[0] == '45G1'
    assert extract_iso_size_code('22G1')[0] == '22G1'
    assert extract_iso_size_code('45GI')[0] == '45G1'
    assert extract_iso_size_code('45GL')[0] == '45G1'
    assert extract_iso_size_code('45RI')[0] == '45R1'

    # Whole-code voting never synthesizes invalid hybrids
    reads = [
        Validation('16G1', '', 0.80, False, False, 'INVALID', size_type='16G1'),
        Validation('45G1', '', 0.92, False, False, 'INVALID', size_type='45G1'),
        Validation('45GI', '', 0.88, False, False, 'INVALID', size_type='45GI'),
    ]
    assert CharacterConsensus.vote_iso_size_code(reads) == '45G1'


def test_real_shipping_line_bic_prefixes_present():
    for prefix in ('FFAU', 'HLBU', 'UETU', 'TSSU', 'DPWU', 'TXGU', 'EGHU', 'CAJU', 'GAOU', 'ECMU', 'SEKU', 'LMCU'):
        assert prefix in KNOWN_BIC_PREFIXES, f'Missing real BIC prefix: {prefix}'


def test_three_cameras_disagree_produces_one_confirmed_event_with_all_proofs(repository, snapshots):
    """When gate-in-2 misreads HSCU1345625 (66%) while gate-in-1 & gate-in-3 read ECMU8202659 (97%/99%)
    on the same physical container, produce 1 CONFIRMED event (ECMU8202659) with all 3 camera snapshots."""
    t0 = datetime.now(timezone.utc)
    shared_event_id = 'evt-3cam-disagree-001'

    obs_side_misread = Observation(
        origin_key='dwell:gate-in-2:t1', gate_id='lane-in', track_id=1,
        detection=Detection('gate-in-2', t0, 'container', 0.90, (20, 20, 400, 300)),
        ocr=Validation('HSCU1345625', 'HSCU1345625', 0.66, True, True, 'VALID', size_type='45G1', camera_id='gate-in-2'),
        direction='ENTRY', image=_sharp_frame('side_cam'), started_at=t0, confirmed=True, event_id=shared_event_id,
    )
    ev1, created1 = repository.save_observation(obs_side_misread, snapshots, 35.0)
    assert created1 is True
    # Single 66% read must NOT prematurely confirm!
    assert repository.event(ev1)['status'] == 'NEEDS_REVIEW'
    assert repository.event(ev1)['lane_id'] == 'lane-in'

    obs_front = Observation(
        origin_key='dwell:gate-in-1:t2', gate_id='lane-in', track_id=2,
        detection=Detection('gate-in-1', t0 + timedelta(seconds=2), 'container', 0.95, (20, 20, 400, 300)),
        ocr=Validation('ECMU8202659', 'ECMU8202659', 0.97, True, True, 'VALID', size_type='45G1', camera_id='gate-in-1'),
        direction='ENTRY', image=_sharp_frame('front_cam'), started_at=t0, confirmed=True, event_id=shared_event_id,
    )
    ev2, _ = repository.save_observation(obs_front, snapshots, 35.0)
    assert ev2 == ev1

    obs_rear = Observation(
        origin_key='dwell:gate-in-3:t3', gate_id='lane-in', track_id=3,
        detection=Detection('gate-in-3', t0 + timedelta(seconds=4), 'container', 0.96, (20, 20, 400, 300)),
        ocr=Validation('ECMU8202659', 'ECMU8202659', 0.99, True, True, 'VALID', size_type='45G1', camera_id='gate-in-3'),
        direction='ENTRY', image=_sharp_frame('rear_cam'), started_at=t0, confirmed=True, event_id=shared_event_id,
    )
    ev3, _ = repository.save_observation(obs_rear, snapshots, 35.0)
    assert ev3 == ev1

    final_ev = repository.event(ev1)
    assert final_ev['status'] == 'CONFIRMED'
    assert final_ev['container_number'] == 'ECMU8202659'
    assert final_ev['iso_code_1'] == '45G1'
    cams = {s['camera_id'] for s in final_ev['snapshots']}
    assert cams == {'gate-in-1', 'gate-in-2', 'gate-in-3'}


def test_same_owner_prefix_misread_within_5s_merges_into_one_event(repository, snapshots):
    """MRSU7881507 (93%) followed 2s later by same-prefix misread MRSU6872882 (81%) merges into 1 event."""
    t0 = datetime.now(timezone.utc)
    obs_true = Observation(
        origin_key='dwell:gate-out-1:t1', gate_id='lane-out', track_id=1,
        detection=Detection('gate-out-1', t0, 'container', 0.95, (20, 20, 400, 300)),
        ocr=Validation('MRSU7881507', 'MRSU7881507', 0.93, True, True, 'VALID', size_type='45G1', camera_id='gate-out-1'),
        direction='EXIT', image=_sharp_frame('mrsu_true'), started_at=t0, confirmed=True,
    )
    ev1, _ = repository.save_observation(obs_true, snapshots, 35.0)

    obs_misread = Observation(
        origin_key='dwell:gate-out-3:t2', gate_id='lane-out', track_id=2,
        detection=Detection('gate-out-3', t0 + timedelta(seconds=2), 'container', 0.90, (20, 20, 400, 300)),
        ocr=Validation('MRSU6872882', 'MRSU6872882', 0.81, True, True, 'VALID', size_type='16G1', camera_id='gate-out-3'),
        direction='EXIT', image=_sharp_frame('mrsu_misread'), started_at=t0 + timedelta(seconds=2), confirmed=True,
    )
    ev2, _ = repository.save_observation(obs_misread, snapshots, 35.0)
    assert ev2 == ev1
    ev = repository.event(ev1)
    assert ev['container_number'] == 'MRSU7881507'
    assert ev['iso_code_1'] == '45G1'  # Bogus 16G1 rejected!


def test_twin_20ft_same_owner_code_creates_two_separate_events(repository, snapshots):
    """Two 20ft containers with the SAME owner prefix (MSCU) on a twin trailer must create 2 separate events."""
    from app.ocr.validator import check_digit
    c1 = f'MSCU111111{check_digit("MSCU111111")}'
    c2 = f'MSCU222222{check_digit("MSCU222222")}'
    t0 = datetime.now(timezone.utc)
    obs1 = Observation(
        origin_key='dwell:gate-in-1:t1', gate_id='lane-in', track_id=1,
        detection=Detection('gate-in-1', t0, 'container', 0.96, (20, 20, 400, 300)),
        ocr=Validation(c1, c1, 0.95, True, True, 'VALID', size_type='22G1', camera_id='gate-in-1'),
        direction='ENTRY', image=_sharp_frame('twin_1'), started_at=t0, confirmed=True,
    )
    ev1, _ = repository.save_observation(obs1, snapshots, 35.0)

    obs2 = Observation(
        origin_key='dwell:gate-in-1:t2', gate_id='lane-in', track_id=2,
        detection=Detection('gate-in-1', t0 + timedelta(seconds=3), 'container', 0.96, (20, 20, 400, 300)),
        ocr=Validation(c2, c2, 0.96, True, True, 'VALID', size_type='22G1', camera_id='gate-in-1'),
        direction='ENTRY', image=_sharp_frame('twin_2'), started_at=t0 + timedelta(seconds=3), confirmed=True,
    )
    ev2, _ = repository.save_observation(obs2, snapshots, 35.0)

    assert ev2 != ev1
    assert repository.event(ev1)['container_number'] == c1
    assert repository.event(ev2)['container_number'] == c2


def test_cloud_dispatcher_never_overwrites_or_drops_second_truck(settings, repository, snapshots):
    """Truck 1 (GAOU6280614) followed 60s later by Truck 2 (FANU3561552) must BOTH be POSTed
    without overwriting Truck 1's container number or dropping Truck 2 as DUPLICATE."""
    t0 = datetime.now(timezone.utc)
    obs1 = Observation(
        origin_key='dwell:gate-in-1:t1', gate_id='lane-in', track_id=1,
        detection=Detection('gate-in-1', t0, 'container', 0.95, (20, 20, 400, 300)),
        ocr=Validation('GAOU6280614', 'GAOU6280614', 0.89, True, True, 'VALID', size_type='45G1', camera_id='gate-in-1'),
        direction='ENTRY', image=_sharp_frame('truck_1'), started_at=t0, confirmed=True,
    )
    ev1, _ = repository.save_observation(obs1, snapshots, 35.0)

    obs2 = Observation(
        origin_key='dwell:gate-in-1:t2', gate_id='lane-in', track_id=2,
        detection=Detection('gate-in-1', t0 + timedelta(seconds=60), 'container', 0.95, (20, 20, 400, 300)),
        ocr=Validation('FANU3561552', 'FANU3561552', 0.91, True, True, 'VALID', size_type='45G1', camera_id='gate-in-1'),
        direction='ENTRY', image=_sharp_frame('truck_2'), started_at=t0 + timedelta(seconds=60), confirmed=True,
    )
    ev2, _ = repository.save_observation(obs2, snapshots, 35.0)
    assert ev1 != ev2

    cfg = settings.model_copy(update={
        'prosper_enabled': True,
        'prosper_api_base_url': 'http://syapi.test.prosper.com',
        'prosper_site_id': 'site-1',
        'prosper_bearer_token': SecretStr('tok'),
    })
    dispatcher = CloudOutboxDispatcher(cfg, repository=repository, snapshots=snapshots)
    posted = []

    def fake_post(payload):
        posted.append(payload['Containers'][0]['ContainerNumber'])
        return {'eventId': f'cloud-{len(posted)}', 'visitDatabaseId': f'vdb-{len(posted)}'}

    with patch.object(dispatcher.session, 'post_gate_event', side_effect=fake_post), \
         patch.object(dispatcher.session, 'put_gate_event_images', return_value=True):
        dispatcher.start()
        dispatcher.enqueue(obs1, ev1, stage='POST', force=True)
        for _ in range(60):
            if len(posted) >= 1 and 'lane-in' in dispatcher._dispatched_lane_passages:
                break
            time.sleep(0.05)
        # Simulate 60s elapsed on the lane before Truck 2 dispatches
        dispatcher._dispatched_lane_passages['lane-in']['dispatched_at'] -= 60.0
        dispatcher.enqueue(obs2, ev2, stage='POST', force=True)
        for _ in range(40):
            if len(posted) >= 2:
                break
            time.sleep(0.05)
        dispatcher.stop()

    assert posted == ['GAOU6280614', 'FANU3561552']
    assert repository.event(ev1)['container_number'] == 'GAOU6280614'
    assert repository.event(ev2)['container_number'] == 'FANU3561552'


def test_leading_empty_ghost_absorbed_preserving_snapshot(repository, snapshots):
    """A leading NEEDS_REVIEW (None) ghost frame 5s before a confirmed container is absorbed
    and its snapshot is preserved onto the confirmed event."""
    t0 = datetime.now(timezone.utc)
    # 1. Leading ghost (container detected, no OCR yet)
    ghost_obs = Observation(
        origin_key='dwell:gate-out-1:ghost', gate_id='lane-out', track_id=10,
        detection=Detection('gate-out-1', t0, 'container', 0.85, (20, 20, 400, 300)),
        ocr=Validation('', '', 0.0, False, False, 'EMPTY', camera_id='gate-out-1'),
        direction='EXIT', image=_sharp_frame('ghost_cam1'), started_at=t0, confirmed=False,
    )
    ghost_id, _ = repository.save_observation(ghost_obs, snapshots, 35.0)
    assert repository.event(ghost_id)['status'] == 'NEEDS_REVIEW'

    # 2. Confirmed passage 5s later on the same gate
    session = ContainerPassageSession('sess-real', 'lane-out', 'EXIT', ['gate-out-3'], t0 + timedelta(seconds=5))
    session.add_frame('gate-out-3', _sharp_frame('real_cam3'), t0 + timedelta(seconds=5),
                      [Detection('gate-out-3', t0 + timedelta(seconds=5), 'container', 0.95, (20, 20, 400, 300))])
    session.add_ocr_candidate(Validation('MSKU1234565', 'MSKU1234565', 0.96, True, True, 'VALID', size_type='45G1', camera_id='gate-out-3'))
    real_id = repository.finalize_passage_session(session, snapshots)

    # Either upgraded in-place (1 event total) or ghost marked DUPLICATE and snapshots merged into real_id
    assert real_id == ghost_id or repository.event(ghost_id)['status'] == 'DUPLICATE'
    real_ev = repository.event(real_id)
    assert real_ev['status'] == 'CONFIRMED'
    assert real_ev['container_number'] == 'MSKU1234565'
    # Both the ghost's gate-out-1 snapshot AND gate-out-3 snapshot are preserved on the real event!
    cams = {s['camera_id'] for s in real_ev['snapshots']}
    assert 'gate-out-1' in cams and 'gate-out-3' in cams


def test_osd_timestamp_never_stitched_into_fake_container_number():
    """Exact production bug from 352605ea: '03-12-202614:30:53\\nWHSU G57278\\n...962 HIGH'
    must NOT stitch date digits 03-12 into fake container number WHSU0312962."""
    from app.domain import OCRRead
    from app.ocr.validator import ContainerValidator, resolve_split_door_digits

    raw = '03-12-202614:30:53\nWHSU G57278\nM5G1\nSTION MG.W THSKU552\n962 HIGH IARE NE SS5558\nCUCAP 29U5\n269 CIU4'
    assert resolve_split_door_digits(raw) != 'WHSU0312962'
    val = ContainerValidator().validate(OCRRead(raw_text=raw, confidence=0.718))
    assert val.normalized_text != 'WHSU0312962'

    # Exact production bug from 8ffb7678: date '03-12-202617:0137' + MAX GROSS weight '32500'
    # must NOT be stitched with 'UETU' into fake container number 'UETU0332500'.
    raw_8ffb = (
        '03-12-202617:0137\n'
        'UES29 UETU 7U6948 45G12\n'
        'het2t038L657Limit6\n'
        'MMX GRU55 32500 M.650 M62\n'
        'MLU FG942 22 TM96 3700 B160 MC'
    )
    assert resolve_split_door_digits(raw_8ffb) != 'UETU0332500'
    val2 = ContainerValidator().validate(OCRRead(raw_text=raw_8ffb, confidence=0.701))
    assert val2.normalized_text != 'UETU0332500'


def test_passage_first_lock_keeps_three_different_camera_reads_in_one_event(repository, snapshots):
    """Passage-First Lock: even if camera 1 reads an 81% misread (WHSU0312962),
    camera 2 reads 88% (WHSU6572782), and camera 3 reads 92% (WHSU6572782) inside the
    same active passage, ONLY 1 GateEvent is created and WHSU6572782 wins."""
    t0 = datetime.now(timezone.utc)
    sess_event_id = 'evt-passage-lock-whsu'

    # Frame 1: 81% noisy read (< 0.85 -> stays NEEDS_REVIEW until corroborated)
    obs1 = Observation(
        origin_key='dwell:gate-out-1:TRACK_X:t1', gate_id='lane-out', track_id=1,
        detection=Detection('gate-out-1', t0, 'container', 0.92, (20, 20, 400, 300)),
        ocr=Validation('WHSU0312962', 'WHSU0312962', 0.81, True, True, 'VALID', size_type='45G1', camera_id='gate-out-1'),
        direction='EXIT', image=_sharp_frame('p_cam1'), started_at=t0, confirmed=True, event_id=sess_event_id,
    )
    ev1, created1 = repository.save_observation(obs1, snapshots, 35.0)
    assert created1 is True
    assert ev1 == sess_event_id
    assert repository.event(ev1)['status'] == 'NEEDS_REVIEW'

    # Frame 2 (camera 2): true container WHSU6572782 @ 88%
    obs2 = Observation(
        origin_key='dwell:gate-out-2:TRACK_X:t2', gate_id='lane-out', track_id=2,
        detection=Detection('gate-out-2', t0 + timedelta(seconds=1), 'container', 0.95, (20, 20, 400, 300)),
        ocr=Validation('WHSU6572782', 'WHSU6572782', 0.88, True, True, 'VALID', size_type='45G1', camera_id='gate-out-2'),
        direction='EXIT', image=_sharp_frame('p_cam2'), started_at=t0, confirmed=True, event_id=sess_event_id,
    )
    ev2, _ = repository.save_observation(obs2, snapshots, 35.0)
    assert ev2 == sess_event_id

    # Frame 3 (camera 3): true container WHSU6572782 @ 94%
    obs3 = Observation(
        origin_key='dwell:gate-out-3:TRACK_X:t3', gate_id='lane-out', track_id=3,
        detection=Detection('gate-out-3', t0 + timedelta(seconds=2), 'container', 0.96, (20, 20, 400, 300)),
        ocr=Validation('WHSU6572782', 'WHSU6572782', 0.94, True, True, 'VALID', size_type='45G1', camera_id='gate-out-3'),
        direction='EXIT', image=_sharp_frame('p_cam3'), started_at=t0, confirmed=True, event_id=sess_event_id,
    )
    ev3, _ = repository.save_observation(obs3, snapshots, 35.0)
    assert ev3 == sess_event_id

    ev = repository.event(sess_event_id)
    assert ev['status'] == 'CONFIRMED'
    assert ev['container_number'] == 'WHSU6572782'
    assert {s['camera_id'] for s in ev['snapshots']} == {'gate-out-1', 'gate-out-2', 'gate-out-3'}


def test_fast_moving_container_single_sharp_frame_confirmed_and_blurry_saved(repository, snapshots):
    """Fast-moving container:
    1) Single sharp frame (>=82%) confirms cleanly at session close with its snapshot.
    2) Heavily motion-blurred fast container with 0 OCR reads is STILL saved as NEEDS_REVIEW (never skipped)."""
    t0 = datetime.now(timezone.utc)

    # Case 1: Fast container — only 1 sharp frame captured on gate-in-1
    sess_fast = ContainerPassageSession('sess-fast-1', 'lane-in', 'ENTRY', ['gate-in-1'], t0)
    sess_fast.add_frame('gate-in-1', _sharp_frame('fast_msku'), t0,
                        [Detection('gate-in-1', t0, 'container', 0.90, (40, 40, 420, 310))])
    sess_fast.add_ocr_candidate(Validation('MSKU1234565', 'MSKU1234565', 0.88, True, True, 'VALID', size_type='45G1', camera_id='gate-in-1'))
    ev_fast_id = repository.finalize_passage_session(sess_fast, snapshots)
    ev_fast = repository.event(ev_fast_id)
    assert ev_fast['status'] == 'CONFIRMED'
    assert ev_fast['container_number'] == 'MSKU1234565'
    assert len(ev_fast['snapshots']) >= 1

    # Case 2: Fast blurry container — 0 OCR reads, container detected -> MUST still be saved as NEEDS_REVIEW
    t1 = t0 + timedelta(seconds=30)
    sess_blur = ContainerPassageSession('sess-fast-blur', 'lane-in', 'ENTRY', ['gate-in-1'], t1)
    sess_blur.add_frame('gate-in-1', _sharp_frame('fast_blur'), t1,
                        [Detection('gate-in-1', t1, 'container', 0.85, (40, 40, 420, 310))])
    ev_blur_id = repository.finalize_passage_session(sess_blur, snapshots)
    ev_blur = repository.event(ev_blur_id)
    assert ev_blur is not None
    assert ev_blur['status'] == 'NEEDS_REVIEW'
    assert len(ev_blur['snapshots']) >= 1


def test_five_minute_same_container_window(settings, repository, snapshots):
    """Same container within 5 min (300s) merges into 1 event; after 5 min (> 300s) creates a new event."""
    assert settings.same_container_event_window_seconds == 300.0
    repository.same_container_event_window_seconds = 300.0
    t0 = datetime.now(timezone.utc)

    # 1. Initial passage at t0
    s1 = ContainerPassageSession('s-5m-1', 'lane-in', 'ENTRY', ['gate-in-1'], t0)
    s1.add_frame('gate-in-1', _sharp_frame('5m_1'), t0, [Detection('gate-in-1', t0, 'container', 0.95, (40, 40, 420, 310))])
    s1.add_ocr_candidate(Validation('MSKU1234565', 'MSKU1234565', 0.95, True, True, 'VALID', size_type='45G1', camera_id='gate-in-1'))
    id1 = repository.finalize_passage_session(s1, snapshots)

    # 2. Same container 3 minutes later (180s <= 300s) -> must merge into id1
    t1 = t0 + timedelta(seconds=180)
    s2 = ContainerPassageSession('s-5m-2', 'lane-in', 'ENTRY', ['gate-in-1'], t1)
    s2.add_frame('gate-in-1', _sharp_frame('5m_2'), t1, [Detection('gate-in-1', t1, 'container', 0.95, (40, 40, 420, 310))])
    s2.add_ocr_candidate(Validation('MSKU1234565', 'MSKU1234565', 0.95, True, True, 'VALID', size_type='45G1', camera_id='gate-in-1'))
    id2 = repository.finalize_passage_session(s2, snapshots)
    assert id2 == id1

    # 3. Same container 6 minutes later (360s > 300s) -> must create a new event
    t2 = t0 + timedelta(seconds=360)
    s3 = ContainerPassageSession('s-5m-3', 'lane-in', 'ENTRY', ['gate-in-1'], t2)
    s3.add_frame('gate-in-1', _sharp_frame('5m_3'), t2, [Detection('gate-in-1', t2, 'container', 0.95, (40, 40, 420, 310))])
    s3.add_ocr_candidate(Validation('MSKU1234565', 'MSKU1234565', 0.95, True, True, 'VALID', size_type='45G1', camera_id='gate-in-1'))
    id3 = repository.finalize_passage_session(s3, snapshots)
    assert id3 != id1





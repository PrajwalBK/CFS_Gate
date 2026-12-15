"""
Tests for Prosper Smart Yard Cloud Outbox Dispatcher
"""

import time
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from pydantic import SecretStr

from app.domain import Detection, Observation, Validation, utcnow
from app.events.cloud_dispatcher import CloudOutboxDispatcher, ProsperSession


@pytest.fixture
def mock_settings(settings):
    cfg = settings.model_copy(update={
        'prosper_enabled': True,
        'prosper_api_base_url': 'http://syapi.test.prosper.com',
        'prosper_site_id': 'site-uuid-1234',
        'prosper_bearer_token': SecretStr('test-bearer-token'),
        'prosper_site_code': 'SITE1',
        'prosper_email': 'test@prosper.com',
        'prosper_password': SecretStr('secret123'),
        'prosper_max_retries': 2,
        'prosper_queue_size': 10,
    })
    return cfg


def test_prosper_session_bearer_headers(mock_settings):
    session = ProsperSession(mock_settings)
    headers = session.get_auth_headers()
    assert headers.get('Authorization') == 'Bearer test-bearer-token'


def test_prosper_session_api_key_headers(mock_settings):
    cfg = mock_settings.model_copy(update={
        'prosper_bearer_token': None,
        'prosper_api_key': SecretStr('my-api-key-999'),
    })
    session = ProsperSession(cfg)
    headers = session.get_auth_headers()
    assert headers.get('x-api-key') == 'my-api-key-999'


def test_prosper_session_auto_login(mock_settings):
    cfg = mock_settings.model_copy(update={
        'prosper_bearer_token': None,
        'prosper_api_key': None,
    })
    session = ProsperSession(cfg)

    with patch.object(session.session, 'post') as mock_post:
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {'token': 'auto-login-jwt-token', 'expiresIn': 3600}

        headers = session.get_auth_headers()
        assert headers.get('Authorization') == 'Bearer auto-login-jwt-token'
        assert mock_post.called
        assert '/api/auth/login' in mock_post.call_args[0][0]


def test_prosper_session_upload_image(mock_settings):
    session = ProsperSession(mock_settings)
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)

    with patch.object(session.session, 'post') as mock_post:
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {'url': 'https://s3.prosper.com/trailers/abc.jpg'}

        url = session.upload_image(dummy_img)
        assert url == 'https://s3.prosper.com/trailers/abc.jpg'
        assert mock_post.called
        assert '/api/sites/site-uuid-1234/images/trailers' in mock_post.call_args[0][0]


def test_prosper_session_post_gate_event(mock_settings):
    session = ProsperSession(mock_settings)
    payload = {
        'id': 'event-1',
        'gateId': 'gate-lane-1',
        'timestamp': '2026-09-09T12:00:00.000Z',
        'containerNumber': 'MSKU1234565',
        'eventType': 'ENTRY',
        'deviceId': 'device-uuid-1',
        'confidence': 0.95,
        'imageUrl': 'https://s3.prosper.com/trailers/abc.jpg',
    }

    with patch.object(session.session, 'post') as mock_post:
        mock_post.return_value.status_code = 200
        mock_post.return_value.content = b'{"visitDatabaseId": "abc-123", "eventId": "evt-456"}'
        mock_post.return_value.json.return_value = {'visitDatabaseId': 'abc-123', 'eventId': 'evt-456'}
        ok = session.post_gate_event(payload)
        # post_gate_event now returns the response dict on success (for visitDatabaseId extraction)
        assert isinstance(ok, dict) or ok is True
        assert '/api/sites/site-uuid-1234/gate-events' in mock_post.call_args[0][0]


def test_prosper_session_skips_when_no_auth(mock_settings):
    """Ensure post_gate_event does not send unauthenticated requests that trigger 401."""
    cfg = mock_settings.model_copy(update={'prosper_bearer_token': None, 'prosper_api_key': None})
    session = ProsperSession(cfg)
    # Simulate auto-login failing (no token)
    with patch.object(session, 'get_auth_headers', return_value={'X-Site-Id': 'site-1'}):
        with patch.object(session.session, 'post') as mock_post:
            ok = session.post_gate_event({'id': 'ev-1', 'Containers': []})
            assert ok == 'OFFLINE'
            assert not mock_post.called


def test_prosper_session_invalidates_token_on_401(mock_settings):
    """Ensure cached token is invalidated when cloud returns 401."""
    session = ProsperSession(mock_settings)
    session._token = 'cached-token'
    session._token_expires_at = time.time() + 3600

    with patch.object(session.session, 'post') as mock_post:
        mock_post.return_value.status_code = 401
        mock_post.return_value.text = 'Unauthorized'
        ok = session.post_gate_event({'id': 'ev-1', 'Containers': []})
        assert ok == 'OFFLINE'
        assert session._token is None
        assert session._token_expires_at == 0.0


def test_prosper_session_buffers_on_503_service_unavailable(mock_settings):
    """Ensure 503 service unavailable returns OFFLINE to buffer locally."""
    session = ProsperSession(mock_settings)
    with patch.object(session.session, 'post') as mock_post:
        mock_post.return_value.status_code = 503
        mock_post.return_value.text = 'The service is unavailable.'
        ok = session.post_gate_event({'id': 'ev-1', 'Containers': []})
        assert ok == 'OFFLINE'


def test_cloud_dispatcher_disabled_does_nothing(settings):
    cfg = settings.model_copy(update={'prosper_enabled': False})
    dispatcher = CloudOutboxDispatcher(cfg)
    dispatcher.start()
    assert dispatcher._worker_thread is None

    # Enqueue should safely no-op
    dummy_obs = MagicMock(confirmed=True)
    dispatcher.enqueue(dummy_obs, 'event-1')
    assert dispatcher.queue.empty()
    dispatcher.stop()


def test_cloud_dispatcher_enqueue_and_sync(mock_settings):
    metrics = MagicMock()
    dispatcher = CloudOutboxDispatcher(mock_settings, metrics=metrics)

    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
    det = Detection(
        camera_id='gate-1',
        frame_timestamp=utcnow(),
        class_name='container',
        confidence=0.95,
        bbox=(10.0, 10.0, 50.0, 50.0),
    )
    val = Validation(raw_text='MSKU 123456-5', normalized_text='MSKU1234565',
                     confidence=0.95, valid_format=True, valid_check_digit=True,
                     validation_status='VALID')
    obs = Observation('origin-1', 'gate-lane-1', 1, det, val, 'ENTRY', dummy_img, utcnow(), confirmed=True)

    with patch.object(dispatcher.session, 'upload_image', return_value='https://img.test/1.jpg') as mock_up, \
         patch.object(dispatcher.session, 'post_gate_event', return_value={'visitDatabaseId': 'vdb-1', 'eventId': 'eid-1'}) as mock_post:

        dispatcher.start()
        dispatcher.enqueue(obs, 'evt-uuid-123')

        # Wait briefly for background worker
        for _ in range(20):
            if dispatcher.queue.empty() and mock_post.called:
                break
            time.sleep(0.05)

        dispatcher.stop()

        assert mock_post.called
        call_payload = mock_post.call_args[0][0]
        assert call_payload['id'] == 'evt-uuid-123'
        assert call_payload['containerNumber'] == 'MSKU1234565'
        assert call_payload['EventType'] in ('GATE_IN', 'GATE_OUT')
        assert metrics.increment.called


def test_syapi_gate_event_schema(mock_settings):
    dispatcher = CloudOutboxDispatcher(mock_settings)
    dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
    det = Detection(
        camera_id='CAM-01',
        frame_timestamp=utcnow(),
        class_name='container',
        confidence=0.96,
        bbox=(5.0, 5.0, 25.0, 25.0),
    )
    val = Validation(raw_text='MSCU 111111 3', normalized_text='MSCU1111113',
                     confidence=0.96, valid_format=True, valid_check_digit=True,
                     validation_status='VALID', size_type='22G1')
    obs = Observation('origin-syapi', 'LANE-1', 10, det, val, 'ENTRY', dummy_img, utcnow(), confirmed=True)

    with patch.object(dispatcher.session, 'post_gate_event', return_value=True) as mock_post:
        dispatcher.start()
        dispatcher.enqueue(obs, 'event-uuid-888')

        for _ in range(20):
            if dispatcher.queue.empty() and mock_post.called:
                break
            time.sleep(0.05)

        dispatcher.stop()

        assert mock_post.called
        payload = mock_post.call_args[0][0]
        assert 'VisitId' in payload
        assert payload['EventType'] == 'GATE_IN'
        assert payload['DeviceId'] == 'EDGE-GATE-01'
        assert payload['Truck'] == {'TruckNumber': 'NA'}
        assert payload['Driver'] is None
        assert len(payload['Containers']) == 1
        container = payload['Containers'][0]
        assert container['ContainerNumber'] == 'MSCU1111113'
        assert container['ContainerNumberConfidence'] == 0.96
        assert container['Size'] == '20'
        assert container['Position'] == 'SINGLE'
        assert len(container['Images']) >= 1
        assert container['Images'][0]['CameraId'] == 'CAM-01'
        assert container['Images'][0]['Image'].startswith('data:image/jpeg;base64,')


def test_each_camera_sends_one_image_without_duplicate_views(mock_settings, tmp_path):
    import cv2
    from pathlib import Path

    # Create dummy sharp images
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    event_folder = snap_dir / "evt-123"
    event_folder.mkdir()

    img = np.ones((300, 400, 3), dtype=np.uint8) * 128
    # Add high contrast edges for high Laplacian quality
    img[50:250, 50:350] = 255
    cv2.putText(img, "TEST CONTAINER", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    _, buf = cv2.imencode('.jpg', img)

    p1 = event_folder / "gate-in-1.jpg"
    p1.write_bytes(buf.tobytes())
    p2a = event_folder / "gate-in-2-a.jpg"
    p2a.write_bytes(buf.tobytes())
    p2b = event_folder / "gate-in-2-b.jpg"
    p2b.write_bytes(buf.tobytes())
    p3 = event_folder / "gate-in-3.jpg"
    p3.write_bytes(buf.tobytes())

    mock_snaps = MagicMock()
    mock_snaps.path.side_effect = lambda rel: snap_dir / rel
    mock_snaps.compute_quality.return_value = 150.0

    mock_repo = MagicMock()
    mock_repo.event.return_value = {
        'id': 'evt-123',
        'status': 'CONFIRMED',
        'container_number': 'BSIU3391518',
        'container_number_2': None,
        'is_twin': 0,
        'iso_code_1': '22G1',
        'primary_snapshot_id': 'snap-2a',
        'cloud_synced': 0,
        'snapshots': [
            {'id': 'snap-1', 'camera_id': 'gate-in-1', 'image_path': 'evt-123/gate-in-1.jpg', 'timestamp': '2026-09-30T10:00:00Z'},
            {'id': 'snap-2a', 'camera_id': 'gate-in-2', 'image_path': 'evt-123/gate-in-2-a.jpg', 'timestamp': '2026-09-30T10:00:01Z'},
            {'id': 'snap-2b', 'camera_id': 'gate-in-2', 'image_path': 'evt-123/gate-in-2-b.jpg', 'timestamp': '2026-09-30T10:00:02Z'},
            {'id': 'snap-3', 'camera_id': 'gate-in-3', 'image_path': 'evt-123/gate-in-3.jpg', 'timestamp': '2026-09-30T10:00:03Z'},
        ]
    }
    import hashlib
    for snapshot in mock_repo.event.return_value['snapshots']:
        snapshot['provenance'] = {'image_sha256': hashlib.sha256(buf.tobytes()).hexdigest()}
    selected = [s for s in mock_repo.event.return_value['snapshots'] if s['id'] != 'snap-2b']
    mock_snaps.build_evidence_manifest.return_value = {'captures': selected,
        'primary_snapshot_id': 'snap-2a', 'rear_snapshot_id': 'snap-3'}
    mock_repo.canonical_event_id.return_value = 'evt-123'

    dispatcher = CloudOutboxDispatcher(mock_settings, repository=mock_repo, snapshots=mock_snaps)

    with patch.object(dispatcher.session, 'post_gate_event', return_value=True) as mock_post:
        dispatcher.start()
        dispatcher.enqueue(None, 'evt-123')

        for _ in range(20):
            if dispatcher.queue.empty() and mock_post.called:
                break
            time.sleep(0.05)

        dispatcher.stop()

        assert mock_post.called
        payload = mock_post.call_args[0][0]
        assert len(payload['Containers']) == 1
        container = payload['Containers'][0]
        assert container['ContainerNumber'] == 'BSIU3391518'
        assert container['Position'] == 'SINGLE'

        # Exactly 3 images: one from each camera, no duplicate gate-in-2 views
        camera_ids = [img['CameraId'] for img in container['Images']]
        assert camera_ids == ['gate-in-1', 'gate-in-2', 'gate-in-3']
        assert [img['ImageType'] for img in container['Images']] == ['FRONT', 'LEFT', 'REAR']

def test_missing_cameras_never_replicated_with_duplicate_photos(mock_settings, tmp_path):
    """
    Verify that when only 1 camera (e.g. side camera) has captured a container frame,
    the dispatcher NEVER duplicates or replicates that image into missing camera slots.
    """
    import cv2
    from datetime import datetime, timezone
    mock_snaps = MagicMock()
    mock_repo = MagicMock()
    mock_repo.canonical_event_id.return_value = 'evt-max-pct'
    mock_repo.event.return_value = {
        'id': 'evt-single-cam',
        'status': 'CONFIRMED',
        'container_number': 'MSCU1234567',
        'primary_snapshot_id': 'snap-side',
        'snapshots': [
            {'id': 'snap-side', 'camera_id': 'gate-out-2', 'image_path': 'evt/gate-out-2.jpg', 'timestamp': '2026-11-04T10:00:00Z'}
        ]
    }
    mock_snaps.path.return_value = tmp_path / "nonexistent.jpg"
    
    dispatcher = CloudOutboxDispatcher(mock_settings, repository=mock_repo, snapshots=mock_snaps)
    dummy_obs = MagicMock()
    dummy_obs.detection.camera_id = 'gate-out-2'
    dummy_obs.detection.frame_timestamp = datetime.now(timezone.utc)
    dummy_obs.ocr.normalized_text = 'MSCU1234567'
    dummy_obs.ocr.confidence = 0.98
    dummy_obs.gate_id = 'lane-out'
    dummy_obs.direction = 'EXIT'
    
    # 1 authentic frame from gate-out-2
    img = np.ones((240, 320, 3), dtype=np.uint8) * 100
    _, buf = cv2.imencode('.jpg', img)
    dummy_obs.image = buf.tobytes()

    c1_images, expected_cams, captured_cams = dispatcher._build_multi_camera_images(
        mock_repo.event.return_value, dummy_obs, allow_single_fallback=True
    )
    
    # Verify ONLY gate-out-2 is present and NO duplicate frames were created for missing cameras
    cam_ids = [item['CameraId'] for item in c1_images]
    assert cam_ids == ['gate-out-2']
    assert len(c1_images) == 1
    # Verify image types contain no duplicates
    assert len(set(cam_ids)) == len(cam_ids)


def test_post_gate_event_selects_maximum_percentage_and_consensus_accuracy(mock_settings, tmp_path):
    import cv2, numpy as np
    from unittest.mock import MagicMock, patch
    from datetime import datetime, timezone
    from app.events.cloud_dispatcher import CloudOutboxDispatcher

    mock_snaps = MagicMock()
    mock_repo = MagicMock()
    mock_repo.canonical_event_id.return_value = 'evt-max-pct'
    
    # Event has multiple OCR reads: early 0.82, peak sweet-spot 0.99, trailing 0.94
    mock_repo.event.return_value = {
        'id': 'evt-max-pct',
        'status': 'CONFIRMED',
        'container_number': 'CSQU3054383',
        'primary_snapshot_id': 'snap-1',
        'snapshots': [
            {'id': 'snap-1', 'camera_id': 'gate-in-1', 'image_path': 'evt/gate-in-1.jpg', 'timestamp': '2026-11-04T10:00:00Z'}
        ],
        'ocr_results': [
            {'normalized_text': 'CSQU3054383', 'confidence': 0.82, 'valid_check_digit': True},
            {'normalized_text': 'CSQU3054383', 'confidence': 0.99, 'valid_check_digit': True},
            {'normalized_text': 'CSQU3054383', 'confidence': 0.94, 'valid_check_digit': True},
        ]
    }
    img_file = tmp_path / 'snap.jpg'
    img = np.full((240, 320, 3), 150, dtype=np.uint8)
    cv2.imwrite(str(img_file), img)
    mock_snaps.path.return_value = img_file

    dispatcher = CloudOutboxDispatcher(mock_settings, repository=mock_repo, snapshots=mock_snaps)
    
    # Early observation passed into enqueue has only 0.82 confidence
    early_obs = MagicMock()
    early_obs.detection.camera_id = 'gate-in-1'
    early_obs.detection.frame_timestamp = datetime.now(timezone.utc)
    early_obs.ocr.normalized_text = 'CSQU3054383'
    early_obs.ocr.confidence = 0.82
    early_obs.gate_id = 'lane-in'
    early_obs.direction = 'ENTRY'
    early_obs.image = img

    with patch.object(dispatcher.session, 'post_gate_event', return_value=True) as mock_post:
        dispatcher.start()
        dispatcher.enqueue(early_obs, 'evt-max-pct', force=True)

        for _ in range(30):
            if mock_post.called:
                break
            time.sleep(0.05)

        dispatcher.stop()

        assert mock_post.called
        payload = mock_post.call_args[0][0]
        container = payload['Containers'][0]
        assert container['ContainerNumber'] == 'CSQU3054383'
        # Must select the MAXIMUM percentage (0.99 / 99%) across all reads rather than the early 0.82!
        assert container['ContainerNumberConfidence'] == 0.99


def test_post_gate_event_blocked_when_zero_evidence_images(mock_settings):
    """
    Ensure that in POST API, at least minimum 1 evidence proof image is required.
    If 0 evidence proof images are available, data must NOT be sent to the POST API.
    """
    mock_snaps = MagicMock()
    mock_repo = MagicMock()
    mock_repo.canonical_event_id.return_value = 'evt-no-images'
    mock_repo.event.return_value = {
        'id': 'evt-no-images',
        'status': 'CONFIRMED',
        'container_number': 'MSKU1234565',
        'snapshots': [],
        'ocr_results': [{'normalized_text': 'MSKU1234565', 'confidence': 0.95, 'valid_check_digit': True}]
    }

    dispatcher = CloudOutboxDispatcher(mock_settings, repository=mock_repo, snapshots=mock_snaps)

    with patch.object(dispatcher.session, 'post_gate_event', return_value=True) as mock_post:
        dispatcher.start()
        # Enqueue with force=True but no observation image and no snapshots in DB
        dispatcher.enqueue(None, 'evt-no-images', force=True, stage='POST')

        for _ in range(20):
            if mock_post.called:
                break
            time.sleep(0.05)

        dispatcher.stop()

        # Must NOT call post_gate_event because zero evidence proof images exist
        assert not mock_post.called
        mock_repo.mark_cloud_delivery.assert_called_with(
            'evt-no-images',
            'PENDING',
            'Waiting for evidence proof images before cloud POST'
        )


def _make_jwt(exp_ts: float) -> str:
    import base64
    import json
    hdr = base64.urlsafe_b64encode(json.dumps({'alg': 'HS256'}).encode()).decode().rstrip('=')
    body = base64.urlsafe_b64encode(json.dumps({'exp': exp_ts}).encode()).decode().rstrip('=')
    return f'{hdr}.{body}.sig'


def test_prosper_session_auto_refreshes_and_retries_on_401(mock_settings):
    """When POST returns 401 (expired token), auto-refresh token and immediately retry POST."""
    cfg = mock_settings.model_copy(update={'prosper_bearer_token': None, 'prosper_api_key': None})
    session = ProsperSession(cfg)
    session._token = 'stale-token'
    session._token_expires_at = time.monotonic() + 300
    # Simulate that a login happened recently (old cooldown bug would have blocked refresh)
    session._last_auth_attempt = time.monotonic()

    resp_401 = MagicMock(status_code=401, text='Token expired', content=b'Token expired')
    resp_401.json.side_effect = ValueError('not json')
    resp_login = MagicMock(status_code=200, text='ok', content=b'{"accessToken": "fresh-token", "expiresIn": 900}')
    resp_login.json.return_value = {'accessToken': 'fresh-token', 'expiresIn': 900}
    resp_200 = MagicMock(status_code=200, text='{"eventId": "evt-ok"}', content=b'{"eventId": "evt-ok"}')
    resp_200.json.return_value = {'eventId': 'evt-ok'}

    with patch.object(session.session, 'post', side_effect=[resp_401, resp_login, resp_200]) as mock_post:
        result = session.post_gate_event({'id': 'ev-1', 'Containers': []})
        assert result == {'eventId': 'evt-ok'}
        assert session._token == 'fresh-token'
        assert mock_post.call_count == 3
        # Verify the retry used the fresh token
        retry_headers = mock_post.call_args_list[2].kwargs['headers']
        assert retry_headers['Authorization'] == 'Bearer fresh-token'


def test_prosper_session_put_images_auto_refreshes_on_401(mock_settings):
    """When PUT /images returns 401, auto-refresh token and immediately retry PUT."""
    cfg = mock_settings.model_copy(update={'prosper_bearer_token': None, 'prosper_api_key': None})
    session = ProsperSession(cfg)
    session._token = 'stale-token'
    session._token_expires_at = time.monotonic() + 300

    resp_401 = MagicMock(status_code=401, text='Unauthorized', content=b'Unauthorized')
    resp_login = MagicMock(status_code=200, text='ok', content=b'{"accessToken": "fresh-put-token", "expiresIn": 900}')
    resp_login.json.return_value = {'accessToken': 'fresh-put-token', 'expiresIn': 900}
    resp_200 = MagicMock(status_code=200, text='{"updated": true}', content=b'{"updated": true}')
    resp_200.json.return_value = {'updated': True}

    with patch.object(session.session, 'put', side_effect=[resp_401, resp_200]) as mock_put, \
         patch.object(session.session, 'post', return_value=resp_login):
        result = session.put_gate_event_images('cloud-evt-1', {'Images': []})
        assert result == {'updated': True}
        assert mock_put.call_count == 2
        retry_headers = mock_put.call_args_list[1].kwargs['headers']
        assert retry_headers['Authorization'] == 'Bearer fresh-put-token'


def test_prosper_session_proactively_refreshes_expired_static_jwt(mock_settings):
    """If configured static bearer token is an expired JWT, switch to dynamic login automatically."""
    expired_jwt = _make_jwt(time.time() - 120)
    fresh_jwt = _make_jwt(time.time() + 900)
    cfg = mock_settings.model_copy(update={'prosper_bearer_token': SecretStr(expired_jwt)})
    session = ProsperSession(cfg)

    resp_login = MagicMock(status_code=200, text='ok', content=b'ok')
    resp_login.json.return_value = {'accessToken': fresh_jwt, 'expiresIn': 900}

    with patch.object(session.session, 'post', return_value=resp_login) as mock_post:
        headers = session.get_auth_headers()
        assert headers['Authorization'] == f'Bearer {fresh_jwt}'
        assert mock_post.called
        assert session._force_dynamic_auth is True


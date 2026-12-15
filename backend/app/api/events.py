from typing import Literal
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from app.snapshots.proof import proof_jpeg

router = APIRouter(prefix='/api', tags=['events'])


@router.get('/gate-events')
def events(request: Request, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
           container: str | None = Query(None, max_length=11), camera_id: str | None = None,
           event_type: Literal['ENTRY', 'EXIT', 'UNKNOWN'] | None = None,
           status: Literal['CONFIRMED', 'NEEDS_REVIEW'] | None = None):
    return request.app.state.repository.events(limit, offset, container, camera_id, event_type, status)


@router.get('/gate-events/{event_id}')
def event(event_id: str, request: Request):
    result = request.app.state.repository.event(event_id)
    if result is None:
        raise HTTPException(404, 'Event not found')
    result['evidence_manifest'] = request.app.state.snapshots.build_evidence_manifest(
        result, min_quality=getattr(request.app.state.runtime.settings, 'cloud_min_proof_quality', 2.5)
    )
    all_snaps = result.get('snapshots') or []
    manifest_captures = result.get('evidence_manifest', {}).get('captures') or []
    manifest_cams = {c.get('camera_id') for c in manifest_captures if c.get('camera_id')}
    all_cams = {s.get('camera_id') for s in all_snaps if s.get('camera_id')}
    if len(manifest_cams) >= len(all_cams) and manifest_captures:
        result['snapshots'] = manifest_captures
    else:
        result['snapshots'] = all_snaps
    # Ensure primary snapshot matches index 0 of snapshots list for all consumers
    if result.get('primary_snapshot_id') and result.get('snapshots'):
        prim_id = result['primary_snapshot_id']
        snaps = result['snapshots']
        prim_idx = next((i for i, s in enumerate(snaps) if s.get('id') == prim_id), -1)
        if prim_idx > 0:
            snaps.insert(0, snaps.pop(prim_idx))
    result['ocr_crops'] = request.app.state.runtime.ocr_store.event_crops(event_id)
    return result


@router.get('/ocr-crops/{job_id}')
def ocr_crop(job_id: int, request: Request):
    path = request.app.state.runtime.ocr_store.crop_path(job_id)
    if path is None:
        raise HTTPException(404, 'OCR crop unavailable')
    return FileResponse(path, media_type='image/png', headers={'Cache-Control': 'no-cache'})


@router.get('/gate-events/{event_id}/json')
def event_json(event_id: str, request: Request):
    result = request.app.state.repository.event(event_id)
    if result is None:
        raise HTTPException(404, 'Event not found')
    json_path = request.app.state.snapshots.save_event_json(event_id, result)
    return FileResponse(json_path, media_type='application/json', filename=f'event_{event_id}.json')



@router.get('/ocr-results')
def ocr_results(request: Request, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
    return request.app.state.repository.ocr_results(limit, offset)


@router.get('/snapshots/{snapshot_id}')
def snapshot(snapshot_id: str, request: Request, proof: bool = False):
    row = request.app.state.repository.snapshot(snapshot_id)
    if row is None:
        raise HTTPException(404, 'Snapshot not found')
    path = request.app.state.snapshots.path(row['image_path'])
    if not path.is_file():
        raise HTTPException(404, 'Snapshot file unavailable')
    if proof:
        event_record = request.app.state.repository.event(row['event_id'])
        data = proof_jpeg(path.read_bytes(), row, event_record or {})
        return Response(data, media_type='image/jpeg', headers={'Cache-Control': 'no-cache'})
    media_type = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
    return FileResponse(path, media_type=media_type)


@router.get('/gate-events/retention/status')
def retention_status(request: Request):
    runtime = getattr(request.app.state, 'runtime', None)
    if not runtime or not hasattr(runtime, 'retention'):
        return {'enabled': False, 'message': 'Retention service not initialized'}
    return runtime.retention.status()


@router.post('/gate-events/retention/cleanup')
def trigger_retention_cleanup(request: Request):
    runtime = getattr(request.app.state, 'runtime', None)
    if not runtime or not hasattr(runtime, 'retention'):
        raise HTTPException(503, 'Retention service not initialized')
    return runtime.retention.cleanup_expired_events()

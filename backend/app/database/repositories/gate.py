import difflib
import hashlib
import logging
import re
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from uuid import uuid4
from typing import Any
from sqlalchemy import and_, delete, func, or_, select, update

from app.database.models import Camera, DetectionRecord, GateEvent, OCRResult, Snapshot, SystemLog
from app.domain import Observation, Validation, utcnow
from app.snapshots.snapshot_manager import SnapshotManager
from app.ocr.validator import is_valid_iso_6346, KNOWN_BIC_PREFIXES
from app.ocr.consensus import CharacterConsensus

log = logging.getLogger('gate')


def serialize(record):
    result = {column.name: getattr(record, column.name) for column in record.__table__.columns}
    return {key: value.isoformat() + 'Z' if isinstance(value, datetime) else value for key, value in result.items()}


def ocr_similarity_score(s1: str | None, s2: str | None) -> float:
    """Return character similarity ratio (0.0 to 1.0) between two OCR strings using SequenceMatcher."""
    if not s1 or not s2:
        return 0.0
    s1, s2 = s1.strip().upper(), s2.strip().upper()
    if s1 == s2:
        return 1.0
    return difflib.SequenceMatcher(None, s1, s2).ratio()


def datetime_diff_seconds(dt1: Any, dt2: Any) -> float:
    """Safe absolute seconds difference between offset-naive, offset-aware datetimes, or ISO strings."""
    if not dt1 or not dt2:
        return float('inf')
    try:
        if isinstance(dt1, str):
            dt1 = datetime.fromisoformat(dt1.replace('Z', '+00:00'))
        if isinstance(dt2, str):
            dt2 = datetime.fromisoformat(dt2.replace('Z', '+00:00'))
        t1 = dt1.replace(tzinfo=None)
        t2 = dt2.replace(tzinfo=None)
        return abs((t1 - t2).total_seconds())
    except Exception:
        return float('inf')


COMMON_OCR_CONFUSIONS = {
    ('F', 'I'), ('I', 'F'), ('8', '1'), ('1', '8'), ('8', '0'), ('0', '8'),
    ('8', '3'), ('3', '8'), ('8', 'B'), ('B', '8'), ('0', 'O'), ('O', '0'),
    ('0', 'D'), ('D', '0'), ('0', 'Q'), ('Q', '0'), ('0', 'C'), ('C', '0'),
    ('1', 'I'), ('I', '1'), ('1', '7'), ('7', '1'), ('1', 'T'), ('T', '1'),
    ('1', 'L'), ('L', '1'), ('5', 'S'), ('S', '5'), ('2', 'Z'), ('Z', '2'),
    ('6', 'G'), ('G', '6'), ('6', 'C'), ('C', '6'), ('K', 'R'), ('R', 'K'),
    ('U', 'V'), ('V', 'U'), ('E', 'F'), ('F', 'E'), ('P', 'F'), ('F', 'P'),
    ('P', 'R'), ('R', 'P'), ('C', 'O'), ('O', 'C'), ('A', '4'), ('4', 'A'),
    ('2', '1'), ('1', '2'), ('6', '0'), ('0', '6'), ('3', '9'), ('9', '3'),
    ('1', '6'), ('6', '1'), ('D', 'L'), ('L', 'D'), ('F', 'A'), ('A', 'F'),
    ('Z', 'D'), ('D', 'Z'), ('D', 'O'), ('O', 'D'), ('D', 'U'), ('U', 'D'),
}


def is_distinct_container(num1: str | None, num2: str | None) -> bool:
    """Return True if both are valid ISO 6346 container numbers representing different physical containers.
    
    Returns False when both strings represent the same container (even with common OCR substitutions,
    noisy character reads, or check-digit flips resulting from 1-2 character errors).
    """
    if not num1 or not num2:
        return False
    s1, s2 = num1.strip().upper(), num2.strip().upper()
    if s1 == s2:
        return False
    if is_valid_iso_6346(s1) and is_valid_iso_6346(s2):
        d1 = ''.join(c for c in s1 if c.isdigit())
        d2 = ''.join(c for c in s2 if c.isdigit())
        pref1, pref2 = s1[:4], s2[:4]
        from app.ocr.validator import KNOWN_BIC_PREFIXES
        p1_known = pref1 in KNOWN_BIC_PREFIXES
        p2_known = pref2 in KNOWN_BIC_PREFIXES

        matching_prefix_letters = sum(1 for a, b in zip(pref1, pref2) if a == b)
        matching_serial_digits = sum(1 for a, b in zip(d1[:6], d2[:6]) if a == b) if len(d1) >= 6 and len(d2) >= 6 else 0
        body_diff_pairs = [(s1[i], s2[i]) for i in range(min(10, len(s1))) if s1[i] != s2[i]]
        all_body_confused = bool(body_diff_pairs and all((a, b) in COMMON_OCR_CONFUSIONS for a, b in body_diff_pairs))

        sim = ocr_similarity_score(s1, s2)

        # 1. 6 serial digits match exactly (e.g. TONU7922656 vs TCNU7922652, or TCLU2446617 vs ZZGU2446617):
        # Same physical container if at least 2 prefix letters match, or at least one prefix is unverified in BIC registry.
        # Completely different owner codes where BOTH are verified BIC operators (e.g. TGHU vs MSCU with coincidental matching digits on twin trailers) are distinct!
        if len(d1) >= 6 and len(d2) >= 6 and (d1[:6] == d2[:6] or (len(s1) >= 10 and len(s2) >= 10 and s1[4:10] == s2[4:10])):
            if matching_prefix_letters >= 2 or all_body_confused or (not p1_known or not p2_known) or sim >= 0.65:
                return False
            return True

        # 2. Shifted digits / substring overlap (e.g. IAAU1762427 vs AAUU7624279: '76242' in both; IAAU1736011 vs AAUU7360113: '736011' in both):
        if len(d1) >= 4 and len(d2) >= 4:
            has_sub = any(d1[k:k+4] in d2 for k in range(len(d1) - 3))
            if has_sub and (sim >= 0.65 or not p1_known or not p2_known):
                return False

        # 3. High visual / OCR similarity (e.g. WISU6443771 vs WHSU6464371: sim=0.818):
        if sim >= 0.78:
            return False

        # 4. Same or similar prefix (at least 3 letters match, e.g. ESLU2222850 vs ESLU2226100, MSMU5386335 vs MSMU5388338, MRKU1751000 vs MRKU7756009, AXIU1960888 vs AXIU9810380):
        # Serial digits must have at least 4 matching positions, or at least 3 matching positions with high similarity (>= 0.70), or recognized digit confusions:
        if matching_prefix_letters >= 3:
            confused_pairs_count = sum(1 for a, b in body_diff_pairs if (a, b) in COMMON_OCR_CONFUSIONS or (b, a) in COMMON_OCR_CONFUSIONS)
            if matching_serial_digits >= 4 or (matching_serial_digits >= 3 and (sim >= 0.60 or not p1_known or not p2_known)) or (matching_serial_digits >= 2 and confused_pairs_count >= 2):
                return False

        # 5. Recognized body confusions across prefix and serial:
        if matching_prefix_letters >= 2 and all_body_confused:
            return False

        # 6. Unverified BIC prefix versus registered BIC prefix (e.g. IHUU3290561 vs WHSU6532590):
        # When one candidate has a verified registered shipping line prefix (e.g. WHSU - Wan Hai)
        # and the other has an unverified prefix (e.g. IHUU), and they share letters or high digit similarity,
        # the unverified read is an OCR artifact/distortion of the same container, not a distinct container.
        digit_ratio = difflib.SequenceMatcher(None, d1, d2).ratio() if d1 and d2 else 0.0
        if (p1_known != p2_known) and (matching_prefix_letters >= 2 or sim >= 0.45 or digit_ratio >= 0.45):
            return False

        return True
    return False


class GateRepository:
    def __init__(self, db):
        self.db = db
        self._write_lock = Lock()

    def _capture_provenance(self, session, snapshots, snapshot_id, event_id, camera_id,
                            timestamp, image_path, detections, number, source_id='', sequence=0,
                            identity_basis='OCR'):
        exact = [asdict(d) for d in detections if d.camera_id == camera_id and d.frame_timestamp == timestamp
                 and d.class_name in ('container', 'container_object')]
        context = {'snapshot_id': snapshot_id, 'event_id': event_id, 'camera_id': camera_id,
                   'timestamp': timestamp.isoformat() + 'Z', 'source_id': source_id,
                   'frame_sequence': sequence, 'container_number': number,
                   'identity_basis': identity_basis,
                   'image_sha256': hashlib.sha256(snapshots.path(image_path).read_bytes()).hexdigest(),
                   'container_detections': [{**d, 'frame_timestamp': d['frame_timestamp'].isoformat() + 'Z'} for d in exact]}
        session.add(SystemLog(id=str(uuid4()), event_id=event_id, level='INFO',
                              event_name='capture_provenance', context=context))

    def save_passage(self, passage, snapshots, confirmations):
        """Commit one completed truck, including independently voted identities.

        Region labels are internal; repeated numbers on different parts of the
        same chassis count once. Conflicting/partial evidence stays local.
        """
        candidates = {}
        uncertain = passage.ambiguous
        for region in passage.regions:
            votes = region.votes.most_common()
            if not votes:
                uncertain = True
                continue
            number, count = votes[0]
            if not is_valid_iso_6346(number):
                uncertain = True
                continue
            if count < confirmations or (len(votes) > 1 and votes[1][1] == count):
                uncertain = True
            validation, job = region.reads[number]
            if number not in candidates or count > candidates[number][0]:
                candidates[number] = (count, validation, job)
        entries = list(candidates.items())
        created_paths = []
        try:
            with self._write_lock, self.db.sessions.begin() as session:
                if session.get(GateEvent, passage.id):
                    return passage.id
                first = entries[0] if entries else None
                event = GateEvent(id=passage.id, gate_id=passage.gate_id, lane_id=passage.lane_id,
                                  timestamp=passage.started, event_type=passage.direction,
                                  container_number=first[0] if first else None,
                                  container_number_2=None,
                                  iso_code_1=first[1][1].size_type if first else None,
                                  iso_code_2=None,
                                  is_twin=False, status='CONFIRMED' if entries and not uncertain else 'NEEDS_REVIEW')
                session.add(event)
                session.flush()
                for index, (number, (_, validation, job)) in enumerate(entries):
                    detection_id, snapshot_id = str(uuid4()), str(uuid4())
                    slot = 'SINGLE'
                    origin = f'{job.origin_key}:{number}'
                    image = job.frame.image
                    # Give each identity its own proof view, even when two
                    # numbers were read from one camera frame. Include context
                    # around the number, without copying another truck's image.
                    h,w = image.shape[:2]
                    x1,y1,x2,y2 = job.detection.bbox
                    cx,cy = (x1+x2)/2,(y1+y2)/2
                    cw,ch = min(w,max(320,int((x2-x1)*6))),min(h,max(240,int((y2-y1)*12)))
                    left,top = max(0,min(w-cw,int(cx-cw/2))),max(0,min(h-ch,int(cy-ch/2)))
                    proof_image = image[top:top+ch,left:left+cw].copy()
                    obs = Observation(origin, passage.gate_id, job.track_id,
                                      job.detection, validation, passage.direction, proof_image,
                                      passage.started, True, slot_position=slot, is_twin=False)
                    path = snapshots.save(snapshot_id, obs, passage.id)
                    created_paths.append(path)
                    context_id = str(uuid4())
                    context_path = snapshots.save_side_snapshot(passage.id,
                        f'{job.detection.camera_id}_{snapshot_id}_context', job.frame.image)
                    created_paths.append(context_path)
                    session.add(DetectionRecord(id=detection_id, event_id=passage.id,
                        camera_id=job.detection.camera_id, origin_key=obs.origin_key,
                        track_id=job.track_id, class_name=job.detection.class_name,
                        confidence=job.detection.confidence, bbox=list(job.detection.bbox),
                        timestamp=job.detection.frame_timestamp))
                    session.flush()
                    session.add(OCRResult(id=str(uuid4()), detection_id=detection_id,
                        raw_text=validation.raw_text, normalized_text=number, confidence=validation.confidence,
                        valid_format=validation.valid_format, valid_check_digit=validation.valid_check_digit,
                        validation_status=validation.validation_status))
                    session.add(Snapshot(id=snapshot_id,event_id=passage.id,camera_id=job.detection.camera_id,
                        image_path=path,timestamp=job.detection.frame_timestamp))
                    session.add(Snapshot(id=context_id,event_id=passage.id,camera_id=job.detection.camera_id,
                        image_path=context_path,timestamp=job.detection.frame_timestamp))
                session.add(SystemLog(id=str(uuid4()),event_id=passage.id,level='INFO',
                    event_name='truck_passage_finalized',context={'lane_id':passage.lane_id,
                    'identities':list(candidates),'needs_review':uncertain or not entries}))
            try:
                snapshots.save_event_json(passage.id, self.event(passage.id))
            except OSError:
                # The committed DB and image references remain authoritative.
                import logging
                logging.getLogger('gate').exception('passage_manifest_write_failed')
            return passage.id
        except Exception:
            for path in created_paths:
                snapshots.remove(path)
            raise

    def finalize_passage_session(self, session, snapshots):
        """
        Commit a finalized multi-camera container passage session.
        Stores:
        - ONE authoritative container number and ISO code determined via multi-frame consensus
        - Exactly ONE best image from EVERY camera on that gate (preserving all distinct angles)
        - Full event metadata, evidence JSON, and system log
        """
        created_paths = []
        try:
            with self._write_lock, self.db.sessions.begin() as db_session:
                # Look for existing event on this gate
                existing = db_session.get(GateEvent, session.event_id)
                committed = db_session.scalar(select(SystemLog.id).where(
                    SystemLog.event_id == session.event_id,
                    SystemLog.event_name == 'multi_camera_passage_finalized'))
                if committed and existing:
                    # If already confirmed with container number, nothing to update
                    if existing.status == 'CONFIRMED' and existing.container_number:
                        return session.event_id
                    # If previously NEEDS_REVIEW / unconfirmed, and new consensus container number is now available:
                    container_num, iso_code, conf = session.get_consensus_container_number()
                    if container_num:
                        existing.container_number = container_num
                        if iso_code:
                            existing.iso_code_1 = iso_code
                        if is_valid_iso_6346(container_num):
                            existing.status = 'CONFIRMED'
                        db_session.flush()
                        return session.event_id
                    return session.event_id

                best_frames = session.get_best_frame_per_camera()
                container_num, iso_code, conf = session.get_consensus_container_number()

                # Ghost/passerby elimination guard:
                # If there is NO container number AND NO verified physical container proof across any captured frames,
                # discard this spurious session without cluttering the database or operator UI with empty events.
                has_container_proof = False
                for c_id, f_list in (session.captured_frames or {}).items():
                    for f_cand in f_list:
                        for d in getattr(f_cand, 'detections', []):
                            c_name = getattr(d, 'class_name', '')
                            conf_val = getattr(d, 'confidence', 0.0)
                            b_box = getattr(d, 'bbox', [])
                            if len(b_box) == 4 and conf_val >= 0.20:
                                bw = b_box[2] - b_box[0]
                                bh = b_box[3] - b_box[1]
                                if c_name in ('container', 'container_object'):
                                    if bw >= 35.0 and bh >= 25.0 and (bw * bh) >= 1000.0 and (bw / max(bh, 1.0)) >= 0.20:
                                        has_container_proof = True
                                        break
                                elif c_name == 'container_number' and bw >= 20.0 and bh >= 8.0:
                                    has_container_proof = True
                                    break
                                elif c_name == 'iso_code' and bw >= 12.0 and bh >= 6.0:
                                    has_container_proof = True
                                    break
                        if has_container_proof:
                            break
                    if has_container_proof:
                        break

                if not container_num and not has_container_proof:
                    log.info('spurious_passage_discarded_no_container', extra={
                        'session_id': session.session_id,
                        'event_id': session.event_id,
                        'gate_id': session.gate_id
                    })
                    return session.event_id

                val_check = None
                if container_num:
                    from app.ocr.validator import ContainerValidator
                    from app.domain import OCRRead
                    import re
                    val_check = ContainerValidator().validate(OCRRead(raw_text=container_num, confidence=conf))
                is_valid_format = bool(container_num and len(container_num) == 11 and re.match(r'^[A-Z]{4}[0-9]{7}$', container_num))
                matching_votes = sum(
                    1 for c in (getattr(session, 'ocr_candidates', None) or [])
                    if c and getattr(c, 'valid_check_digit', False) and getattr(c, 'normalized_text', '') == container_num
                ) if container_num else 0
                # Prevent single-frame low-confidence coincidental check-digit hallucinations (e.g. 1 reading at 64.4%-81%):
                # Require EITHER >= 2 corroborating reads OR a high-confidence (>= 0.82) read to auto-confirm at session close.
                has_strong_evidence = bool(matching_votes >= 2 or float(conf or 0.0) >= 0.82)
                is_confirmed = is_valid_format and is_valid_iso_6346(container_num) and has_strong_evidence
                status = 'CONFIRMED' if is_confirmed else 'NEEDS_REVIEW'

                # Trailing low-confidence single-read misread guard (e.g. WHSU2156128 at 64.4% 8s after WHSU6736206):
                # If this session only has 1 low-confidence read (< 0.78) and a CONFIRMED event with the same
                # 4-letter owner prefix already passed on the same gate within 15s, do NOT spawn a fake event!
                if container_num and not has_strong_evidence and (getattr(session, 'container_slot', 'CONTAINER_1') or 'CONTAINER_1') == 'CONTAINER_1':
                    recent_same_prefix = db_session.scalar(select(GateEvent).where(
                        GateEvent.id != session.event_id,
                        GateEvent.gate_id == session.gate_id,
                        GateEvent.status == 'CONFIRMED',
                        GateEvent.container_number.like(f'{container_num[:4]}%'),
                        GateEvent.timestamp >= session.created_at - timedelta(seconds=15),
                        GateEvent.timestamp <= session.created_at + timedelta(seconds=15),
                    ).order_by(GateEvent.timestamp.desc()))
                    if recent_same_prefix:
                        log.info('trailing_low_conf_misread_suppressed', extra={
                            'session_id': session.session_id,
                            'event_id': session.event_id,
                            'suppressed_number': container_num,
                            'suppressed_conf': round(float(conf or 0.0), 3),
                            'confirmed_event_id': recent_same_prefix.id,
                            'confirmed_number': recent_same_prefix.container_number,
                        })
                        return recent_same_prefix.id

                slot_pos = getattr(session, 'container_slot', 'CONTAINER_1') or 'CONTAINER_1'
                dedup_sec = float(getattr(self, 'dedup_seconds', 35.0) or 35.0)
                same_window = float(getattr(self, 'same_container_event_window_seconds', 300.0) or 300.0)
                delta = timedelta(seconds=max(dedup_sec, 60.0))
                container_delta = timedelta(seconds=max(same_window, 300.0))

                # 5-minute same-container window check:
                # If an authoritative event with this exact container number ALREADY exists on this gate
                # in this direction within same_container_event_window_seconds (default 5 mins),
                # this current session represents a re-read, pause, or boom-barrier wait of the SAME vehicle.
                if slot_pos == 'CONTAINER_1' and container_num:
                    prior_event = db_session.scalar(select(GateEvent).where(
                        GateEvent.id != session.event_id,
                        GateEvent.gate_id == session.gate_id,
                        GateEvent.container_number == container_num,
                        (GateEvent.event_type == session.direction) | (GateEvent.event_type == 'UNKNOWN'),
                        GateEvent.status != 'DUPLICATE',
                        func.coalesce(GateEvent.cloud_delivery_state, 'PENDING') != 'DUPLICATE',
                        GateEvent.timestamp >= session.created_at - container_delta,
                        GateEvent.timestamp <= session.created_at + container_delta,
                    ).order_by(GateEvent.timestamp.asc()))
                    if not prior_event and len(container_num) == 11:
                        # Also catch waiting-truck OCR optical variants within the same-container window
                        # where is_distinct_container() confirms it is the SAME physical container.
                        wait_delta = timedelta(seconds=min(float(same_window), 300.0))
                        same_pref_cands = db_session.scalars(select(GateEvent).where(
                            GateEvent.id != session.event_id,
                            GateEvent.gate_id == session.gate_id,
                            GateEvent.container_number.like(f'{container_num[:4]}%'),
                            (GateEvent.event_type == session.direction) | (GateEvent.event_type == 'UNKNOWN'),
                            GateEvent.status != 'DUPLICATE',
                            func.coalesce(GateEvent.cloud_delivery_state, 'PENDING') != 'DUPLICATE',
                            GateEvent.timestamp >= session.created_at - wait_delta,
                            GateEvent.timestamp <= session.created_at + wait_delta,
                        ).order_by(GateEvent.timestamp.asc())).all()
                        for cand in same_pref_cands:
                            if cand.container_number and not is_distinct_container(cand.container_number, container_num):
                                prior_event = cand
                                break
                    if prior_event:
                        if existing and existing.id != prior_event.id:
                            ex_num = existing.container_number or ''
                            if not ex_num or not is_distinct_container(ex_num, prior_event.container_number):
                                # Protect cloud-delivered events: never demote an event already acknowledged by cloud
                                if existing.cloud_event_id or existing.cloud_delivery_state == 'DELIVERED':
                                    if not prior_event.cloud_event_id and prior_event.cloud_delivery_state != 'DELIVERED':
                                        prior_event.status = 'DUPLICATE'
                                        prior_event.cloud_delivery_state = 'DUPLICATE'
                                        prior_event.cloud_synced = True
                                    target_event_id = existing.id
                                else:
                                    existing.status = 'DUPLICATE'
                                    existing.cloud_delivery_state = 'DUPLICATE'
                                    existing.cloud_synced = True
                                    target_event_id = prior_event.id
                                    existing = prior_event
                        else:
                            target_event_id = prior_event.id
                            existing = prior_event

                if not existing and slot_pos == 'CONTAINER_1':
                    # 1. Search for existing event on the same gate with the exact same container number within container_delta (15 mins)
                    if container_num:
                        existing = db_session.scalar(select(GateEvent).where(
                            GateEvent.gate_id == session.gate_id,
                            GateEvent.container_number == container_num,
                            (GateEvent.event_type == session.direction) | (GateEvent.event_type == 'UNKNOWN'),
                            GateEvent.status != 'DUPLICATE',
                            func.coalesce(GateEvent.cloud_delivery_state, 'PENDING') != 'DUPLICATE',
                            GateEvent.timestamp >= session.created_at - container_delta,
                            GateEvent.timestamp <= session.created_at + container_delta,
                        ).order_by(GateEvent.timestamp.desc()))

                        # 2. Suffix / serial match (matching 6 serial digits)
                        if not existing and len(container_num) == 11 and container_num[4:].isdigit():
                            suffix = container_num[4:]
                            num_serial = container_num[4:10]
                            cands = db_session.scalars(select(GateEvent).where(
                                GateEvent.gate_id == session.gate_id,
                                (GateEvent.event_type == session.direction) | (GateEvent.event_type == 'UNKNOWN'),
                                GateEvent.status != 'DUPLICATE',
                                func.coalesce(GateEvent.cloud_delivery_state, 'PENDING') != 'DUPLICATE',
                                GateEvent.timestamp >= session.created_at - container_delta,
                                GateEvent.timestamp <= session.created_at + container_delta,
                            ).order_by(GateEvent.timestamp.desc())).all()
                            for c in cands:
                                c1 = c.container_number or ''
                                if len(c1) == 11 and c1[4:].isdigit():
                                    time_gap = abs(datetime_diff_seconds(c.timestamp, session.created_at))
                                    if time_gap <= 45.0 and not is_distinct_container(container_num, c1) and (c1[4:] == suffix or c1[4:10] == num_serial):
                                        existing = c
                                        break

                    # 3. Absorb any in-flight / draft / unverified dwell event created on the lane during this passage
                    if not existing and slot_pos == 'CONTAINER_1':
                        # 3a. Direct session linkage: if live OCR already saved detections referencing this exact session_id
                        if getattr(session, 'session_id', None):
                            linked_ev_id = db_session.scalar(select(DetectionRecord.event_id).where(
                                DetectionRecord.origin_key.like(f'%{session.session_id}%')
                            ).limit(1))
                            if linked_ev_id:
                                linked_ev = db_session.get(GateEvent, linked_ev_id)
                                if linked_ev and linked_ev.status != 'DUPLICATE':
                                    existing = linked_ev

                    if not existing and slot_pos == 'CONTAINER_1':
                        draft_cand = db_session.scalars(select(GateEvent).where(
                            GateEvent.gate_id == session.gate_id,
                            GateEvent.status != 'DUPLICATE',
                            GateEvent.timestamp >= session.created_at - delta,
                            GateEvent.timestamp <= session.created_at + delta,
                        ).order_by(GateEvent.timestamp.desc())).first()
                        if draft_cand:
                            d_num = draft_cand.container_number
                            is_prior_finalized = bool(db_session.scalar(select(SystemLog.id).where(
                                SystemLog.event_id == draft_cand.id,
                                SystemLog.event_name == 'multi_camera_passage_finalized'
                            )))
                            time_gap = abs(datetime_diff_seconds(draft_cand.timestamp, session.created_at))
                            if not is_prior_finalized:
                                is_unverified_dwell = bool(d_num and d_num[:4] not in KNOWN_BIC_PREFIXES and is_confirmed)
                                # Also absorb if live OCR already confirmed this passage (d_num present) and session finalized without a second read within 15s
                                is_same_live_passage = bool(d_num and not container_num and time_gap <= 15.0)
                                if (container_num and d_num and not is_distinct_container(d_num, container_num)) or (container_num and not d_num) or is_unverified_dwell or is_same_live_passage:
                                    existing = draft_cand
                            elif d_num and not container_num and draft_cand.status == 'CONFIRMED' and time_gap <= 12.0:
                                # Trailing ghost session of the same truck within 12s of its CONFIRMED event:
                                # absorb its trailing snapshots instead of spawning a duplicate NEEDS_REVIEW(None) row!
                                existing = draft_cand

                    # 4. If container_num is missing, never merge into a previously confirmed event of another container.
                    # An unconfirmed detection must remain independent to prevent polluting previous container's evidence.

                target_event_id = existing.id if existing else session.event_id

                # Merge folders when existing event is absorbed by this passage session
                should_merge_folders = (
                    existing and existing.id != session.event_id and snapshots and hasattr(snapshots, 'evidence_manager')
                    and container_num
                    and (not existing.container_number or not is_distinct_container(existing.container_number, container_num) or (existing.container_number[:4] not in KNOWN_BIC_PREFIXES and container_num[:4] in KNOWN_BIC_PREFIXES))
                )
                if should_merge_folders:
                    snapshots.evidence_manager.merge_event_folders(session.event_id, target_event_id, container_number=container_num)
                    # Reparent snapshots, detections, and logs in database so primary event retains full multi-camera evidence
                    db_session.execute(
                        update(Snapshot)
                        .where(Snapshot.event_id == session.event_id)
                        .values(event_id=target_event_id)
                    )
                    db_session.execute(
                        update(DetectionRecord)
                        .where(DetectionRecord.event_id == session.event_id)
                        .values(event_id=target_event_id)
                    )
                    db_session.execute(
                        update(SystemLog)
                        .where(SystemLog.event_id == session.event_id)
                        .values(event_id=target_event_id)
                    )
                elif snapshots and hasattr(snapshots, 'evidence_manager') and container_num:
                    snapshots.evidence_manager.update_container_number(target_event_id, container_num)

                sess_cloud_ev_id = getattr(session, 'cloud_event_id', None)
                sess_cloud_visit_id = getattr(session, 'cloud_visit_id', None)
                if not existing:
                    event = GateEvent(
                        id=session.event_id,
                        gate_id=session.gate_id,
                        lane_id=session.gate_id,
                        timestamp=session.created_at,
                        event_type=session.direction,
                        container_number=container_num,
                        container_number_2=None,
                        iso_code_1=iso_code,
                        iso_code_2=None,
                        is_twin=False,
                        status=status,
                        cloud_event_id=sess_cloud_ev_id,
                        cloud_visit_id=sess_cloud_visit_id,
                        cloud_delivery_state='EVENT_CREATED' if sess_cloud_ev_id else 'PENDING'
                    )
                    db_session.add(event)
                    db_session.flush()
                else:
                    if not existing.lane_id:
                        existing.lane_id = session.gate_id
                    if sess_cloud_ev_id and not existing.cloud_event_id:
                        existing.cloud_event_id = sess_cloud_ev_id
                    elif existing.cloud_event_id and not sess_cloud_ev_id:
                        session.cloud_event_id = existing.cloud_event_id
                    if sess_cloud_visit_id and not existing.cloud_visit_id:
                        existing.cloud_visit_id = sess_cloud_visit_id
                    elif existing.cloud_visit_id and not sess_cloud_visit_id:
                        session.cloud_visit_id = existing.cloud_visit_id
                    # Determine authoritative multi-frame multi-camera consensus across all reads
                    all_cands = list(session.ocr_candidates or [])
                    for ocr_rec, cam_id in db_session.execute(
                        select(OCRResult, DetectionRecord.camera_id)
                        .join(DetectionRecord, OCRResult.detection_id == DetectionRecord.id)
                        .where(DetectionRecord.event_id == existing.id)
                    ).all():
                        all_cands.append(Validation(
                            raw_text=getattr(ocr_rec, 'raw_text', '') or '',
                            normalized_text=getattr(ocr_rec, 'normalized_text', '') or '',
                            confidence=float(getattr(ocr_rec, 'confidence', 0.0) or 0.0),
                            valid_format=bool(getattr(ocr_rec, 'valid_format', False)),
                            valid_check_digit=bool(getattr(ocr_rec, 'valid_check_digit', False)),
                            validation_status=getattr(ocr_rec, 'validation_status', '') or '',
                            size_type=getattr(ocr_rec, 'size_type', None),
                            camera_id=cam_id
                        ))
                    best_c = CharacterConsensus.resolve(all_cands)
                    if best_c and best_c.normalized_text and best_c.valid_check_digit and is_valid_iso_6346(best_c.normalized_text):
                        if not existing.container_number or not is_distinct_container(existing.container_number, best_c.normalized_text) or existing.status == 'NEEDS_REVIEW':
                            existing.container_number = best_c.normalized_text
                            existing.status = 'CONFIRMED'
                            if best_c.size_type:
                                existing.iso_code_1 = best_c.size_type
                    if container_num and is_valid_iso_6346(container_num):
                        ex_num = existing.container_number or ''
                        c_count = db_session.scalar(select(func.count(func.distinct(DetectionRecord.camera_id))).where(DetectionRecord.event_id == existing.id)) or 0
                        if (not ex_num or existing.status == 'NEEDS_REVIEW' or
                            not is_distinct_container(ex_num, container_num) or
                            (ex_num and ex_num[:4] not in KNOWN_BIC_PREFIXES and container_num[:4] in KNOWN_BIC_PREFIXES) or
                            c_count <= 1):
                            existing.container_number = container_num
                            existing.status = 'CONFIRMED'
                    elif not existing.container_number and container_num:
                        existing.container_number = container_num
                    if iso_code and not existing.iso_code_1:
                        existing.iso_code_1 = iso_code

                # Absorb any nearby NEEDS_REVIEW ghost event on the same gate within +-12s
                # (either no container number OR unconfirmed same-owner-prefix misread like WHSU0312962),
                # preserving all snapshots onto this confirmed event.
                final_ev_obj = db_session.get(GateEvent, target_event_id)
                if final_ev_obj and final_ev_obj.status == 'CONFIRMED' and final_ev_obj.container_number and len(final_ev_obj.container_number) == 11:
                    nearby_ghosts = db_session.scalars(select(GateEvent).where(
                        GateEvent.id != target_event_id,
                        GateEvent.gate_id == session.gate_id,
                        GateEvent.status == 'NEEDS_REVIEW',
                        (GateEvent.container_number.is_(None) | GateEvent.container_number.like(f'{final_ev_obj.container_number[:4]}%')),
                        GateEvent.timestamp >= session.created_at - timedelta(seconds=12),
                        GateEvent.timestamp <= session.created_at + timedelta(seconds=12),
                    )).all()
                    for ghost in nearby_ghosts:
                        db_session.execute(
                            update(Snapshot).where(Snapshot.event_id == ghost.id).values(event_id=target_event_id)
                        )
                        db_session.execute(
                            update(DetectionRecord).where(DetectionRecord.event_id == ghost.id).values(event_id=target_event_id)
                        )
                        ghost.status = 'DUPLICATE'
                        ghost.cloud_delivery_state = 'DUPLICATE'
                        ghost.cloud_synced = True
                        ghost.cloud_delivery_error = f'Nearby NEEDS_REVIEW ghost merged into {target_event_id} ({final_ev_obj.container_number})'

                # Save the independent BEST frame for EVERY camera on this gate that captured a container
                primary_det_id = None
                for cam_id, frame_cand in best_frames.items():
                    # Strictly require container detection on this camera: skip building/people/empty frames
                    has_cntr = any(
                        getattr(d, 'class_name', '').lower() in ('container', 'cointainer', 'container_object', 'container_number', 'iso_code')
                        for d in (getattr(frame_cand, 'detections', []) or [])
                    )
                    if not has_cntr:
                        continue
                    snap_id = str(uuid4())
                    if hasattr(snapshots, 'evidence_manager'):
                        rel_best, rel_leg = snapshots.evidence_manager.save_best_frame(
                            target_event_id, cam_id, frame_cand.image,
                            direction=session.direction,
                            container_number=container_num or '',
                            quality_score=snapshots.compute_quality(frame_cand.image)
                        )
                        img_path = rel_leg
                    else:
                        img_path = snapshots.save_side_snapshot(
                            target_event_id, cam_id, frame_cand.image,
                            direction=session.direction,
                            text=container_num or '',
                            force=True
                        )
                    created_paths.append(img_path)
                    existing_snap = db_session.scalar(select(Snapshot).where(
                        (Snapshot.image_path == img_path) |
                        ((Snapshot.event_id == target_event_id) & (Snapshot.camera_id == cam_id))
                    ))
                    if not existing_snap:
                        db_session.add(Snapshot(
                            id=snap_id,
                            event_id=target_event_id,
                            camera_id=cam_id,
                            image_path=img_path,
                            timestamp=frame_cand.timestamp
                        ))
                    else:
                        existing_snap.event_id = target_event_id
                        existing_snap.camera_id = cam_id
                        existing_snap.image_path = img_path
                        existing_snap.timestamp = frame_cand.timestamp
                    self._capture_provenance(db_session, snapshots, existing_snap.id if existing_snap else snap_id,
                        target_event_id, cam_id, frame_cand.timestamp, img_path, frame_cand.detections,
                        container_num, frame_cand.source_id, frame_cand.frame_sequence, "PASSAGE")

                    # Record the container detection records for this camera
                    cam_has_det = False
                    for d in (frame_cand.detections or []):
                        raw_cname = getattr(d, 'class_name', '')
                        cname_l = raw_cname.lower()
                        if cname_l in ('container', 'cointainer', 'container_object'):
                            cname = 'container'
                        elif cname_l in ('container_number',):
                            cname = 'container_number'
                        elif cname_l in ('iso_code',):
                            cname = 'iso_code'
                        else:
                            continue
                        d_id = str(uuid4())
                        if primary_det_id is None:
                            primary_det_id = d_id
                        db_session.add(DetectionRecord(
                            id=d_id,
                            event_id=target_event_id,
                            camera_id=cam_id,
                            origin_key=f"session:{session.session_id}:{cam_id}:{d_id}",
                            track_id=int(frame_cand.track_id or 1),
                            class_name=cname,
                            confidence=float(getattr(d, 'confidence', 0.85) or 0.85),
                            bbox=list(getattr(d, 'bbox', [0.0, 0.0, 1.0, 1.0])),
                            timestamp=frame_cand.timestamp
                        ))
                        cam_has_det = True

                    if not cam_has_det:
                        d_id = str(uuid4())
                        if primary_det_id is None:
                            primary_det_id = d_id
                        db_session.add(DetectionRecord(
                            id=d_id,
                            event_id=target_event_id,
                            camera_id=cam_id,
                            origin_key=f"session:{session.session_id}:{cam_id}:{d_id}",
                            track_id=int(getattr(session, 'track_id', 1) or 1),
                            class_name='container',
                            confidence=0.90,
                            bbox=[0.0, 0.0, 1.0, 1.0],
                            timestamp=frame_cand.timestamp
                        ))

                # Multi-camera completeness check: Ensure EVERY camera configured on this gate is represented
                configured_gate_cams = list(session.cameras) if getattr(session, 'cameras', None) else []
                saved_cams = {s.camera_id for s in db_session.scalars(select(Snapshot).where(Snapshot.event_id == target_event_id)).all()}
                for missing_cam in configured_gate_cams:
                    if missing_cam not in saved_cams:
                        recov_frame = None
                        c_frames = getattr(session, 'captured_frames', {}).get(missing_cam, [])
                        if c_frames:
                            def _recov_sort(cf):
                                c_a = 0.0
                                for cd in (cf.detections or []):
                                    if getattr(cd, 'class_name', '').lower() in ('container', 'cointainer', 'container_object', 'container_number', 'iso_code'):
                                        b = getattr(cd, 'bbox', None)
                                        if b and len(b) == 4:
                                            c_a = max(c_a, max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1])))
                                return (1 if c_a >= 30000.0 else 0, c_a, cf.quality_score)
                            recov_candidates = [cf for cf in c_frames if getattr(cf, 'image', None) is not None]
                            if recov_candidates:
                                recov_frame = max(recov_candidates, key=_recov_sort)

                        if not recov_frame and hasattr(snapshots, 'evidence_manager'):
                            try:
                                folder = snapshots.evidence_manager.get_existing_folder(target_event_id)
                                if folder and folder.is_dir():
                                    disk_matches = list(folder.glob(f"*{missing_cam}*frame.png")) + list(folder.glob(f"*{missing_cam}*.jpg"))
                                    disk_matches = [p for p in disk_matches if p.is_file() and 'crop' not in p.name.lower()]
                                    if disk_matches:
                                        rel_path = str(disk_matches[0]).replace('\\', '/')
                                        if 'snapshots/' in rel_path:
                                            rel_path = rel_path.split('snapshots/', 1)[1]
                                        db_session.add(Snapshot(
                                            id=str(uuid4()),
                                            event_id=target_event_id,
                                            camera_id=missing_cam,
                                            image_path=rel_path,
                                            timestamp=session.created_at
                                        ))
                                        saved_cams.add(missing_cam)
                            except Exception:
                                pass

                        if recov_frame:
                            if hasattr(snapshots, 'evidence_manager'):
                                rel_b, rel_l = snapshots.evidence_manager.save_best_frame(
                                    target_event_id, missing_cam, recov_frame.image,
                                    direction=session.direction,
                                    container_number=container_num or '',
                                    quality_score=snapshots.compute_quality(recov_frame.image)
                                )
                                r_path = rel_l
                            else:
                                r_path = snapshots.save_side_snapshot(
                                    target_event_id, missing_cam, recov_frame.image,
                                    direction=session.direction,
                                    text=container_num or '',
                                    force=True
                                )
                            db_session.add(Snapshot(
                                id=str(uuid4()),
                                event_id=target_event_id,
                                camera_id=missing_cam,
                                image_path=r_path,
                                timestamp=recov_frame.timestamp
                            ))
                            saved_cams.add(missing_cam)

                # Ensure at least one detection record exists for the primary camera
                if not primary_det_id:
                    orig_k = f"session:{session.session_id}"
                    existing_det = db_session.scalar(select(DetectionRecord).where(DetectionRecord.origin_key == orig_k))
                    if existing_det:
                        primary_det_id = existing_det.id
                    else:
                        primary_det_id = str(uuid4())
                        primary_cam = session.cameras[0] if session.cameras else 'camera-1'
                        db_session.add(DetectionRecord(
                            id=primary_det_id,
                            event_id=target_event_id,
                            camera_id=primary_cam,
                            origin_key=orig_k,
                            track_id=int(getattr(session, 'track_id', 1) or 1),
                            class_name='container',
                            confidence=max(0.85, conf),
                            bbox=[0.0, 0.0, 1.0, 1.0],
                            timestamp=session.created_at
                        ))
                if container_num:
                    existing_ocr = db_session.scalar(select(OCRResult).where(OCRResult.detection_id == primary_det_id))
                    if existing_ocr:
                        existing_ocr.raw_text = container_num
                        existing_ocr.normalized_text = container_num
                        existing_ocr.confidence = max(existing_ocr.confidence, conf)
                        existing_ocr.valid_format = is_valid_format
                        existing_ocr.valid_check_digit = is_valid_iso_6346(container_num)
                        existing_ocr.validation_status = 'VALID' if is_confirmed else 'INVALID_CHECK_DIGIT'
                    else:
                        db_session.add(OCRResult(
                            id=str(uuid4()),
                            detection_id=primary_det_id,
                            raw_text=container_num,
                            normalized_text=container_num,
                            confidence=conf,
                            valid_format=is_valid_format,
                            valid_check_digit=is_valid_iso_6346(container_num),
                            validation_status='VALID' if is_confirmed else 'INVALID_CHECK_DIGIT'
                        ))

                db_session.add(SystemLog(
                    id=str(uuid4()),
                    event_id=target_event_id,
                    level='INFO',
                    event_name='multi_camera_passage_finalized',
                    context={
                        'session_id': session.session_id,
                        'gate_id': session.gate_id,
                        'container_number': container_num,
                        'cameras_captured': list(best_frames.keys()),
                        'status': existing.status if existing else status,
                        'merged_from_session_event_id': session.event_id if session.event_id != target_event_id else None
                    }
                ))

                if container_num and is_valid_iso_6346(container_num):
                    recent_lane_duplicates = db_session.scalars(select(GateEvent).where(
                        GateEvent.gate_id == session.gate_id,
                        GateEvent.id != target_event_id,
                        GateEvent.status != 'DUPLICATE',
                        GateEvent.cloud_synced == False,
                        GateEvent.timestamp >= session.created_at - delta,
                        GateEvent.timestamp <= session.created_at + delta,
                    )).all()
                    for o_draft in recent_lane_duplicates:
                        # Never absorb distinct physical containers or front/rear slots of a twin container passage
                        if session.container_slot in ('CONTAINER_2', 'CONTAINER_3') or getattr(o_draft, 'is_twin', False):
                            continue
                        d_cntr = o_draft.container_number or ''
                        if not d_cntr or is_distinct_container(container_num, d_cntr):
                            continue
                        time_gap = abs(datetime_diff_seconds(o_draft.timestamp, session.created_at))
                        d_digits = ''.join(c for c in d_cntr if c.isdigit())
                        c_digits = ''.join(c for c in container_num if c.isdigit())
                        same_serial = bool(len(d_digits) >= 6 and len(c_digits) >= 6 and d_digits[:6] == c_digits[:6])
                        # Strictly require: draft must not be a distinct container
                        is_match = not is_distinct_container(container_num, d_cntr) or same_serial
                        if is_match:
                            o_draft.status = 'DUPLICATE'
                            o_draft.cloud_delivery_state = 'DUPLICATE'
                            o_draft.cloud_synced = True
                            dup_snaps = db_session.scalars(select(Snapshot).where(Snapshot.event_id == o_draft.id)).all()
                            for dsnap in dup_snaps:
                                if time_gap <= 25.0:
                                    dsnap.event_id = target_event_id
                            db_session.execute(
                                update(DetectionRecord).where(DetectionRecord.event_id == o_draft.id).values(event_id=target_event_id)
                            )

            if snapshots:
                ev_data = self.event(target_event_id)
                if ev_data:
                    try:
                        snapshots.save_event_json(target_event_id, ev_data)
                    except OSError:
                        # JSON is derived; never delete committed proof images
                        # when this optional export fails after the transaction.
                        pass

            return target_event_id
        except Exception:
            for path in created_paths:
                try:
                    snapshots.remove(path)
                except Exception:
                    pass
            raise

    def sync_cameras(self, cameras):
        with self.db.sessions.begin() as session:
            for camera in cameras:
                current = session.get(Camera, camera.id)
                if current is None:
                    current = Camera(id=camera.id)
                    session.add(current)
                current.name = camera.name
                current.gate_id = camera.gate_id
                current.source_env = camera.source_env
                current.enabled = camera.enabled
                current.configuration = camera.model_dump(mode='json')

    def cameras(self):
        with self.db.sessions() as session:
            rows = session.scalars(select(Camera)).all()
            from app.config.settings import CameraConfig
            result = []
            for r in rows:
                if r.configuration:
                    try:
                        result.append(CameraConfig.model_validate(r.configuration))
                        continue
                    except Exception:
                        pass
                result.append(CameraConfig(
                    id=r.id, name=r.name, gate_id=r.gate_id,
                    source_env=r.source_env, enabled=bool(r.enabled)
                ))
            return result

    def save_observation(self, obs: Observation, snapshots, dedup_seconds: float,
                         additional_frames: dict | None = None, ongoing_event_id=None,
                         same_container_window_seconds: float | None = None):
        """One writer per service; DB uniqueness also protects retried track writes."""
        if obs.ocr and not is_valid_iso_6346(obs.ocr.normalized_text):
            from app.ocr.validator import recover_visual_confusion
            raw_t = getattr(obs.ocr, 'raw_text', '') or ''
            norm_t = getattr(obs.ocr, 'normalized_text', '') or ''
            rep = recover_visual_confusion(raw_t) or recover_visual_confusion(norm_t)
            if rep and is_valid_iso_6346(rep):
                obs = replace(obs, confirmed=True, ocr=replace(obs.ocr, normalized_text=rep, valid_check_digit=True, valid_format=True, validation_status='VALID'))
            else:
                obs = replace(obs, confirmed=False, ocr=replace(obs.ocr, valid_check_digit=False))
        created_paths = []
        try:
            with self._write_lock, self.db.sessions.begin() as session:
                prior = session.scalar(select(DetectionRecord).where(DetectionRecord.origin_key == obs.origin_key))
                if prior:
                    return prior.event_id, False
                number = obs.ocr.normalized_text if (obs.confirmed or getattr(obs.ocr, 'valid_check_digit', False)) else None
                delta = timedelta(seconds=dedup_seconds)
                existing = None

                direction_match = (
                    (GateEvent.event_type == obs.direction) | (GateEvent.event_type == 'UNKNOWN')
                    if obs.direction != 'UNKNOWN'
                    else True
                )

                if number:
                    existing = session.scalar(select(GateEvent).where(
                        GateEvent.gate_id == obs.gate_id,
                        GateEvent.container_number == number,
                        direction_match,
                        GateEvent.timestamp >= obs.detection.frame_timestamp - delta,
                        GateEvent.timestamp <= obs.detection.frame_timestamp + delta,
                    ).order_by(GateEvent.timestamp.desc()))
                    # Tolerant suffix / serial matching on same gate: if 6 serial digits match (e.g. AIPU5077669 vs TIIU5077669, or TCNU7922652 vs TONU7922656)
                    if not existing and len(number) == 11 and number[4:].isdigit():
                        suffix = number[4:]
                        num_serial = number[4:10]
                        candidates = session.scalars(select(GateEvent).where(
                            GateEvent.gate_id == obs.gate_id,
                            direction_match,
                            GateEvent.timestamp >= obs.detection.frame_timestamp - delta,
                            GateEvent.timestamp <= obs.detection.frame_timestamp + delta,
                        ).order_by(GateEvent.timestamp.desc())).all()
                        for cand in candidates:
                            c1 = cand.container_number or ''
                            if len(c1) == 11 and c1[4:].isdigit():
                                if c1[4:] == suffix or not is_distinct_container(number, c1):
                                    existing = cand
                                    break
                    # Same container window recovery:
                    # If the same validated container is seen on the same lane in the same direction
                    # within same_container_window_seconds, bind to the existing event instead of creating a second visit!
                    dwell_window = float(same_container_window_seconds or 0.0)
                    if not existing and is_valid_iso_6346(number) and dwell_window > dedup_seconds:
                        long_delta = timedelta(seconds=dwell_window)
                        existing = session.scalar(select(GateEvent).where(
                            GateEvent.gate_id == obs.gate_id,
                            GateEvent.container_number == number,
                            direction_match,
                            GateEvent.status.in_(['CONFIRMED', 'NEEDS_REVIEW']),
                            func.coalesce(GateEvent.cloud_delivery_state, 'PENDING') != 'DUPLICATE',
                            GateEvent.timestamp >= obs.detection.frame_timestamp - long_delta,
                            GateEvent.timestamp <= obs.detection.frame_timestamp + long_delta,
                        ).order_by(GateEvent.timestamp.asc()))
                        if not existing and len(number) == 11 and number[4:].isdigit():
                            suffix = number[4:]
                            num_serial = number[4:10]
                            candidates = session.scalars(select(GateEvent).where(
                                GateEvent.gate_id == obs.gate_id,
                                direction_match,
                                GateEvent.status.in_(['CONFIRMED', 'NEEDS_REVIEW']),
                                GateEvent.timestamp >= obs.detection.frame_timestamp - long_delta,
                                GateEvent.timestamp <= obs.detection.frame_timestamp + delta,
                            ).order_by(GateEvent.timestamp.asc())).all()
                            for cand in candidates:
                                c1 = cand.container_number or ''
                                if len(c1) == 11 and c1[4:].isdigit():
                                    if c1[4:] == suffix or not is_distinct_container(number, c1):
                                        existing = cand
                                        break

                    # Visual and capture-timestamp deduplication:
                    # When OCR produces different strings for the same container (e.g. MSMU5388338 vs MSMU5386335),
                    # compare recent candidate events on the same lane within delta for matching scene images,
                    # capture timestamps, and fuzzy character overlap.
                    if not existing:
                        recent_candidates = session.scalars(select(GateEvent).where(
                            GateEvent.gate_id == obs.gate_id,
                            direction_match,
                            GateEvent.status.in_(['CONFIRMED', 'NEEDS_REVIEW']),
                            GateEvent.timestamp >= obs.detection.frame_timestamp - delta,
                            GateEvent.timestamp <= obs.detection.frame_timestamp + delta,
                        ).order_by(GateEvent.timestamp.desc())).all()

                        for cand in recent_candidates:
                            time_diff = datetime_diff_seconds(cand.timestamp, obs.detection.frame_timestamp)
                            c_num = cand.container_number or ''
                            eff_num = number or (obs.ocr.normalized_text if obs.ocr else None)
                            ocr_sim = ocr_similarity_score(eff_num, c_num)
                            match_found = False

                            # Distinct verified container numbers must NEVER be merged as duplicates by static camera background similarity.
                            if number and c_num and number != c_num:
                                is_cand_bic = bool(c_num and c_num[:4] in KNOWN_BIC_PREFIXES)
                                is_num_bic = bool(number and number[:4] in KNOWN_BIC_PREFIXES)
                                if is_cand_bic != is_num_bic and time_diff <= 35.0:
                                    match_found = True
                                elif is_distinct_container(number, c_num):
                                    continue  # Distinct physical containers! NEVER merge!

                            # 1. Matching serial digits (e.g. AXU1960888 vs AXIU1960888: both have 1960888)
                            if eff_num and c_num:
                                num_digits = ''.join(c for c in eff_num if c.isdigit())
                                cand_digits = ''.join(c for c in c_num if c.isdigit())
                                if len(num_digits) >= 5 and len(cand_digits) >= 5:
                                    if num_digits[:6] == cand_digits[:6] or num_digits[-6:] == cand_digits[-6:] or (len(num_digits) >= 6 and num_digits[:6] in cand_digits):
                                        match_found = True

                            if number and c_num and number != c_num:
                                num_digits = ''.join(c for c in number if c.isdigit())
                                cand_digits = ''.join(c for c in c_num if c.isdigit())
                                digits_match = bool(len(num_digits) >= 5 and len(cand_digits) >= 5 and (num_digits[:6] == cand_digits[:6] or num_digits[-6:] == cand_digits[-6:] or (len(num_digits) >= 6 and num_digits[:6] in cand_digits)))
                                if not (ocr_sim >= 0.50 or digits_match or not is_distinct_container(number, c_num)):
                                    continue  # Distinct physical containers! NEVER merge!

                            slot_pos = getattr(obs, 'slot_position', 'CONTAINER_1') or 'CONTAINER_1'
                            if slot_pos in ('CONTAINER_2', 'CONTAINER_3') and cand.container_number:
                                # Container 2 must never be merged into Container 1's confirmed event
                                continue
                            if slot_pos in ('CONTAINER_2', 'CONTAINER_3'):
                                cand_has_other_track = session.scalar(select(DetectionRecord.id).where(
                                    DetectionRecord.event_id == cand.id,
                                    DetectionRecord.camera_id == obs.detection.camera_id,
                                    DetectionRecord.track_id != obs.track_id
                                ).limit(1))
                                if cand_has_other_track:
                                    continue

                            # 2. Compare snapshots across matching camera or companion images
                            if not match_found and snapshots and hasattr(snapshots, 'path') and getattr(obs, 'image', None) is not None:
                                cam_id = obs.detection.camera_id
                                cand_img_path = None
                                try:
                                    p = snapshots.path(f"{cand.id}/{cam_id}.jpg")
                                    if p.is_file():
                                        cand_img_path = p
                                except Exception:
                                    pass
                                if not cand_img_path:
                                    snap_rec = session.scalar(select(Snapshot).where(
                                        Snapshot.event_id == cand.id,
                                        Snapshot.camera_id == cam_id
                                    ).order_by(Snapshot.timestamp.desc()))
                                    if snap_rec and snap_rec.image_path:
                                        try:
                                            p = snapshots.path(snap_rec.image_path)
                                            if p.is_file():
                                                cand_img_path = p
                                        except Exception:
                                            pass

                                if cand_img_path:
                                    sim = SnapshotManager.compute_similarity(obs.image, cand_img_path)
                                    if cand.container_number and cand.status == 'CONFIRMED':
                                        if time_diff <= 8.0 and sim >= 0.88:
                                            match_found = True
                                    elif sim >= 0.85 or (time_diff <= 8.0 and sim >= 0.78):
                                        match_found = True

                            # 3. Check OCR fuzzy overlap + short timestamp gap
                            if not match_found and time_diff <= 35.0:
                                if ocr_sim >= 0.50:
                                    match_found = True

                            # 4. Short-window same-lane fusion for unconfirmed/partial reads
                            if not match_found and time_diff <= 8.0:
                                same_track = False
                                if getattr(obs, 'track_id', None) is not None:
                                    same_track = bool(session.scalar(select(DetectionRecord.id).where(
                                        DetectionRecord.event_id == cand.id,
                                        DetectionRecord.camera_id == obs.detection.camera_id,
                                        DetectionRecord.track_id == obs.track_id
                                    ).limit(1)))
                                if same_track or ocr_sim >= 0.45 or (not number and time_diff <= 3.0) or (cand.status == 'NEEDS_REVIEW' and not cand.container_number and time_diff <= 25.0):
                                    match_found = True

                            if match_found:
                                existing = cand
                                break

                    if existing:
                        if not existing.container_number:
                            existing.container_number = number
                            existing.iso_code_1 = getattr(obs.ocr, 'size_type', None)
                        if obs.confirmed:
                            existing.status = 'CONFIRMED'
                        if existing.event_type == 'UNKNOWN' and obs.direction != 'UNKNOWN':
                            existing.event_type = obs.direction
                else:
                    raw_text = (getattr(obs.ocr, 'raw_text', '') or getattr(obs.ocr, 'normalized_text', '') or '').strip().upper()
                    m_pref = re.search(r'[A-Z]{4}', raw_text)
                    raw_pref = m_pref.group(0) if m_pref else None

                    all_candidates = session.scalars(select(GateEvent).where(
                        GateEvent.gate_id == obs.gate_id,
                        direction_match,
                        GateEvent.status != 'DUPLICATE',
                        func.coalesce(GateEvent.cloud_delivery_state, 'PENDING') != 'DUPLICATE',
                        GateEvent.timestamp >= obs.detection.frame_timestamp - delta,
                        GateEvent.timestamp <= obs.detection.frame_timestamp + delta,
                    )).all()

                    valid_candidates = []
                    for cand in all_candidates:
                        time_gap = abs(datetime_diff_seconds(cand.timestamp, obs.detection.frame_timestamp))
                        # 1. Reject forward time jump: a frame cannot belong to a container that arrives > 3.0s in the future
                        if cand.timestamp > obs.detection.frame_timestamp:
                            forward_gap = datetime_diff_seconds(cand.timestamp, obs.detection.frame_timestamp)
                            if forward_gap > 3.0 and cand.container_number:
                                continue

                        # 2. Reject prefix conflict: if raw frame has a 4-letter container prefix that completely conflicts with confirmed container
                        c_num = cand.container_number or ''
                        if raw_pref and c_num and len(c_num) >= 4:
                            cand_pref = c_num[:4]
                            is_raw_container = bool(raw_pref in KNOWN_BIC_PREFIXES or (len(raw_pref) == 4 and raw_pref.endswith(('U', 'J', 'Z'))))
                            if is_raw_container:
                                owner_matching = sum(1 for a, b in zip(raw_pref[:3], cand_pref[:3]) if a == b)
                                if owner_matching == 0:
                                    continue

                        # 3. If candidate already has confirmed container, do not associate if time_gap > 20.0s
                        if cand.status == 'CONFIRMED' and time_gap > 20.0:
                            continue

                        valid_candidates.append((time_gap, cand))

                    if valid_candidates:
                        valid_candidates.sort(key=lambda x: x[0])  # Minimum time gap!
                        existing = valid_candidates[0][1]
                    else:
                        existing = None

                    if not existing and obs.origin_key.startswith('dwell:') and snapshots and getattr(obs, 'image', None) is not None:
                        long_delta = timedelta(seconds=max(float(same_container_window_seconds or 0), 600.0))
                        unconfirmed_candidates = session.scalars(select(GateEvent).where(
                            GateEvent.gate_id == obs.gate_id,
                            GateEvent.container_number.is_(None),
                            direction_match,
                            GateEvent.status == 'NEEDS_REVIEW',
                            GateEvent.timestamp >= obs.detection.frame_timestamp - long_delta,
                            GateEvent.timestamp <= obs.detection.frame_timestamp,
                        ).order_by(GateEvent.timestamp.desc())).all()
                        for cand in unconfirmed_candidates:
                            cam_id = obs.detection.camera_id
                            cand_img_path = None
                            try:
                                p = snapshots.path(f"{cand.id}/{cam_id}.jpg")
                                if p.is_file():
                                    cand_img_path = p
                            except Exception:
                                pass
                            if not cand_img_path:
                                snap_rec = session.scalar(select(Snapshot).where(
                                    Snapshot.event_id == cand.id,
                                    Snapshot.camera_id == cam_id
                                ).order_by(Snapshot.timestamp.desc()))
                                if snap_rec and snap_rec.image_path:
                                    try:
                                        p = snapshots.path(snap_rec.image_path)
                                        if p.is_file():
                                            cand_img_path = p
                                    except Exception:
                                        pass
                            if cand_img_path:
                                sim = SnapshotManager.compute_similarity(obs.image, cand_img_path)
                                if sim >= 0.88:
                                    existing = cand
                                    break
                    if existing and existing.event_type == 'UNKNOWN' and obs.direction != 'UNKNOWN':
                        existing.event_type = obs.direction
                is_second_slot = getattr(obs, 'slot_position', 'CONTAINER_1') in ('REAR', 'CONTAINER_2')
                bound_to_active_passage = False

                def _can_bind_active_passage(active_ev) -> bool:
                    """Passage-First Lock: an unfinalized active passage on the same gate owns ALL
                    camera reads/snapshots for that physical container (even if one camera misreads OCR),
                    unless this is a genuine high-confidence twin 20ft container."""
                    if not active_ev or active_ev.gate_id != obs.gate_id:
                        return False
                    is_fin = bool(session.scalar(select(SystemLog.id).where(
                        SystemLog.event_id == active_ev.id,
                        SystemLog.event_name == 'multi_camera_passage_finalized'
                    )))
                    active_dt = abs(datetime_diff_seconds(active_ev.timestamp, obs.detection.frame_timestamp))
                    obs_c = float(getattr(obs.ocr, 'confidence', 0.0) or 0.0)
                    obs_st = getattr(obs.ocr, 'size_type', None)
                    ex_20ft = bool(
                        (active_ev.iso_code_1 and str(active_ev.iso_code_1).upper().startswith('2'))
                        or (obs_st and str(obs_st).upper().startswith('2'))
                    )
                    is_twin_20 = bool(
                        ex_20ft
                        and number and active_ev.container_number
                        and is_valid_iso_6346(number) and is_valid_iso_6346(active_ev.container_number)
                        and number[:4] in KNOWN_BIC_PREFIXES and active_ev.container_number[:4] in KNOWN_BIC_PREFIXES
                        and is_distinct_container(active_ev.container_number, number)
                        and obs_c >= 0.85
                    )
                    if not is_fin and not is_twin_20 and active_dt <= 45.0:
                        return True
                    act_num = active_ev.container_number or ''
                    raw_t = (getattr(obs.ocr, 'raw_text', '') or '').strip().upper()
                    m_raw_pref = re.search(r'[A-Z]{4}', raw_t)
                    r_pref = m_raw_pref.group(0) if m_raw_pref else None
                    is_r_container = bool(r_pref in KNOWN_BIC_PREFIXES or (r_pref and len(r_pref) == 4 and r_pref.endswith(('U', 'J', 'Z'))))
                    pref_conflict = bool(r_pref and act_num and len(act_num) >= 4 and is_r_container and sum(1 for a, b in zip(r_pref[:3], act_num[:3]) if a == b) == 0)
                    if not is_second_slot and (is_distinct_container(active_ev.container_number, number) or pref_conflict):
                        return False
                    return True

                if not existing and getattr(obs, 'event_id', None):
                    active = session.get(GateEvent, obs.event_id)
                    if _can_bind_active_passage(active):
                        existing = active
                        bound_to_active_passage = True

                if ongoing_event_id and not existing:
                    active = session.get(GateEvent, ongoing_event_id)
                    if _can_bind_active_passage(active):
                        existing = active
                        bound_to_active_passage = True

                if not existing and number and len(number) == 11 and not is_second_slot:
                    obs_conf_lookup = float(getattr(obs.ocr, 'confidence', 0.0) or 0.0)
                    if obs_conf_lookup < 0.85:
                        obs_is_20ft = bool(getattr(obs.ocr, 'size_type', None) and str(obs.ocr.size_type).upper().startswith('2'))
                        cand_same_pref = session.scalar(select(GateEvent).where(
                            GateEvent.gate_id == obs.gate_id,
                            GateEvent.status != 'DUPLICATE',
                            GateEvent.container_number.like(f'{number[:4]}%'),
                            GateEvent.timestamp >= obs.detection.frame_timestamp - timedelta(seconds=5),
                            GateEvent.timestamp <= obs.detection.frame_timestamp + timedelta(seconds=5),
                        ).order_by(GateEvent.timestamp.desc()))
                        if cand_same_pref and not (
                            obs_is_20ft and cand_same_pref.iso_code_1 and str(cand_same_pref.iso_code_1).upper().startswith('2')
                        ):
                            existing = cand_same_pref

                if obs.origin_key.startswith('dwell:') and existing:
                    time_diff = datetime_diff_seconds(existing.timestamp, obs.detection.frame_timestamp)
                    num_digits = ''.join(c for c in (number or '') if c.isdigit())
                    ex_digits = ''.join(c for c in (existing.container_number or '') if c.isdigit())
                    digits_match = bool(num_digits and ex_digits and (
                        (len(num_digits) >= 6 and len(ex_digits) >= 6 and num_digits[:6] == ex_digits[:6]) or
                        num_digits[-5:] == ex_digits[-5:] or
                        num_digits in ex_digits
                    ))

                    # Check whether this observation belongs to the exact same continuous dwell occupancy session (zone never cleared)
                    dwell_parts = obs.origin_key.split(':')
                    same_dwell_session = False
                    if len(dwell_parts) >= 3:
                        dwell_session_prefix = ':'.join(dwell_parts[:3]) + ':%'
                        same_dwell_session = bool(session.scalar(select(DetectionRecord.id).where(
                            DetectionRecord.event_id == existing.id,
                            DetectionRecord.origin_key.like(dwell_session_prefix)
                        ).limit(1)))

                    # Same container identity (identical string OR recognized OCR character confusion)
                    is_same_container_identity = bool(
                        number and existing.container_number and
                        (number == existing.container_number or not is_distinct_container(existing.container_number, number))
                    )

                    # Same-owner-prefix rapid OCR misread within 5s (< 85% conf, non-twin 20ft)
                    obs_conf_early = float(getattr(obs.ocr, 'confidence', 0.0) or 0.0)
                    same_owner_prefix_rapid_early = bool(
                        number and existing.container_number
                        and len(number) == 11 and len(existing.container_number) == 11
                        and number[:4] == existing.container_number[:4]
                        and number != existing.container_number
                        and time_diff <= 5.0
                        and obs_conf_early < 0.85
                        and not (
                            (existing.iso_code_1 and str(existing.iso_code_1).upper().startswith('2'))
                            and (getattr(obs.ocr, 'size_type', None) and str(obs.ocr.size_type).upper().startswith('2'))
                        )
                    )

                    same_dwell_window = max(float(same_container_window_seconds or 0), 300.0)
                    is_same_container = bool(
                        bound_to_active_passage or
                        (same_dwell_session and is_same_container_identity and time_diff <= same_dwell_window) or
                        same_owner_prefix_rapid_early or
                        (time_diff <= max(dedup_seconds, 35.0) and (
                            (number and number == existing.container_number) or
                            digits_match or
                            is_same_container_identity or
                            (number and existing.container_number and ocr_similarity_score(number, existing.container_number) >= 0.55)
                        ))
                    )
                    if not is_same_container:
                        # Only separate as a new cleared passage if there is a distinct valid container number
                        # or the time window has genuinely elapsed. Intermediate/unconfirmed frames where
                        # number is None or unconfirmed must fuse into existing rather than spawning ghost duplicates.
                        is_distinct_read = bool(
                            number and existing.container_number and
                            number != existing.container_number and
                            is_distinct_container(existing.container_number, number)
                        )
                        split_threshold = same_dwell_window if same_dwell_session else max(dedup_seconds, 35.0)
                        if is_distinct_read and not is_second_slot:
                            existing = None
                            was_cleared_passage = True
                        elif time_diff > split_threshold:
                            is_same_stationary_scene = False
                            if not number and not existing.container_number and snapshots and getattr(obs, 'image', None) is not None:
                                try:
                                    cam_id = obs.detection.camera_id
                                    p = snapshots.path(f"{existing.id}/{cam_id}.jpg")
                                    if p.is_file() and SnapshotManager.compute_similarity(obs.image, p) >= 0.88:
                                        is_same_stationary_scene = True
                                except Exception:
                                    pass
                            if not is_same_stationary_scene:
                                prior_view = session.scalar(select(DetectionRecord.id).where(
                                    DetectionRecord.event_id == existing.id,
                                    DetectionRecord.camera_id == obs.detection.camera_id,
                                    DetectionRecord.origin_key.like('dwell:%'),
                                    DetectionRecord.origin_key != obs.origin_key))
                                if prior_view and not same_dwell_session:
                                    existing = None  # New cleared passage, not time-window fusion.
                                    was_cleared_passage = True

                if (existing and number and existing.container_number and
                        number != existing.container_number):
                    ex_obs_dt = abs(datetime_diff_seconds(existing.timestamp, obs.detection.frame_timestamp))
                    obs_conf_chk = float(getattr(obs.ocr, 'confidence', 0.0) or 0.0)
                    same_owner_prefix_rapid = (
                        len(number) == 11 and len(existing.container_number) == 11
                        and number[:4] == existing.container_number[:4]
                        and ex_obs_dt <= 5.0
                        and obs_conf_chk < 0.85
                        and not (
                            (existing.iso_code_1 and str(existing.iso_code_1).upper().startswith('2'))
                            and (getattr(obs.ocr, 'size_type', None) and str(obs.ocr.size_type).upper().startswith('2'))
                        )
                    )
                    if not is_second_slot and not bound_to_active_passage and not same_owner_prefix_rapid and is_distinct_container(existing.container_number, number):
                        # Genuine distinct identities on different containers!
                        # NEVER merge into existing, and NEVER attach snapshots across different containers!
                        existing = None
                    else:
                        # Check if this is an OCR variation on the same container (fuzzy match, same owner prefix within 5s, active passage, or higher confidence read)
                        ocr_sim = ocr_similarity_score(number, existing.container_number)
                        num_digits = ''.join(c for c in number if c.isdigit())
                        ex_digits = ''.join(c for c in existing.container_number if c.isdigit())
                        digits_overlap = bool(num_digits and ex_digits and (
                            (len(num_digits) >= 6 and len(ex_digits) >= 6 and num_digits[:6] == ex_digits[:6]) or
                            num_digits[-6:] == ex_digits[-6:] or 
                            num_digits in ex_digits or 
                            difflib.SequenceMatcher(None, num_digits, ex_digits).ratio() >= 0.50
                        ))
                        obs_conf = getattr(obs.ocr, 'confidence', 0.0) or 0.0
                        prior_best_conf = session.scalar(
                            select(func.max(OCRResult.confidence))
                            .join(DetectionRecord, OCRResult.detection_id == DetectionRecord.id)
                            .where(DetectionRecord.event_id == existing.id, OCRResult.valid_check_digit == True)
                        ) or 0.0

                        if ocr_sim >= 0.45 or digits_overlap or same_owner_prefix_rapid or bound_to_active_passage:
                            # Same physical container, OCR read improved or varied!
                            ex_is_valid = bool(existing.container_number and is_valid_iso_6346(existing.container_number))
                            obs_is_valid = bool(number and is_valid_iso_6346(number))
                            ex_pref_known = bool(existing.container_number and existing.container_number[:4] in KNOWN_BIC_PREFIXES)
                            obs_pref_known = bool(number and number[:4] in KNOWN_BIC_PREFIXES)
                            if not ex_is_valid and obs_is_valid:
                                existing.container_number = number
                                if obs.confirmed and obs_conf >= 0.75:
                                    existing.status = 'CONFIRMED'
                            elif obs_is_valid and obs_pref_known and not ex_pref_known:
                                # Upgrade unverified prefix to registered BIC operator prefix!
                                existing.container_number = number
                                if obs.confirmed and obs_conf >= 0.75:
                                    existing.status = 'CONFIRMED'
                            elif obs_is_valid and (not ex_is_valid or obs_conf > prior_best_conf):
                                # Upgrade to higher-confidence verified read (e.g. 99% close-up over 77% distant read)
                                existing.container_number = number
                                if obs.confirmed and obs_conf >= 0.75:
                                    existing.status = 'CONFIRMED'
                            else:
                                number = existing.container_number or number
                        else:
                            # Genuine distinct identities on different containers
                            if not is_second_slot:
                                existing = None

                raw_size_type = getattr(obs.ocr, 'size_type', None)
                from app.ocr.validator import is_valid_iso_size_code
                size_type = raw_size_type if is_valid_iso_size_code(raw_size_type) else None
                created = existing is None
                event_id = existing.id if existing else (getattr(obs, 'event_id', None) or str(uuid4()))
                if created and session.get(GateEvent, event_id):
                    existing_in_db = session.get(GateEvent, event_id)
                    time_diff = datetime_diff_seconds(existing_in_db.timestamp, obs.detection.frame_timestamp)
                    dwell_win = float(same_container_window_seconds or 300.0)
                    is_finalized_prior = bool(session.scalar(select(SystemLog.id).where(
                        SystemLog.event_id == existing_in_db.id,
                        SystemLog.event_name == 'multi_camera_passage_finalized'
                    )))
                    # Detect genuine twin 20ft containers on the same trailer (e.g. HMMU2218666 @ 96% + TLLU8215439 @ 97%, both 22G1):
                    # Both must be high-confidence (>=0.85), valid ISO 6346, known BIC prefixes, distinct identities, and 20ft ISO.
                    obs_conf_val = float(getattr(obs.ocr, 'confidence', 0.0) or 0.0)
                    ex_is_20ft = bool(
                        (existing_in_db.iso_code_1 and str(existing_in_db.iso_code_1).upper().startswith('2'))
                        or (size_type and str(size_type).upper().startswith('2'))
                    )
                    is_genuine_twin_20ft = bool(
                        ex_is_20ft
                        and number and existing_in_db.container_number
                        and is_valid_iso_6346(number) and is_valid_iso_6346(existing_in_db.container_number)
                        and number[:4] in KNOWN_BIC_PREFIXES and existing_in_db.container_number[:4] in KNOWN_BIC_PREFIXES
                        and is_distinct_container(existing_in_db.container_number, number)
                        and obs_conf_val >= 0.85
                    )
                    # If this observation explicitly carries the SAME active passage event_id within the same transit
                    # (not a finalized prior passage, and NOT a genuine high-confidence twin 20ft container),
                    # keep it on the same event so CharacterConsensus resolves ONE winner!
                    same_active_transit = (
                        not is_finalized_prior
                        and not is_genuine_twin_20ft
                        and existing_in_db.gate_id == obs.gate_id
                        and time_diff <= 45.0
                    )
                    if not same_active_transit and (is_distinct_container(existing_in_db.container_number, number) or time_diff > max(dwell_win, 300.0)):
                        event_id = str(uuid4())
                        existing = None
                    else:
                        existing = existing_in_db
                        created = False
                        event_id = existing.id
                if created:
                    if not number and not obs.confirmed:
                        cname = getattr(obs.detection, 'class_name', '')
                        bw = (obs.detection.bbox[2] - obs.detection.bbox[0]) if len(getattr(obs.detection, 'bbox', [])) == 4 else 0
                        bh = (obs.detection.bbox[3] - obs.detection.bbox[1]) if len(getattr(obs.detection, 'bbox', [])) == 4 else 0
                        if cname not in ('container', 'container_object') or bw < 60.0 or bh < 50.0:
                            return event_id, False
                    init_conf = float(getattr(obs.ocr, 'confidence', 0.0) or 0.0)
                    # Inside an active passage session (obs.event_id set), require >= 0.85 to confirm on frame #1;
                    # otherwise stay NEEDS_REVIEW until a 2nd agreeing read confirms it (or session close >= 0.82).
                    init_min_conf = 0.85 if getattr(obs, 'event_id', None) else 0.75
                    init_confirmed = bool(obs.confirmed and number and is_valid_iso_6346(number) and init_conf >= init_min_conf)
                    session.add(GateEvent(
                        id=event_id, gate_id=obs.gate_id, lane_id=obs.gate_id,
                        timestamp=obs.detection.frame_timestamp,
                        container_number=number,
                        container_number_2=None,
                        iso_code_1=size_type,
                        iso_code_2=None,
                        is_twin=False,
                        event_type=obs.direction,
                        status='CONFIRMED' if init_confirmed else 'NEEDS_REVIEW',
                    ))
                    session.flush()
                else:
                    if not existing.lane_id:
                        existing.lane_id = obs.gate_id
                    existing.is_twin = False
                    existing.container_number_2 = None
                    existing.iso_code_2 = None
                    all_reads = []
                    for ocr_rec, det_cam_id in session.execute(
                        select(OCRResult, DetectionRecord.camera_id)
                        .join(DetectionRecord, OCRResult.detection_id == DetectionRecord.id)
                        .where(DetectionRecord.event_id == existing.id)
                    ).all():
                        all_reads.append(Validation(
                            raw_text=getattr(ocr_rec, 'raw_text', '') or '',
                            normalized_text=getattr(ocr_rec, 'normalized_text', '') or '',
                            confidence=float(getattr(ocr_rec, 'confidence', 0.0) or 0.0),
                            valid_format=bool(getattr(ocr_rec, 'valid_format', False)),
                            valid_check_digit=bool(getattr(ocr_rec, 'valid_check_digit', False)),
                            validation_status=getattr(ocr_rec, 'validation_status', '') or '',
                            size_type=getattr(ocr_rec, 'size_type', None),
                            camera_id=det_cam_id,
                        ))
                    if obs.ocr:
                        from dataclasses import replace as _dc_replace
                        obs_cam_id = getattr(obs.ocr, 'camera_id', None) or getattr(obs.detection, 'camera_id', None)
                        all_reads.append(_dc_replace(obs.ocr, camera_id=obs_cam_id) if isinstance(obs.ocr, Validation) else obs.ocr)

                    consensus_val = CharacterConsensus.resolve(all_reads)
                    if consensus_val and getattr(consensus_val, 'validation_status', '') == 'AMBIGUOUS':
                        # Cross-camera OCR conflict: NEVER confirm a contested container number
                        # (prevents false out-gate siren alarms!). Route to NEEDS_REVIEW for operator check.
                        existing.status = 'NEEDS_REVIEW'
                    elif consensus_val and consensus_val.normalized_text and consensus_val.valid_check_digit and is_valid_iso_6346(consensus_val.normalized_text):
                        win_txt = consensus_val.normalized_text
                        win_votes = sum(1 for r in all_reads if r.valid_check_digit and r.normalized_text == win_txt)
                        win_max_conf = max((float(r.confidence or 0.0) for r in all_reads if r.valid_check_digit and r.normalized_text == win_txt), default=float(consensus_val.confidence or 0.0))
                        existing.container_number = win_txt
                        if win_votes >= 2 or win_max_conf >= 0.75:
                            existing.status = 'CONFIRMED'
                        if consensus_val.size_type and is_valid_iso_size_code(consensus_val.size_type):
                            existing.iso_code_1 = consensus_val.size_type
                    else:
                        prior_best_conf = session.scalar(
                            select(func.max(OCRResult.confidence))
                            .join(DetectionRecord, OCRResult.detection_id == DetectionRecord.id)
                            .where(DetectionRecord.event_id == existing.id, OCRResult.valid_check_digit == True)
                        ) or 0.0
                        obs_conf = getattr(obs.ocr, 'confidence', 0.0) or 0.0
                        is_obs_valid_iso = bool(number and is_valid_iso_6346(number))
                        if (not existing.container_number and is_obs_valid_iso) or (is_obs_valid_iso and obs_conf >= prior_best_conf) or (obs.confirmed and obs_conf >= prior_best_conf):
                            existing.container_number = number or existing.container_number
                            if is_obs_valid_iso and obs_conf >= 0.75:
                                existing.status = 'CONFIRMED'
                        if size_type and not existing.iso_code_1:
                            existing.iso_code_1 = size_type
                        elif size_type and obs_conf >= prior_best_conf:
                            existing.iso_code_1 = size_type
                    if obs.confirmed:
                        obs_conf_cur = float(getattr(obs.ocr, 'confidence', 0.0) or 0.0)
                        cur_votes = sum(1 for r in all_reads if r.valid_check_digit and r.normalized_text == (existing.container_number or number))
                        if cur_votes >= 2 or obs_conf_cur >= 0.75:
                            existing.status = 'CONFIRMED'
                detection_id = str(uuid4())
                session.add(DetectionRecord(
                    id=detection_id, event_id=event_id, camera_id=obs.detection.camera_id,
                    origin_key=obs.origin_key, track_id=obs.track_id,
                    class_name=obs.detection.class_name, confidence=obs.detection.confidence,
                    bbox=list(obs.detection.bbox), timestamp=obs.detection.frame_timestamp,
                ))
                ocr_data = {k: v for k, v in asdict(obs.ocr).items() if k not in ('size_type', 'camera_id')}
                session.add(OCRResult(id=str(uuid4()), detection_id=detection_id, **ocr_data))

                # Also save any concurrent detections on this frame (such as Feet!)
                if getattr(obs, 'all_detections', None):
                    for extra in obs.all_detections:
                        if extra.class_name != obs.detection.class_name:
                            extra_origin = f'{obs.origin_key}:{extra.class_name}:{int(extra.bbox[0])}'
                            existing_extra = session.scalar(select(DetectionRecord).where(
                                DetectionRecord.origin_key == extra_origin
                            ))
                            if not existing_extra:
                                session.add(DetectionRecord(
                                    id=str(uuid4()), event_id=event_id, camera_id=extra.camera_id,
                                    origin_key=extra_origin, track_id=obs.track_id,
                                    class_name=extra.class_name, confidence=extra.confidence,
                                    bbox=list(extra.bbox), timestamp=extra.frame_timestamp,
                                ))


                # 1. Primary snapshot for this observation
                snapshot_id = str(uuid4())
                image_path = snapshots.save(snapshot_id, obs, event_id)
                existing_path_snap = session.scalar(select(Snapshot).where(
                    Snapshot.image_path == image_path
                ))
                if existing_path_snap:
                    if existing_path_snap.event_id == event_id:
                        existing_path_snap.timestamp = obs.detection.frame_timestamp
                else:
                    created_paths.append(image_path)
                    session.add(Snapshot(id=snapshot_id, event_id=event_id, camera_id=obs.detection.camera_id,
                                         image_path=image_path, timestamp=obs.detection.frame_timestamp))

                self._capture_provenance(session, snapshots, existing_path_snap.id if existing_path_snap else snapshot_id,
                    event_id, obs.detection.camera_id, obs.detection.frame_timestamp, image_path,
                    list(obs.all_detections or []) + [obs.detection],
                    obs.proof_container_number if obs.proof_container_number is not None else obs.ocr.normalized_text,
                    obs.source_id, obs.frame_sequence)

                # 2. Multi-camera snapshots for all other cameras covering this gate event
                if additional_frames:
                    for other_cam_id, other_img in additional_frames.items():
                        if other_cam_id == obs.detection.camera_id or other_img is None:
                            continue
                        if hasattr(other_img, 'size') and other_img.size == 0:
                            continue
                        if hasattr(other_img, 'shape') and min(other_img.shape[:2]) < 32:
                            continue
                        # If full camera frame, filter out completely blank or corrupted frames
                        if (hasattr(other_img, 'shape') and other_img.shape[0] >= 240 and other_img.shape[1] >= 320 and
                                hasattr(snapshots, 'compute_quality') and snapshots.compute_quality(other_img) < 1.5):
                            continue
                        already_saved = session.scalar(select(Snapshot).where(
                            Snapshot.event_id == event_id,
                            Snapshot.camera_id == other_cam_id
                        ))
                        # Update companion snapshot if not saved yet, OR if current observation is confirmed / high confidence
                        should_update = (
                            not already_saved or
                            obs.confirmed or
                            getattr(obs.ocr, 'confidence', 0.0) >= 0.60
                        )
                        if should_update:
                            other_snap_id = already_saved.id if already_saved else str(uuid4())
                            other_path = snapshots.save_camera_frame(
                                other_snap_id, event_id, other_cam_id, other_img,
                                direction=obs.direction,
                                text=obs.ocr.normalized_text if obs.confirmed else ''
                            )
                            existing_other_snap = session.scalar(select(Snapshot).where(
                                Snapshot.image_path == other_path
                            ))
                            if existing_other_snap:
                                if existing_other_snap.event_id == event_id:
                                    existing_other_snap.timestamp = obs.detection.frame_timestamp
                            elif already_saved:
                                if snapshots and hasattr(snapshots, 'path'):
                                    try:
                                        if snapshots.path(other_path).is_file():
                                            already_saved.image_path = other_path
                                    except Exception:
                                        pass
                                already_saved.timestamp = obs.detection.frame_timestamp
                            else:
                                created_paths.append(other_path)
                                session.add(Snapshot(
                                    id=other_snap_id, event_id=event_id, camera_id=other_cam_id,
                                    image_path=other_path, timestamp=obs.detection.frame_timestamp
                                ))
                                self._capture_provenance(session, snapshots, other_snap_id,
                                    event_id, other_cam_id, obs.detection.frame_timestamp, other_path,
                                    [],
                                    obs.proof_container_number if obs.proof_container_number is not None else obs.ocr.normalized_text,
                                    obs.source_id, obs.frame_sequence)

                session.add(SystemLog(id=str(uuid4()), event_id=event_id, level='INFO',
                                      event_name='gate_event_created' if created else 'gate_evidence_associated',
                                      context={'camera_id': obs.detection.camera_id,
                                               'message': f'Container {number} confirmed on lane {obs.gate_id}'
                                               if obs.confirmed else f'Observation for {number or "unidentified container"} saved'}))
                if not created and event_id:
                    existing_ev = session.get(GateEvent, event_id)
                    if existing_ev and existing_ev.cloud_event_id:
                        existing_ev.cloud_delivery_state = 'PUT_PENDING'
                        existing_ev.cloud_synced = False
            if event_id and snapshots:
                try:
                    ev_dict = self.event(event_id)
                    if ev_dict:
                        snapshots.save_event_json(event_id, ev_dict)
                except Exception:
                    pass
            return event_id, created
        except Exception:
            for path in created_paths:
                try:
                    snapshots.remove(path)
                except Exception:
                    pass
            raise

    def events(self, limit=50, offset=0, container=None, camera_id=None, event_type=None, status=None, start_date=None, end_date=None):
        with self.db.sessions() as session:
            query = select(GateEvent)
            # Filter out duplicate rows from UI lists
            query = query.where(
                GateEvent.status != 'DUPLICATE',
                func.coalesce(GateEvent.cloud_delivery_state, 'PENDING') != 'DUPLICATE'
            )
            if container:
                query = query.where((GateEvent.container_number == container.upper()) | (GateEvent.container_number_2 == container.upper()))
            if camera_id:
                query = query.where(GateEvent.id.in_(select(DetectionRecord.event_id).where(DetectionRecord.camera_id == camera_id)))
            if event_type:
                query = query.where(GateEvent.event_type == event_type)
            if status:
                query = query.where(GateEvent.status == status)
            if start_date:
                query = query.where(GateEvent.timestamp >= start_date)
            if end_date:
                query = query.where(GateEvent.timestamp <= end_date)
            total = session.scalar(select(func.count()).select_from(query.subquery()))
            rows = session.scalars(query.order_by(GateEvent.timestamp.desc()).limit(limit).offset(offset)).all()
            items = [serialize(r) for r in rows]
            from app.ocr.validator import parse_feet_size
            import re
            for item in items:
                has_feet = session.scalar(select(DetectionRecord.id).where(
                    DetectionRecord.event_id == item['id'],
                    func.lower(DetectionRecord.class_name) == 'feet'
                )) is not None
                ocr_texts = session.scalars(select(OCRResult.normalized_text).join(DetectionRecord).where(
                    DetectionRecord.event_id == item['id']
                )).all()
                from app.ocr.validator import extract_iso_size_code
                parsed_size = None
                size_code = None
                for text in ocr_texts:
                    iso_c, human_s = extract_iso_size_code(text)
                    if iso_c:
                        size_code = iso_c
                    if human_s:
                        parsed_size = human_s
                    if size_code and parsed_size:
                        break
                if not size_code and item.get('iso_code_1'):
                    iso_c, human_s = extract_iso_size_code(item.get('iso_code_1'))
                    size_code = iso_c or item.get('iso_code_1')
                    parsed_size = parsed_size or human_s
                if item.get('is_twin'):
                    _, s1_human = extract_iso_size_code(item.get('iso_code_1') or '')
                    _, s2_human = extract_iso_size_code(item.get('iso_code_2') or '')
                    item['container_size'] = s1_human
                    item['container_size_2'] = s2_human
                    item['size_code'] = item.get('iso_code_1')
                    item['size_code_2'] = item.get('iso_code_2')
                else:
                    item['container_size'] = parsed_size or ('FEET' if has_feet else None)
                    item['size_code'] = size_code or item.get('iso_code_1')
            return {'items': items, 'total': total, 'limit': limit, 'offset': offset}

    def event(self, event_id):
        with self.db.sessions() as session:
            row = session.get(GateEvent, event_id)
            if row is None:
                return None
            result = serialize(row)
            detections = list(session.scalars(select(DetectionRecord).where(DetectionRecord.event_id == event_id)))
            result['detections'] = [serialize(d) for d in detections]
            result['ocr_results'] = [serialize(o) for o in session.scalars(select(OCRResult).where(
                OCRResult.detection_id.in_([d.id for d in detections])))]
            snapshots_list = [serialize(s) for s in session.scalars(select(Snapshot).where(Snapshot.event_id == event_id))]
            provenance = {}
            for log in session.scalars(select(SystemLog).where(SystemLog.event_id == event_id,
                    SystemLog.event_name == 'capture_provenance')):
                context = log.context or {}
                provenance[context.get('snapshot_id')] = context
            for snapshot in snapshots_list:
                snapshot['provenance'] = provenance.get(snapshot['id'])
            # Select best primary (front) camera: Prefer front/top cameras, exclude rear cameras from primary
            best_front_cam = None
            best_front_score = -1.0

            for d in detections:
                cam_id = (d.camera_id or '').lower()
                is_rear_cam = any(k in cam_id for k in ('-3', 'rear'))
                if is_rear_cam:
                    continue  # Rear cameras must not become primary (front) camera
                d_ocr = [o for o in result['ocr_results'] if o.get('detection_id') == d.id]
                score = 0.0
                if d_ocr:
                    for o in d_ocr:
                        c = float(o.get('confidence') or 0.0)
                        if o.get('valid_check_digit'):
                            s = 100.0 + c
                        elif o.get('valid_format'):
                            s = 50.0 + c
                        else:
                            s = c
                        if s > score:
                            score = s
                else:
                    score = float(getattr(d, 'confidence', 0.0) or 0.0)
                if any(k in cam_id for k in ('-1', 'front', 'top')):
                    score += 0.05
                if score > best_front_score:
                    best_front_score = score
                    best_front_cam = d.camera_id

            # Fallbacks for primary (front) camera
            front_cams = [s['camera_id'] for s in snapshots_list if not any(k in (s.get('camera_id') or '').lower() for k in ('-3', 'rear')) and not (s.get('image_path') or '').endswith('_rear.jpg')]
            primary_cam = best_front_cam or (front_cams[0] if front_cams else (snapshots_list[0]['camera_id'] if snapshots_list else None))

            front_snap = next((s for s in snapshots_list if not (s.get('image_path') or '').endswith('_rear.jpg') and s['camera_id'] == primary_cam), None)
            if not front_snap:
                front_snap = next((s for s in snapshots_list if not (s.get('image_path') or '').endswith('_rear.jpg') and not any(k in (s.get('camera_id') or '').lower() for k in ('-3', 'rear'))), (snapshots_list[0] if snapshots_list else None))

            # Rear snapshot: prefer dedicated rear camera snapshot, then fallback to _rear.jpg
            rear_snap = next((s for s in snapshots_list if any(k in (s.get('camera_id') or '').lower() for k in ('-3', 'rear')) and not (s.get('image_path') or '').endswith('_rear.jpg')), None)
            if not rear_snap:
                rear_snap = next((s for s in snapshots_list if (s.get('image_path') or '').endswith('_rear.jpg')), None)

            # Select proof by observed identity and physical slot, never camera ID.
            def identity_proof(number, rear):
                if not number:
                    return None
                matching = {o['detection_id'] for o in result['ocr_results']
                            if o.get('normalized_text') == number}
                if not matching:
                    matching = {o['detection_id'] for o in result['ocr_results']
                                if o.get('valid_check_digit')}
                eligible = [d for d in detections if d.id in matching
                            and d.origin_key.endswith(':rear') == rear]
                if not eligible:
                    eligible = [d for d in detections if d.id in matching]
                for detection in eligible:
                    candidate = next((s for s in snapshots_list
                                      if s['camera_id'] == detection.camera_id
                                      and s['timestamp'] == serialize(detection)['timestamp']
                                      and (s['image_path'].endswith('_rear.jpg') == rear or not any(x['image_path'].endswith('_rear.jpg') for x in snapshots_list))), None)
                    if candidate:
                        return candidate
                    candidate_cam = next((s for s in snapshots_list if s['camera_id'] == detection.camera_id), None)
                    if candidate_cam:
                        return candidate_cam
                return None
            proof_front = identity_proof(result.get('container_number'), False)
            if proof_front:
                front_snap = proof_front
            proof_rear = identity_proof(result.get('container_number_2'), True) if result.get('is_twin') else None
            if proof_rear:
                rear_snap = proof_rear
            primary_cam = front_snap['camera_id'] if front_snap else None
            result['primary_camera_id'] = primary_cam
            result['primary_snapshot_id'] = front_snap['id'] if front_snap else None
            result['rear_snapshot_id'] = rear_snap['id'] if rear_snap else None

            # Primary proof snapshot must strictly be index 0 of snapshots list
            ordered_snapshots = []
            if front_snap and front_snap in snapshots_list:
                ordered_snapshots.append(front_snap)
            if rear_snap and rear_snap in snapshots_list and rear_snap not in ordered_snapshots:
                ordered_snapshots.append(rear_snap)
            for s in snapshots_list:
                if s not in ordered_snapshots:
                    ordered_snapshots.append(s)
            result['snapshots'] = ordered_snapshots

            # Top-level tracking identification
            track_ids = [d.track_id for d in detections if getattr(d, 'track_id', None) is not None]
            result['track_id'] = track_ids[0] if track_ids else None
            session_ids = [
                d.origin_key.split(':')[1]
                for d in detections
                if getattr(d, 'origin_key', '') and d.origin_key.startswith('session:') and len(d.origin_key.split(':')) > 1
            ]
            result['tracking_id'] = session_ids[0] if session_ids else (f"TRACK_{result['track_id']}" if result.get('track_id') else None)

            # Per-camera best image mapping for UI and API
            best_cam_map = {}
            for s in snapshots_list:
                cid = s.get('camera_id')
                if cid and cid not in best_cam_map:
                    best_cam_map[cid] = s
            result['best_camera_images'] = best_cam_map
            
            from app.ocr.validator import extract_iso_size_code
            container_size = None
            size_code = None
            for ocr in result['ocr_results']:
                text_to_check = f"{ocr.get('normalized_text', '')} {ocr.get('raw_text', '')}"
                iso_c, human_s = extract_iso_size_code(text_to_check)
                if iso_c:
                    size_code = iso_c
                if human_s:
                    container_size = human_s
                if size_code and container_size:
                    break
            
            if not size_code and result.get('iso_code_1'):
                iso_c, human_s = extract_iso_size_code(result.get('iso_code_1'))
                size_code = iso_c or result.get('iso_code_1')
                container_size = container_size or human_s

            if not container_size and any(d.get('class_name', '').lower() == 'feet' for d in result['detections']):
                container_size = 'FEET DETECTED'
            if result.get('is_twin'):
                _, s1_human = extract_iso_size_code(result.get('iso_code_1') or '')
                _, s2_human = extract_iso_size_code(result.get('iso_code_2') or '')
                result['container_size'] = s1_human
                result['container_size_2'] = s2_human
                result['size_code'] = result.get('iso_code_1')
                result['size_code_2'] = result.get('iso_code_2')
            else:
                result['container_size'] = container_size
                result['size_code'] = size_code or result.get('iso_code_1')
            return result

    def ocr_results(self, limit=50, offset=0):
        with self.db.sessions() as session:
            return [serialize(o) for o in session.scalars(select(OCRResult).order_by(OCRResult.timestamp.desc()).limit(limit).offset(offset))]

    def snapshot(self, snapshot_id):
        with self.db.sessions() as session:
            row = session.get(Snapshot, snapshot_id)
            return serialize(row) if row else None

    def mark_cloud_synced(self, event_id: str, cloud_event_id: str | None = None, cloud_visit_id: str | None = None):
        with self.db.sessions.begin() as session:
            ev = session.get(GateEvent, event_id)
            if ev:
                ev.cloud_synced = True
                ev.cloud_delivery_state = 'DELIVERED'
                ev.cloud_delivery_error = None
                ev.cloud_synced_at = utcnow()
                if cloud_event_id:
                    ev.cloud_event_id = str(cloud_event_id)
                if cloud_visit_id:
                    ev.cloud_visit_id = str(cloud_visit_id)

    def mark_cloud_delivery(self, event_id: str, state: str, error: str | None = None):
        valid_states = (
            'PENDING', 'OFFLINE', 'REJECTED', 'CONFLICT', 'BLOCKED', 'DUPLICATE',
            'EVENT_CREATED', 'POST_PENDING', 'PUT_PENDING', 'PUT_FAILED', 'DELIVERED', 'NOT_FOUND',
            'SERVER_ERROR'
        )
        if state not in valid_states:
            raise ValueError(f'Invalid cloud delivery state: {state}')
        with self.db.sessions.begin() as session:
            ev = session.get(GateEvent, event_id)
            if ev:
                if ev.cloud_synced and ev.cloud_delivery_state == 'DELIVERED' and state != 'DELIVERED':
                    return
                ev.cloud_delivery_state = state
                ev.cloud_delivery_error = error[:256] if error else None
                if state == 'DELIVERED':
                    ev.cloud_synced = True
                    ev.cloud_synced_at = utcnow()
                else:
                    ev.cloud_synced = False
                    ev.cloud_synced_at = None
                    if state in ('REJECTED', 'BLOCKED', 'DUPLICATE'):
                        ev.cloud_event_id = None

    def set_cloud_event_id(self, event_id: str, cloud_event_id: str, state: str = 'EVENT_CREATED', cloud_visit_id: str | None = None):
        with self.db.sessions.begin() as session:
            ev = session.get(GateEvent, event_id)
            if ev:
                ev.cloud_event_id = str(cloud_event_id)
                if cloud_visit_id:
                    ev.cloud_visit_id = str(cloud_visit_id)
                ev.cloud_delivery_state = state
                ev.cloud_delivery_error = None

    def mark_duplicate_event(self, duplicate_id: str, primary_id: str):
        """Retain an audit row but remove a duplicate from active visits/outbox."""
        with self._write_lock, self.db.sessions.begin() as session:
            duplicate = session.get(GateEvent, duplicate_id)
            primary = session.get(GateEvent, primary_id)
            if not duplicate or not primary or duplicate.id == primary.id:
                return False
            c_dup = duplicate.container_number or ''
            c_pri = primary.container_number or ''
            if c_dup and c_pri and is_distinct_container(c_pri, c_dup):
                log.warning('mark_duplicate_rejected_distinct_containers', extra={
                    'primary_id': primary.id, 'primary_container': c_pri,
                    'duplicate_id': duplicate.id, 'duplicate_container': c_dup
                })
                return False

            # Strictly re-parent snapshots only if BOTH duplicate and primary have verified matching container numbers
            # If duplicate has no verified container number, keep snapshots linked to duplicate audit row to prevent image mixing
            if c_dup and c_pri and not is_distinct_container(c_pri, c_dup):
                existing_cams = set(session.scalars(select(Snapshot.camera_id).where(Snapshot.event_id == primary.id)).all())
                dup_snaps = session.scalars(select(Snapshot).where(Snapshot.event_id == duplicate.id)).all()
                for snap in dup_snaps:
                    diff = abs(datetime_diff_seconds(snap.timestamp, primary.timestamp))
                    if diff <= 20.0 and snap.camera_id not in existing_cams:
                        snap.event_id = primary.id
                        existing_cams.add(snap.camera_id)

                # Re-parent detections within 20s
                dup_dets = session.scalars(select(DetectionRecord).where(DetectionRecord.event_id == duplicate.id)).all()
                for det in dup_dets:
                    if abs(datetime_diff_seconds(det.timestamp, primary.timestamp)) <= 20.0:
                        det.event_id = primary.id

                session.execute(update(SystemLog).where(SystemLog.event_id == duplicate.id).values(event_id=primary.id))
            duplicate.status = 'DUPLICATE'
            duplicate.cloud_delivery_state = 'DUPLICATE'
            duplicate.cloud_synced = True
            duplicate.cloud_synced_at = utcnow()
            return True

    def reset_cloud_failures(self):
        """Operator retry resets terminal failures; actual acknowledgements stay intact."""
        with self.db.sessions.begin() as session:
            session.execute(update(GateEvent).where(
                GateEvent.status == 'CONFIRMED', GateEvent.cloud_synced == False,
                GateEvent.cloud_delivery_state.in_(['REJECTED', 'BLOCKED', 'CONFLICT'])
            ).values(cloud_delivery_state='PENDING', cloud_delivery_error=None))

    def cloud_delivery_counts(self):
        with self.db.sessions() as session:
            return {state or 'PENDING': count for state, count in session.execute(
                select(GateEvent.cloud_delivery_state, func.count(GateEvent.id))
                .group_by(GateEvent.cloud_delivery_state))}

    def get_unsynced_confirmed_events(self, limit: int = 50):
        with self.db.sessions() as session:
            query = (
                select(GateEvent)
                .where(
                    GateEvent.status == 'CONFIRMED',
                    func.coalesce(GateEvent.cloud_delivery_state, 'PENDING').in_([
                        'PENDING', 'OFFLINE', 'CONFLICT', 'EVENT_CREATED', 'PUT_PENDING', 'PUT_FAILED', 'POST_PENDING'
                    ]),
                    (GateEvent.container_number.is_not(None) | GateEvent.container_number_2.is_not(None)),
                    (GateEvent.cloud_synced == False) | (GateEvent.cloud_synced.is_(None))
                )
                .order_by(GateEvent.timestamp.asc())
                .limit(limit)
            )
            raw_events = [serialize(e) for e in session.scalars(query)]
            # Filter and auto-retire any invalid records so they never spam the cloud dispatcher
            valid_events = []
            from app.ocr.validator import ContainerValidator
            from app.domain import OCRRead
            validator = ContainerValidator()
            import re
            for ev in raw_events:
                c1 = ev.get('container_number')
                val1 = validator.validate(OCRRead(raw_text=c1, confidence=1.0)) if c1 else None
                is_valid = is_valid_iso_6346(c1)
                if is_valid:
                    valid_events.append(ev)
                else:
                    # Auto-retire invalid record in DB so it stops looping
                    try:
                        db_ev = session.get(GateEvent, ev['id'])
                        if db_ev:
                            db_ev.cloud_delivery_state = 'BLOCKED'
                            db_ev.cloud_delivery_error = 'Invalid container checksum'
                            session.commit()
                    except Exception:
                        pass
            return valid_events

    def count_unsynced_confirmed_events(self) -> int:
        with self.db.sessions() as session:
            query = (
                select(func.count(GateEvent.id))
                .where(
                    GateEvent.status == 'CONFIRMED',
                    func.coalesce(GateEvent.cloud_delivery_state, 'PENDING').in_([
                        'PENDING', 'OFFLINE', 'CONFLICT', 'EVENT_CREATED', 'PUT_PENDING', 'PUT_FAILED', 'POST_PENDING'
                    ]),
                    (GateEvent.container_number.is_not(None) | GateEvent.container_number_2.is_not(None)),
                    (GateEvent.cloud_synced == False) | (GateEvent.cloud_synced.is_(None))
                )
            )
            return int(session.scalar(query) or 0)

    def clean_duplicate_events(self, max_gap_seconds: int = 300, snapshots=None):
        """
        Merges and removes duplicate events created for the same container within dwell windows.
        Re-parents detections and snapshots strictly within the passage window, resolving true consensus.
        """
        with self._write_lock, self.db.sessions.begin() as session:
            # Clean orphan empty DUPLICATE rows with no detections and no snapshots
            orphan_dups = session.scalars(
                select(GateEvent)
                .where(GateEvent.status == 'DUPLICATE')
            ).all()
            for o in orphan_dups:
                dets_count = session.scalar(select(func.count(DetectionRecord.id)).where(DetectionRecord.event_id == o.id)) or 0
                snaps_count = session.scalar(select(func.count(Snapshot.id)).where(Snapshot.event_id == o.id)) or 0
                if dets_count == 0 and snaps_count == 0:
                    session.execute(delete(SystemLog).where(SystemLog.event_id == o.id))
                    session.delete(o)
            events = session.scalars(
                select(GateEvent)
                .where(GateEvent.container_number.is_not(None))
                .order_by(GateEvent.timestamp.asc())
            ).all()

            groups: dict[str, list[GateEvent]] = {}
            for ev in events:
                cntr = ev.container_number or ''
                if len(cntr) == 11 and cntr[4:].isdigit():
                    key = f"{ev.gate_id}:{cntr[4:10]}"
                else:
                    key = f"{ev.gate_id}:{cntr}"
                groups.setdefault(key, []).append(ev)

            merged_count = 0
            for key, ev_list in groups.items():
                if len(ev_list) <= 1:
                    continue
                clusters = []
                current_cluster = [ev_list[0]]
                for ev in ev_list[1:]:
                    last_ev = current_cluster[-1]
                    gap = datetime_diff_seconds(ev.timestamp, last_ev.timestamp)
                    if gap <= max_gap_seconds and not is_distinct_container(ev.container_number, last_ev.container_number):
                        current_cluster.append(ev)
                    else:
                        clusters.append(current_cluster)
                        current_cluster = [ev]
                clusters.append(current_cluster)

                for cluster in clusters:
                    if len(cluster) <= 1:
                        continue
                    # Pick best primary: prefer CONFIRMED / DELIVERED event
                    confirmed_members = [e for e in cluster if e.status == 'CONFIRMED']
                    if confirmed_members:
                        primary = next((e for e in confirmed_members if e.cloud_event_id), confirmed_members[0])
                    else:
                        primary = cluster[0]
                    if any(e.status == 'CONFIRMED' for e in cluster):
                        primary.status = 'CONFIRMED'

                    for mem in cluster:
                        if mem.id != primary.id:
                            if mem.cloud_event_id and not primary.cloud_event_id:
                                primary.cloud_event_id = mem.cloud_event_id
                                primary.cloud_delivery_state = mem.cloud_delivery_state
                                primary.cloud_synced = mem.cloud_synced
                                primary.cloud_synced_at = mem.cloud_synced_at
                            if mem.cloud_visit_id and not primary.cloud_visit_id:
                                primary.cloud_visit_id = mem.cloud_visit_id

                    # Resolve authoritative container number across all reads in cluster via multi-read consensus
                    all_reads = []
                    for ev_member in cluster:
                        for ocr_rec in session.scalars(
                            select(OCRResult)
                            .join(DetectionRecord, OCRResult.detection_id == DetectionRecord.id)
                            .where(DetectionRecord.event_id == ev_member.id)
                        ).all():
                            all_reads.append(Validation(
                                raw_text=getattr(ocr_rec, 'raw_text', '') or '',
                                normalized_text=getattr(ocr_rec, 'normalized_text', '') or '',
                                confidence=float(getattr(ocr_rec, 'confidence', 0.0) or 0.0),
                                valid_format=bool(getattr(ocr_rec, 'valid_format', False)),
                                valid_check_digit=bool(getattr(ocr_rec, 'valid_check_digit', False)),
                                validation_status=getattr(ocr_rec, 'validation_status', '') or '',
                                size_type=getattr(ocr_rec, 'size_type', None)
                            ))
                    best_c = CharacterConsensus.resolve(all_reads)
                    if best_c and best_c.normalized_text and best_c.valid_check_digit and is_valid_iso_6346(best_c.normalized_text):
                        primary.container_number = best_c.normalized_text
                        primary.status = 'CONFIRMED'
                        if best_c.size_type:
                            primary.iso_code_1 = best_c.size_type

                    for dup in cluster:
                        if dup.id == primary.id:
                            continue
                        session.execute(
                            update(DetectionRecord)
                            .where(DetectionRecord.event_id == dup.id)
                            .values(event_id=primary.id)
                        )
                        # Re-parent only snapshots within the true passage window (<= 25s) to prevent cross-contamination
                        for snap in session.scalars(select(Snapshot).where(Snapshot.event_id == dup.id)).all():
                            if abs(datetime_diff_seconds(snap.timestamp, primary.timestamp)) <= 45.0:
                                path_cntrs = re.findall(r'[A-Z]{4}[0-9]{7}', str(snap.image_path).replace('\\', '/'))
                                if primary.container_number and path_cntrs and any(is_distinct_container(primary.container_number, pc) for pc in path_cntrs):
                                    session.delete(snap)
                                    continue
                                snap.event_id = primary.id
                            else:
                                session.delete(snap)
                        session.execute(
                            update(SystemLog)
                            .where(SystemLog.event_id == dup.id)
                            .values(event_id=primary.id)
                        )
                        session.delete(dup)
                        merged_count += 1


            # Second pass: merge near-simultaneous events using image similarity and capture timestamps
            snap_mgr = None
            try:
                from app.config.settings import Settings
                snap_mgr = SnapshotManager(Settings().snapshot_directory)
            except Exception:
                pass

            remaining_events = session.scalars(
                select(GateEvent)
                .where(GateEvent.status.in_(['CONFIRMED', 'NEEDS_REVIEW']))
                .order_by(GateEvent.timestamp.asc())
            ).all()

            merged_set = set()
            for i in range(len(remaining_events)):
                ev1 = remaining_events[i]
                if ev1.id in merged_set:
                    continue
                for j in range(i + 1, min(i + 10, len(remaining_events))):
                    ev2 = remaining_events[j]
                    if ev2.id in merged_set:
                        continue
                    gap = datetime_diff_seconds(ev2.timestamp, ev1.timestamp)
                    max_gap = 600.0 if (not ev1.container_number and not ev2.container_number) else 45.0
                    if gap > max_gap:
                        break
                    if ev1.gate_id != ev2.gate_id:
                        continue

                    c1, c2 = ev1.container_number or '', ev2.container_number or ''
                    prov_match = False
                    if gap <= 20.0 and c1 and c2:
                        for check_ev, other_c in [(ev1, c2), (ev2, c1)]:
                            for sn in session.scalars(select(Snapshot).where(Snapshot.event_id == check_ev.id)).all():
                                if sn.image_path and other_c in sn.image_path:
                                    prov_match = True
                                    break
                    unverified_conflict = bool(
                        gap <= 20.0 and c1 and c2 and (
                            (c1[:4] not in KNOWN_BIC_PREFIXES and c2[:4] in KNOWN_BIC_PREFIXES) or
                            (c2[:4] not in KNOWN_BIC_PREFIXES and c1[:4] in KNOWN_BIC_PREFIXES)
                        )
                    )
                    single_cam_conflict = False
                    if gap <= 10.0 and c1 and c2 and is_distinct_container(c1, c2):
                        c1_cams = session.scalar(select(func.count(func.distinct(DetectionRecord.camera_id))).where(DetectionRecord.event_id == ev1.id)) or 0
                        c2_cams = session.scalar(select(func.count(func.distinct(DetectionRecord.camera_id))).where(DetectionRecord.event_id == ev2.id)) or 0
                        if (c1_cams <= 1 and c2_cams >= 2) or (c2_cams <= 1 and c1_cams >= 2):
                            single_cam_conflict = True

                    if is_distinct_container(c1, c2) and not prov_match and not unverified_conflict and not single_cam_conflict:
                        continue

                    # Check image similarity
                    is_match = prov_match or unverified_conflict or single_cam_conflict
                    if snap_mgr and hasattr(snap_mgr, 'path'):
                        for cam_id in ['gate-in-1', 'gate-in-2', 'gate-in-3', 'gate-in-4', 'gate-out-1', 'gate-out-2', 'gate-out-3', 'gate-out-4']:
                            try:
                                p1 = snap_mgr.path(f"{ev1.id}/{cam_id}.jpg")
                                p2 = snap_mgr.path(f"{ev2.id}/{cam_id}.jpg")
                                if p1.is_file() and p2.is_file():
                                    sim = SnapshotManager.compute_similarity(p1, p2)
                                    if sim >= 0.86 or (gap <= 5.0 and sim >= 0.78):
                                        is_match = True
                                        break
                            except Exception:
                                pass

                    ocr_sim = ocr_similarity_score(c1, c2)
                    c1_digits = ''.join(c for c in c1 if c.isdigit())
                    c2_digits = ''.join(c for c in c2 if c.isdigit())
                    serial_match = bool(len(c1_digits) >= 6 and len(c2_digits) >= 6 and c1_digits[:6] == c2_digits[:6])
                    if gap <= 35.0 and (c1 == c2 or (c1 and c2 and (ocr_sim >= 0.80 or serial_match))):
                        is_match = True

                    if is_match:
                        # ev2 is duplicate of ev1
                        existing_cams = set(session.scalars(select(Snapshot.camera_id).where(Snapshot.event_id == ev1.id)).all())
                        for snap in session.scalars(select(Snapshot).where(Snapshot.event_id == ev2.id)).all():
                            if abs(datetime_diff_seconds(snap.timestamp, ev1.timestamp)) <= 20.0 and snap.camera_id not in existing_cams:
                                snap.event_id = ev1.id
                                existing_cams.add(snap.camera_id)
                            else:
                                session.delete(snap)
                        for det in session.scalars(select(DetectionRecord).where(DetectionRecord.event_id == ev2.id)).all():
                            det.event_id = ev1.id
                        session.execute(update(SystemLog).where(SystemLog.event_id == ev2.id).values(event_id=ev1.id))
                        if c2 and len(c2) == 11 and (not c1 or len(c1) != 11 or (c1[:4] not in KNOWN_BIC_PREFIXES and c2[:4] in KNOWN_BIC_PREFIXES)):
                            ev1.container_number = c2
                        if any(e.status == 'CONFIRMED' for e in [ev1, ev2]):
                            ev1.status = 'CONFIRMED'
                        session.delete(ev2)
                        merged_set.add(ev2.id)
                        merged_count += 1

            return merged_count

    def canonical_event_id(self, event_id: str, max_gap_seconds: int = 300, snapshots=None):
        """Return the oldest confirmed event for a duplicate dwell identity, comparing
        exact container numbers, capture timestamps, and snapshot image similarity."""
        with self.db.sessions() as session:
            event = session.get(GateEvent, event_id)
            if not event:
                return event_id
            delta = timedelta(seconds=max_gap_seconds)
            direction_match = (GateEvent.event_type == event.event_type) | (GateEvent.event_type == 'UNKNOWN')
            candidates = session.scalars(select(GateEvent).where(
                GateEvent.id != event.id,
                GateEvent.gate_id == event.gate_id,
                direction_match,
                GateEvent.status == 'CONFIRMED',
                func.coalesce(GateEvent.cloud_delivery_state, 'PENDING') != 'DUPLICATE',
                GateEvent.timestamp <= event.timestamp,
                GateEvent.timestamp >= event.timestamp - delta,
            ).order_by(GateEvent.timestamp.asc())).all()

            if not candidates:
                return event_id

            # 1. Exact container number match
            if event.container_number:
                for cand in candidates:
                    if cand.timestamp <= event.timestamp:
                        if cand.container_number == event.container_number:
                            return cand.id

            # 2. Image similarity and capture timestamp comparison
            snap_mgr = snapshots
            if snap_mgr is None:
                try:
                    from app.config.settings import Settings
                    snap_mgr = SnapshotManager(Settings().snapshot_directory)
                except Exception:
                    pass

            for cand in candidates:
                time_diff = datetime_diff_seconds(cand.timestamp, event.timestamp)
                c_num = cand.container_number or ''
                num = event.container_number or ''

                # Distinct container numbers must NEVER be merged as duplicates by static camera background similarity.
                if num and c_num and num != c_num:
                    if is_valid_iso_6346(num) and is_valid_iso_6346(c_num):
                        continue
                    if is_distinct_container(num, c_num):
                        continue
                    ocr_sim = ocr_similarity_score(num, c_num)
                    num_digits = ''.join(c for c in num if c.isdigit())
                    c_digits = ''.join(c for c in c_num if c.isdigit())
                    serial_match = bool(len(num_digits) >= 6 and len(c_digits) >= 6 and num_digits[:6] == c_digits[:6])
                    if not (time_diff <= 45.0 and (ocr_sim >= 0.70 or serial_match)):
                        continue

                # Image comparison across matching cameras strictly within short passage window (<= 25s)
                if time_diff <= 25.0 and snap_mgr and hasattr(snap_mgr, 'path'):
                    for cam_id in ['gate-in-1', 'gate-in-2', 'gate-in-3', 'gate-in-4', 'gate-out-1', 'gate-out-2', 'gate-out-3', 'gate-out-4']:
                        try:
                            p_ev = snap_mgr.path(f"{event.id}/{cam_id}.jpg")
                            p_cd = snap_mgr.path(f"{cand.id}/{cam_id}.jpg")
                            if p_ev.is_file() and p_cd.is_file():
                                sim = SnapshotManager.compute_similarity(p_ev, p_cd)
                                if sim >= 0.86 or (time_diff <= 5.0 and sim >= 0.78):
                                    if cand.timestamp <= event.timestamp:
                                        return cand.id
                        except Exception:
                            continue

                # Fuzzy OCR match or serial match within passage window
                ocr_sim = ocr_similarity_score(event.container_number, cand.container_number)
                num_digits = ''.join(c for c in num if c.isdigit())
                c_digits = ''.join(c for c in c_num if c.isdigit())
                serial_match = bool(len(num_digits) >= 6 and len(c_digits) >= 6 and num_digits[:6] == c_digits[:6])
                if time_diff <= 45.0 and (num == c_num or (num and c_num and (ocr_sim >= 0.70 or serial_match))):
                    if cand.timestamp <= event.timestamp:
                        return cand.id

            return event_id

    def get_expired_events(self, now: datetime | None = None, retention_days: int = 7) -> list[dict]:
        """Retrieve events whose independent retention period has passed.
        
        An event is expired when:
        1. expires_at is set and expires_at <= now
        2. OR expires_at is NULL and coalesce(created_at, timestamp) <= now - retention_days
        """
        ref_time = now or utcnow()
        threshold_dt = ref_time - timedelta(days=retention_days)
        with self.db.sessions() as session:
            stmt = select(GateEvent).where(
                or_(
                    GateEvent.expires_at <= ref_time,
                    and_(
                        GateEvent.expires_at.is_(None),
                        func.coalesce(GateEvent.created_at, GateEvent.timestamp) <= threshold_dt,
                    )
                )
            ).order_by(func.coalesce(GateEvent.created_at, GateEvent.timestamp).asc())
            rows = session.scalars(stmt).all()
            return [serialize(r) for r in rows]

    def get_event_snapshot_paths(self, event_id: str) -> list[str]:
        """Get all stored image paths for an event from the snapshots table."""
        with self.db.sessions() as session:
            paths = session.scalars(
                select(Snapshot.image_path).where(Snapshot.event_id == event_id)
            ).all()
            return [p for p in paths if p]

    def delete_event(self, event_id: str) -> dict:
        """Permanently delete an event and all associated database records.
        
        Deletes in order of foreign key dependencies:
        1. OCRResult (via DetectionRecord.event_id)
        2. DetectionRecord
        3. Snapshot
        4. SystemLog
        5. GateEvent
        """
        result = {
            'event_id': event_id,
            'deleted_ocr': 0,
            'deleted_detections': 0,
            'deleted_snapshots': 0,
            'deleted_logs': 0,
            'deleted_event': 0,
            'success': False,
        }
        with self._write_lock, self.db.sessions.begin() as session:
            event = session.get(GateEvent, event_id)
            if not event:
                return result

            # 1. OCR Results linked to Detections for this event
            det_ids = session.scalars(
                select(DetectionRecord.id).where(DetectionRecord.event_id == event_id)
            ).all()
            if det_ids:
                ocr_del = session.execute(
                    delete(OCRResult).where(OCRResult.detection_id.in_(det_ids))
                )
                result['deleted_ocr'] = ocr_del.rowcount or 0

            # 2. Detections
            det_del = session.execute(
                delete(DetectionRecord).where(DetectionRecord.event_id == event_id)
            )
            result['deleted_detections'] = det_del.rowcount or 0

            # 3. Snapshots
            snap_del = session.execute(
                delete(Snapshot).where(Snapshot.event_id == event_id)
            )
            result['deleted_snapshots'] = snap_del.rowcount or 0

            # 4. System logs
            log_del = session.execute(
                delete(SystemLog).where(SystemLog.event_id == event_id)
            )
            result['deleted_logs'] = log_del.rowcount or 0

            # 5. GateEvent
            session.delete(event)
            result['deleted_event'] = 1
            result['success'] = True

        log.info('event_database_deleted', extra=result)
        return result

    def update_container_number(self, event_id: str, container_number: str) -> bool:
        """Update an event's container number (and promote to CONFIRMED if valid ISO 6346)."""
        if not event_id or not container_number:
            return False
        with self._write_lock, self.db.sessions.begin() as session:
            event = session.get(GateEvent, event_id)
            if not event:
                return False
            event.container_number = container_number
            if is_valid_iso_6346(container_number) and event.status != 'DUPLICATE':
                event.status = 'CONFIRMED'
            session.flush()
            return True


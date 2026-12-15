from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import logging
import time
from app.domain import Observation
from app.ocr.validator import is_valid_iso_6346, KNOWN_BIC_PREFIXES

log = logging.getLogger('gate')


@dataclass
class Evidence:
    reads: list = field(default_factory=list)
    event_id: str | None = None
    last_seen: datetime | None = None
    last_sequence: int | None = None
    confirmed: bool = False


class EventManager:
    """Called only by the OCR worker; commit succeeds before marking a track done."""
    def __init__(self, settings, repository, snapshots, dispatcher=None, runtime=None):
        self.settings, self.repository, self.snapshots = settings, repository, snapshots
        self.dispatcher = dispatcher
        self.runtime = runtime
        self.evidence: dict[str, Evidence] = {}
        self._dispatched_events: set[str] = set()

    def prune(self, active_origins):
        self.evidence = {key: value for key, value in self.evidence.items() if key in active_origins}

    def observe(self, job, validation, additional_frames: dict | None = None, proof_job=None, ongoing_event_id=None, profiler_record=None):
        evidence = self.evidence.setdefault(job.origin_key, Evidence())
        # A persisted event is already committed. This also covers NEEDS_REVIEW
        # events: replaying the same spool job must not clear its event link or
        # create a second record after a restart.
        if evidence.event_id and evidence.confirmed:
            return evidence.event_id, False
        evidence.last_seen = job.detection.frame_timestamp
        # Retrying the same failed DB write is not another independent OCR vote.
        if evidence.last_sequence != job.frame.sequence:
            evidence.reads.append(validation)
            evidence.last_sequence = job.frame.sequence
        evidence.reads = evidence.reads[-self.settings.ocr_max_attempts:]

        from app.ocr.validator import KNOWN_BIC_PREFIXES
        good_bic = [
            r for r in evidence.reads
            if r and r.valid_check_digit and is_valid_iso_6346(r.normalized_text)
            and len(r.normalized_text) == 11 and r.normalized_text[:4] in KNOWN_BIC_PREFIXES
            and getattr(r, 'confidence', 1.0) >= self.settings.ocr_min_confidence
        ]
        if good_bic:
            good = good_bic
        else:
            good = [
                r for r in evidence.reads
                if r and r.valid_check_digit and is_valid_iso_6346(r.normalized_text)
                and getattr(r, 'confidence', 1.0) >= self.settings.ocr_min_confidence
            ]
        votes = Counter(r.normalized_text for r in good)
        best, count = votes.most_common(1)[0] if votes else (None, 0)
        tied = sum(v == count for v in votes.values()) > 1
        min_required = self.settings.ocr_confirmations if ongoing_event_id else max(2, self.settings.ocr_confirmations)
        confirmed = count >= min_required and not tied

        # Early confirmation: If at least 2 distinct observations agree on a valid check-digit code, confirm immediately
        if not confirmed and count >= 2 and not tied:
            if best and len(best) == 11 and is_valid_iso_6346(best):
                confirmed = True

        t_cons0 = time.perf_counter()
        consensus_val = None
        if not confirmed and len(evidence.reads) >= self.settings.ocr_confirmations:
            from app.ocr.consensus import CharacterConsensus
            consensus_val = CharacterConsensus.resolve(evidence.reads, self.settings.ocr_min_confidence)
            if consensus_val and consensus_val.valid_check_digit:
                confirmed = True
                best = consensus_val.normalized_text
        if profiler_record:
            profiler_record.consensus_ms = (time.perf_counter() - t_cons0) * 1000.0

        # A dwell track can end before the configured vote count is reached
        # (camera handoff, truck leaving the ROI, or a short queue passage).
        # If at least two samples were processed and consistent or high-confidence,
        # check-digit-valid reads exist, preserve it as the event identity
        # rather than silently dropping the completed track. Never confirm on
        # a single low-confidence (<0.85) optical misread.
        dwell_end_fallback = (
            job.origin_key.startswith('dwell:') and
            getattr(job, 'entrance_complete', False) and
            len(evidence.reads) >= 2 and
            (count >= 1 or (consensus_val and consensus_val.valid_check_digit)) and
            not tied
        )
        if dwell_end_fallback:
            confirmed = True
        if not confirmed and len(evidence.reads) >= self.settings.ocr_max_attempts and (count >= 1 or (consensus_val and consensus_val.valid_check_digit)) and not tied:
            confirmed = True
        if confirmed and best and job.origin_key.startswith('dwell:') and not is_valid_iso_6346(best):
            confirmed = False
        if not confirmed:
            # While attempts remain, do not prematurely publish an unconfirmed / NEEDS_REVIEW row.
            # Give the system time to read more frames of the passing container.
            if len(evidence.reads) < self.settings.ocr_max_attempts:
                return None

            # Even when attempts are exhausted for this camera/track:
            # If an event is already ongoing or confirmed on this lane, bind evidence to it.
            if not ongoing_event_id and self.runtime:
                slot_pos = getattr(job, 'slot_position', 'CONTAINER_1') or 'CONTAINER_1'
                active_sess = self.runtime.passage_sessions.get_active_session(job.gate_id, container_slot=slot_pos)
                if active_sess:
                    ongoing_event_id = active_sess.event_id
                if not ongoing_event_id:
                    if slot_pos == 'CONTAINER_1':
                        active_lane = self.runtime._active_lane_events.get(f"{job.gate_id}:{slot_pos}") or self.runtime._active_lane_events.get(job.gate_id)
                    else:
                        active_lane = self.runtime._active_lane_events.get(f"{job.gate_id}:{slot_pos}")
                    if active_lane and active_lane.get('event_id'):
                        is_recent = True
                        if active_lane.get('finalized_at'):
                            is_recent = (time.monotonic() - active_lane['finalized_at']) <= max(getattr(self.settings, 'dedup_seconds', 35.0), 35.0)
                        if is_recent:
                            lane_num = active_lane.get('container_number')
                            val_num = validation.normalized_text if (validation and validation.valid_check_digit) else None
                            from app.database.repositories.gate import is_distinct_container
                            if lane_num and val_num and is_distinct_container(lane_num, val_num):
                                ongoing_event_id = None
                            else:
                                lane_ts = active_lane.get('last_seen')
                                frame_ts = getattr(getattr(job, 'frame', None), 'timestamp', None)
                                time_diff = abs((frame_ts - lane_ts).total_seconds()) if (lane_ts and frame_ts) else 999.0
                                if time_diff <= 5.0:
                                    ongoing_event_id = active_lane.get('event_id')
                                else:
                                    ongoing_event_id = None

            # If all attempts yielded no readable text, flag for review with an alert rather than silently dropping
            if not any(getattr(r, 'raw_text', None) for r in evidence.reads if r):
                from app.domain import Validation
                validation = Validation(
                    raw_text='UNREADABLE', normalized_text='', confidence=0.0,
                    valid_format=False, valid_check_digit=False, validation_status='UNREADABLE'
                )
                log.warning('passage_unreadable_flagged_for_review', extra={
                    'origin': job.origin_key, 'gate_id': job.gate_id, 'track_id': job.track_id
                })
        if confirmed and good and any(r.normalized_text == best for r in good):
            selected = max((r for r in good if r.normalized_text == best), key=lambda r: r.confidence)
        elif confirmed and consensus_val and consensus_val.valid_check_digit:
            selected = consensus_val
        else:
            selected = consensus_val or validation
        proof = proof_job or job
        slot_pos_raw = getattr(job, 'slot_position', 'CONTAINER_1') or 'CONTAINER_1'
        if str(slot_pos_raw).upper() in ('FRONT', 'SINGLE', 'CONTAINER_1', '1', 'NONE', ''):
            slot_name = 'CONTAINER_1'
        elif str(slot_pos_raw).upper() in ('REAR', 'CONTAINER_2', '2'):
            slot_name = 'CONTAINER_2'
        elif str(slot_pos_raw).upper() in ('CONTAINER_3', '3'):
            slot_name = 'CONTAINER_3'
        else:
            slot_name = str(slot_pos_raw)
        proof_cntr = selected.normalized_text if selected and getattr(selected, 'valid_check_digit', False) else (validation.normalized_text if validation and validation.valid_check_digit else '')
        obs = Observation(job.origin_key, job.gate_id, job.track_id, proof.detection, selected,
                          job.direction, proof.frame.image, job.started_at, confirmed,
                          all_detections=list(getattr(proof, 'all_detections', [])),
                          slot_position=slot_name,
                          event_id=getattr(job, 'event_id', None),
                          is_twin=False, source_id=proof.frame.source_id, frame_sequence=proof.frame.sequence,
                          proof_container_number=proof_cntr)

        target_event_id = ongoing_event_id or evidence.event_id or getattr(job, 'event_id', None)
        if not target_event_id and self.runtime and getattr(self.runtime, 'passage_sessions', None):
            act_sess = self.runtime.passage_sessions.get_active_session(obs.gate_id, container_slot=slot_name)
            if not act_sess and slot_name == 'CONTAINER_1':
                act_sess = self.runtime.passage_sessions.get_active_session(obs.gate_id)
            if not act_sess:
                gate_sessions = self.runtime.passage_sessions.get_all_active_sessions(obs.gate_id)
                if gate_sessions:
                    act_sess = gate_sessions[0]
            if act_sess and act_sess.event_id and not getattr(act_sess, 'finalized', False):
                target_event_id = act_sess.event_id

        options = {'ongoing_event_id': target_event_id} if target_event_id else {}
        t_save0 = time.perf_counter()
        try:
            event_id, created = self.repository.save_observation(
                obs, self.snapshots, self.settings.dedup_seconds, additional_frames,
                same_container_window_seconds=self.settings.same_container_event_window_seconds,
                **options)
        except TypeError as exc:
            # Keep compatibility with small repository test doubles/plugins
            # that still implement the pre-window method signature.
            if 'same_container_window_seconds' not in str(exc):
                raise
            event_id, created = self.repository.save_observation(
                obs, self.snapshots, self.settings.dedup_seconds, additional_frames, **options)
        if profiler_record:
            profiler_record.event_creation_ms = (time.perf_counter() - t_save0) * 1000.0
        evidence.event_id = event_id
        evidence.confirmed = confirmed

        # Gate cloud dispatch behind passage session completion or multi-read consensus:
        # If the runtime has a passage session manager for gates, do NOT prematurely dispatch a Stage 1 POST
        # with an unverified single-frame dwell OCR read.
        # Authoritative passage session finalization in runtime._commit_passage_session() will dispatch
        # the single 100% consensus container event with clean multi-camera proof.
        has_passage_system = bool(self.runtime and getattr(self.runtime, 'passage_sessions', None))
        has_active_passage_session = False
        recent_lane_finalized = False
        if has_passage_system:
            act_sess = self.runtime.passage_sessions.get_active_session(obs.gate_id, container_slot=slot_name)
            if not act_sess and slot_name == 'CONTAINER_1':
                act_sess = self.runtime.passage_sessions.get_active_session(obs.gate_id)
            if act_sess and not getattr(act_sess, 'finalized', False):
                has_active_passage_session = True

        if self.runtime and getattr(self.runtime, '_active_lane_events', None):
            active_lane = (self.runtime._active_lane_events.get(f"{obs.gate_id}:{slot_name}")
                           or self.runtime._active_lane_events.get(obs.gate_id))
            if active_lane and active_lane.get('finalized_at'):
                if (time.monotonic() - active_lane['finalized_at']) <= max(getattr(self.settings, 'dedup_seconds', 35.0), 35.0):
                    recent_lane_finalized = True

        is_ocr_valid = bool(
            obs.ocr and obs.ocr.valid_check_digit and obs.ocr.valid_format
            and is_valid_iso_6346(obs.ocr.normalized_text)
        )

        should_dispatch_post = (
            not has_passage_system
            and obs.confirmed and is_ocr_valid
            and not has_active_passage_session
            and not recent_lane_finalized
            and (event_id not in self._dispatched_events)
        )
        if self.dispatcher and should_dispatch_post:
            t_api0 = time.perf_counter()
            self._dispatched_events.add(event_id)
            self.dispatcher.enqueue(
                obs,
                event_id,
                stage='POST',
                delay_seconds=getattr(self.settings, 'cloud_dispatch_grace_seconds', 0.0),
            )
            if profiler_record:
                profiler_record.api_queue_ms = (time.perf_counter() - t_api0) * 1000.0
        elif self.dispatcher and obs.confirmed and (event_id in self._dispatched_events or not created):
            # Companion camera proof or updated evidence arrived for this existing container event
            try:
                ev_record = self.repository.event(event_id) if self.repository else None
                if ev_record and ev_record.get('cloud_event_id'):
                    self.dispatcher.enqueue(None, event_id, stage='PUT', force=True, delay_seconds=0.5)
            except Exception:
                pass
        if self.runtime and obs.direction in ('EXIT', 'OUT', 'GATE_OUT') and should_dispatch_post:
            try:
                cntr = obs.ocr.normalized_text if (obs and obs.ocr and obs.confirmed) else 'Unconfirmed'
                self.runtime.emit_alert(
                    alert_type='GATE_OUT',
                    title='Gate OUT Movement',
                    message=f'Container {cntr} exiting on lane {obs.gate_id}',
                    level='WARNING',
                    container_number=cntr if obs.confirmed else None,
                    event_id=event_id,
                    buzzer=True
                )
            except Exception:
                pass
        log.info('gate_event_created' if created else 'gate_evidence_associated',
                 extra={'camera_id': job.detection.camera_id, 'event_id': event_id})
        return event_id, created

    def record_observation(self, obs, additional_frames=None, **options):
        """Directly record a pre-validated observation (handles companion frames and direct multi-camera observations)."""
        try:
            event_id, created = self.repository.save_observation(
                obs, self.snapshots, self.settings.dedup_seconds, additional_frames,
                same_container_window_seconds=self.settings.same_container_event_window_seconds,
                **options
            )
        except TypeError:
            event_id, created = self.repository.save_observation(
                obs, self.snapshots, self.settings.dedup_seconds, additional_frames, **options
            )
        has_passage_system = bool(self.runtime and getattr(self.runtime, 'passage_sessions', None))
        has_active_passage_session = False
        if has_passage_system:
            slot_pos_raw = getattr(obs, 'slot_position', 'CONTAINER_1') or 'CONTAINER_1'
            if str(slot_pos_raw).upper() in ('FRONT', 'SINGLE', 'CONTAINER_1', '1', 'NONE', ''):
                slot_name = 'CONTAINER_1'
            elif str(slot_pos_raw).upper() in ('REAR', 'CONTAINER_2', '2'):
                slot_name = 'CONTAINER_2'
            elif str(slot_pos_raw).upper() in ('CONTAINER_3', '3'):
                slot_name = 'CONTAINER_3'
            else:
                slot_name = str(slot_pos_raw)
            act_sess = self.runtime.passage_sessions.get_active_session(obs.gate_id, container_slot=slot_name)
            if not act_sess and slot_name == 'CONTAINER_1':
                act_sess = self.runtime.passage_sessions.get_active_session(obs.gate_id)
            if act_sess and not getattr(act_sess, 'finalized', False):
                has_active_passage_session = True

        is_ocr_valid = bool(
            obs.ocr and obs.ocr.valid_check_digit and obs.ocr.valid_format
            and is_valid_iso_6346(obs.ocr.normalized_text)
        )
        should_dispatch_post = (
            not has_passage_system
            and obs.confirmed and is_ocr_valid
            and not has_active_passage_session
            and (event_id not in self._dispatched_events)
        )
        if self.dispatcher and should_dispatch_post:
            self._dispatched_events.add(event_id)
            self.dispatcher.enqueue(
                obs,
                event_id,
                stage='POST',
                delay_seconds=getattr(self.settings, 'cloud_dispatch_grace_seconds', 0.0),
            )
        elif self.dispatcher and obs.confirmed and (event_id in self._dispatched_events or not created):
            try:
                ev_record = self.repository.event(event_id) if self.repository else None
                if ev_record and ev_record.get('cloud_event_id'):
                    self.dispatcher.enqueue(None, event_id, stage='PUT', force=True, delay_seconds=0.0)
            except Exception:
                pass
        return event_id, created

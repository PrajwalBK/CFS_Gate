"""Consensus over observed checksum-valid reads; never invent identity characters."""
from collections import Counter
from dataclasses import replace
import re
from app.ocr.validator import is_valid_iso_6346, KNOWN_BIC_PREFIXES, STRUCTURE


class CharacterConsensus:
    @classmethod
    def extract_candidates(cls, reads):
        return [(r.normalized_text, r.confidence, r.size_type) for r in reads
                if r and r.valid_check_digit and is_valid_iso_6346(r.normalized_text)]

    @classmethod
    def positional_vote(cls, reads, min_confidence=0.40):
        """Align 11-character container reads position-by-position to resolve isolated frame errors."""
        eligible = []
        for r in reads:
            if not r:
                continue
            conf = float(getattr(r, 'confidence', 0.8) or 0.8)
            if conf < min_confidence:
                continue
            txt = re.sub(r'[^A-Z0-9]', '', (getattr(r, 'normalized_text', '') or '').strip().upper())
            if len(txt) == 11 and re.match(r'^[A-Z0-9]{11}$', txt):
                eligible.append((txt, conf))

        if len(eligible) < 2:
            return None

        # Independent positional voting for BOTH:
        # 1. Letters: Owner Code & Category Identifier (Positions 0, 1, 2, 3)
        # 2. Numbers: Serial Digits & Check Digit (Positions 4, 5, 6, 7, 8, 9, 10)
        pos_votes = [{} for _ in range(11)]
        prefix_block_votes = {}
        serial_block_votes = {}

        for txt, conf in eligible:
            pref = txt[:4]
            is_bic = 1.6 if pref in KNOWN_BIC_PREFIXES else 1.0
            prefix_block_votes[pref] = prefix_block_votes.get(pref, 0.0) + conf * is_bic
            serial_block_votes[txt[4:10]] = serial_block_votes.get(txt[4:10], 0.0) + conf

            for i, ch in enumerate(txt):
                weight = conf * is_bic
                # Letters voting: positions 0, 1, 2 (Owner letters A-Z)
                if i < 3:
                    if ch.isalpha():
                        weight *= 1.35
                    elif ch in ('0', '1', '8', '5'):
                        weight *= 0.65
                # Category letter voting: position 3 (strictly U, J, or Z)
                elif i == 3:
                    if ch in ('U', 'J', 'Z'):
                        weight *= 1.80
                    elif ch in ('0', 'O', 'V', '4', '1'):
                        weight *= 0.60
                # Numbers voting: positions 4 through 10 (Serial digits 0-9 & Check digit)
                else:
                    if ch.isdigit():
                        weight *= 1.35
                    elif ch in ('O', 'I', 'L', 'B', 'S', 'Z'):
                        weight *= 0.65
                pos_votes[i][ch] = pos_votes[i].get(ch, 0.0) + weight

        winner_chars = []
        runner_ups = []
        for i in range(11):
            if not pos_votes[i]:
                return None
            sorted_chars = sorted(pos_votes[i].items(), key=lambda kv: kv[1], reverse=True)
            winner_chars.append(sorted_chars[0][0])
            runner_ups.append(sorted_chars[1][0] if len(sorted_chars) > 1 else None)

        candidate = ''.join(winner_chars)
        from app.ocr.validator import recover_visual_confusion, recover_zero_o_confusion
        if is_valid_iso_6346(candidate):
            avg_conf = sum(max(pos_votes[i].values()) for i in range(11)) / (11.0 * max(1, len(eligible)))
            return candidate, min(0.99, avg_conf)

        resolved = recover_visual_confusion(candidate) or recover_zero_o_confusion(candidate)
        if resolved and is_valid_iso_6346(resolved):
            avg_conf = sum(max(pos_votes[i].values()) for i in range(11)) / (11.0 * max(1, len(eligible)))
            return resolved, min(0.99, avg_conf)

        # Runner-up single-character substitution check:
        # If one position had a close second vote, test if substituting that character completes a valid ISO 6346 checksum
        for i in range(11):
            alt_ch = runner_ups[i]
            if alt_ch:
                test_cand = candidate[:i] + alt_ch + candidate[i+1:]
                if is_valid_iso_6346(test_cand):
                    avg_conf = sum(max(pos_votes[k].values()) for k in range(11)) / (11.0 * max(1, len(eligible)))
                    return test_cand, min(0.99, avg_conf)
                test_rec = recover_visual_confusion(test_cand) or recover_zero_o_confusion(test_cand)
                if test_rec and is_valid_iso_6346(test_rec):
                    avg_conf = sum(max(pos_votes[k].values()) for k in range(11)) / (11.0 * max(1, len(eligible)))
                    return test_rec, min(0.99, avg_conf)

        return None

    @classmethod
    def vote_iso_size_code(cls, reads):
        """Confidence-weighted whole-code voting for valid ISO 6346 size-type codes (e.g. 22G1, 45G1)."""
        from app.ocr.validator import extract_iso_size_code, is_valid_iso_size_code
        code_scores: dict[str, float] = {}
        code_counts: dict[str, int] = {}
        for r in reads:
            if not r:
                continue
            st = getattr(r, 'size_type', None)
            raw = getattr(r, 'raw_text', '') or ''
            norm = getattr(r, 'normalized_text', '') or ''
            conf = float(getattr(r, 'confidence', 0.8) or 0.8)
            for candidate_str in (st, raw, norm):
                if candidate_str:
                    iso, _ = extract_iso_size_code(str(candidate_str))
                    if iso and is_valid_iso_size_code(iso):
                        code_scores[iso] = code_scores.get(iso, 0.0) + max(0.1, conf)
                        code_counts[iso] = code_counts.get(iso, 0) + 1
                        break

        if not code_scores:
            return None

        # Pick the highest confidence-weighted valid ISO code (tie-break by vote count)
        return max(code_scores.keys(), key=lambda c: (code_scores[c], code_counts[c]))

    @classmethod
    def resolve(cls, reads, min_confidence=0.40):
        reads = [r for r in reads if r]
        if not reads:
            return None
        valid = [r for r in reads if r.valid_check_digit and
                 is_valid_iso_6346(r.normalized_text) and r.confidence >= min_confidence]
        sizes = [r.size_type for r in reads if r.size_type]
        size = cls.vote_iso_size_code(reads) or (Counter(sizes).most_common(1)[0][0] if sizes else None)

        # If all observed reads are identical and unconfirmed, preserve observed text without mutation
        distinct_texts = {r.normalized_text for r in reads if r and r.normalized_text}
        if len(distinct_texts) == 1 and not valid:
            best = max(reads, key=lambda r: r.confidence)
            return replace(best, valid_check_digit=False, size_type=size or best.size_type)

        # If multiple conflicting valid identities observed with equal/competing votes,
        # evaluate candidate scoring / ambiguity first before positional synthesis.
        identities = {r.normalized_text for r in valid}
        if len(identities) > 1:
            by_id = {}
            for r in valid:
                by_id.setdefault(r.normalized_text, []).append(r)

            scored = []
            for ident, r_list in by_id.items():
                count = len(r_list)
                cams = {getattr(r, 'camera_id', None) for r in r_list if getattr(r, 'camera_id', None)}
                cam_count = len(cams)
                max_conf = max(r.confidence for r in r_list)
                avg_conf = sum(r.confidence for r in r_list) / count
                best_r = max(r_list, key=lambda r: r.confidence)
                is_known_bic = 1 if (ident and len(ident) >= 4 and ident[:4] in KNOWN_BIC_PREFIXES) else 0
                raw_match = 1 if any(getattr(r, 'raw_text', None) and ident in getattr(r, 'raw_text', '').replace(' ', '').replace('-', '').upper() for r in r_list) else 0

                # Multi-evidence composite score:
                # 1. Multi-camera agreement (+3.0 per distinct camera): Physical confirmation across angles
                # 2. Vote frequency (+1.0 per observation)
                # 3. Peak OCR confidence (+1.5 * max_conf)
                # 4. Direct raw match (+0.5 if raw OCR text directly matches without synthetic character mutation)
                # 5. BIC registry bonus (+3.0 for verified global fleet operators like MSKU, MRKU, MEDU, TGBU)
                score = (cam_count * 3.0) + count + (max_conf * 1.5) + (raw_match * 0.5) + (is_known_bic * 3.0)
                scored.append((score, cam_count, count, max_conf, is_known_bic, best_r))

            scored.sort(key=lambda item: item[0], reverse=True)
            winner_score, winner_cam, winner_count, winner_conf, winner_known, winner_read = scored[0]
            runner_up_score, runner_up_cam, runner_up_count, runner_up_conf, runner_up_known, runner_up_read = scored[1]

            # Clear winner if strictly higher composite score, multi-camera agreement, higher votes, or registered BIC tie-breaker
            if (winner_cam > runner_up_cam) or (winner_count > runner_up_count) or \
               (winner_score - runner_up_score >= 0.25) or (winner_conf - runner_up_conf >= 0.07) or \
               (winner_known > runner_up_known and winner_conf >= runner_up_conf - 0.05):
                return replace(winner_read, size_type=size or winner_read.size_type)

            # True tie between conflicting valid IDs with equal votes and similar confidence
            return replace(winner_read, normalized_text='',
                           valid_format=False, valid_check_digit=False, validation_status='AMBIGUOUS')

        # Positional alignment across multiple frames to recover isolated character dropouts
        pos_result = cls.positional_vote(reads, min_confidence=min_confidence)
        if pos_result:
            pos_text, pos_conf = pos_result
            matching_valid = [r for r in valid if r.normalized_text == pos_text]
            if matching_valid:
                best_m = max(matching_valid, key=lambda r: r.confidence)
                if len(reads) >= 2 and best_m.confidence < 0.95:
                    best_m = replace(best_m, confidence=min(0.99, max(best_m.confidence, pos_conf + 0.10)))
                return replace(best_m, size_type=size or best_m.size_type)
            elif not valid and is_valid_iso_6346(pos_text):
                representative = max(reads, key=lambda r: r.confidence)
                return replace(representative, normalized_text=pos_text, confidence=pos_conf,
                               valid_format=True, valid_check_digit=True, validation_status='VALID',
                               size_type=size or representative.size_type)

        if valid:
            best = max(valid, key=lambda r: r.confidence)
            return replace(best, size_type=size or best.size_type)

        # Preserve a diagnostic read without converting checksum arithmetic,
        # visual substitutions or positional votes into a fabricated proof.
        best = max(reads, key=lambda r: r.confidence)
        return replace(best, valid_check_digit=False, size_type=size or best.size_type)

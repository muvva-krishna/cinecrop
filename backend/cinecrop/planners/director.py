"""Viterbi / HMM Smart Director for multi-speaker, reaction, HOI, and wide-blur cinematography."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from cinecrop.schemas import FramePerception, PlannerConfig, SegmentOverride, TrackedSubject

STATE_SINGLE_PRIMARY = 0
STATE_REACTION_CUTAWAY = 1
STATE_SPLIT_TWO_SPEAKERS = 2
STATE_HOI_JOINT = 3
STATE_HOI_OBJECT_HERO = 4
STATE_HOI_SPLIT = 5
STATE_WIDE_BLUR = 6
NUM_STATES = 7

STATE_LABELS: dict[int, str] = {
    STATE_SINGLE_PRIMARY: "Active Speaker",
    STATE_REACTION_CUTAWAY: "Reaction Cutaway",
    STATE_SPLIT_TWO_SPEAKERS: "2-Speaker Split",
    STATE_HOI_JOINT: "Human + Object",
    STATE_HOI_OBJECT_HERO: "Product Focus",
    STATE_HOI_SPLIT: "Presenter + Object Split",
    STATE_WIDE_BLUR: "Wide Context Blur",
}


@dataclass
class FrameDirectorDecision:
    """Resolved director state and target track IDs for a single frame."""

    state: int
    mode: str  # "single" | "split" | "wide_blur"
    primary_track_id: int | None
    secondary_track_id: int | None
    panel_active_flags: list[bool]
    reason: str


def _person_anchor(tr: TrackedSubject):
    return tr.face_bbox if tr.face_bbox is not None else tr.bbox


def compute_conversation_dynamics(
    frames: list[FramePerception],
    fps: float,
    config: PlannerConfig,
) -> None:
    """Populate dominance_score and subject_rank on all tracks across frames."""
    if not frames:
        return

    win = max(5, int(round(4.0 * max(fps, 1.0))))
    n = len(frames)

    # Pre-index per-frame per-track speaking energy
    frame_energy: list[dict[int, float]] = []
    for fp in frames:
        emap: dict[int, float] = {}
        vad_scale = 0.40 + 0.60 * float(fp.vad_prob)
        for tr in fp.tracks:
            if tr.label == "person":
                emap[tr.track_id] = float(tr.asd_score) * vad_scale
        frame_energy.append(emap)

    # Rolling dominance over [i - win + 1, i]
    rolling_sums: dict[int, float] = defaultdict(float)
    for i in range(n):
        for tid, val in frame_energy[i].items():
            rolling_sums[tid] += val
        if i >= win:
            for tid, val in frame_energy[i - win].items():
                rolling_sums[tid] = max(0.0, rolling_sums[tid] - val)

        total_e = sum(rolling_sums.values())
        fp = frames[i]

        scored: list[tuple[float, TrackedSubject]] = []
        for tr in fp.tracks:
            if tr.label == "person":
                dom = (rolling_sums.get(tr.track_id, 0.0) / total_e) if total_e > 0.25 else 0.0
                tr.dominance_score = round(float(np.clip(dom, 0.0, 1.0)), 4)
                ref = _person_anchor(tr)
                area_term = min(1.0, ref.w * ref.h * 12.0)
                rank_score = (
                    1.65 * tr.asd_score
                    + (0.85 if tr.is_speaking else 0.0)
                    + (0.85 * config.dominance_bias + 0.15) * tr.dominance_score
                    + (0.95 * config.reaction_sensitivity + 0.20) * tr.expression_score
                    + (0.35 if tr.face_bbox is not None else 0.0)
                    + 0.25 * area_term
                )
                scored.append((rank_score, tr))
            else:
                tr.dominance_score = 0.0
                if config.subject_priority != "human_only" and tr.hoi_score >= 0.20:
                    area_term = min(1.0, tr.bbox.w * tr.bbox.h * 10.0)
                    obj_score = 1.40 * tr.hoi_score + 0.30 * area_term
                    if config.subject_priority == "object_focus":
                        obj_score += 1.25
                    scored.append((obj_score, tr))
                else:
                    tr.subject_rank = None

        scored.sort(key=lambda x: x[0], reverse=True)
        for rank_idx, (_, tr) in enumerate(scored, start=1):
            tr.subject_rank = rank_idx


def _find_override(ts: float, overrides: list[SegmentOverride]) -> SegmentOverride | None:
    for ov in overrides:
        if ov.start_sec <= ts <= ov.end_sec:
            return ov
    return None


def solve_director_states(
    shot_frames: list[FramePerception],
    fps: float,
    crop_w: float,
    config: PlannerConfig,
) -> list[FrameDirectorDecision]:
    """Run Leake-style Viterbi HMM decoding over camera states for a single shot."""
    n = len(shot_frames)
    if n == 0:
        return []

    # Track speaker switches in a rolling ~6s window for balanced dialogue detection
    turn_win = max(6, int(round(6.0 * max(fps, 1.0))))
    top_speaker_ids: list[int | None] = []
    for fp in shot_frames:
        spks = [t for t in fp.tracks if t.label == "person" and (t.is_speaking or t.asd_score >= 0.45)]
        if spks:
            best_s = max(spks, key=lambda t: t.asd_score)
            top_speaker_ids.append(best_s.track_id)
        else:
            top_speaker_ids.append(None)

    # If speaker_lock without pinned_track_id, find shot-level most dominant speaker
    shot_lock_tid: int | None = config.pinned_track_id
    if config.director_mode == "speaker_lock" and shot_lock_tid is None:
        dom_totals: dict[int, float] = defaultdict(float)
        for fp in shot_frames:
            for tr in fp.tracks:
                if tr.label == "person":
                    dom_totals[tr.track_id] += tr.asd_score + 0.5 * tr.dominance_score
        if dom_totals:
            shot_lock_tid = max(dom_totals, key=lambda k: dom_totals[k])

    emit = np.full((n, NUM_STATES), -12.0, dtype=np.float64)
    frame_meta: list[dict[str, object]] = []

    reaction_thresh = 0.72 - 0.35 * float(config.reaction_sensitivity)

    for i, fp in enumerate(shot_frames):
        persons = sorted(
            [t for t in fp.tracks if t.label == "person"],
            key=lambda t: (t.subject_rank if t.subject_rank is not None else 999, -t.asd_score),
        )
        objects = sorted(
            [t for t in fp.tracks if t.label != "person"],
            key=lambda t: t.hoi_score,
            reverse=True,
        )

        active_speakers = [p for p in persons if p.is_speaking or p.asd_score >= 0.45]
        dominant_person = (
            max(
                persons,
                key=lambda p: (
                    p.dominance_score * (0.5 + config.dominance_bias)
                    + p.asd_score
                    + (0.35 if p.is_speaking else 0.0)
                ),
            )
            if persons
            else None
        )

        # Primary person for SINGLE_PRIMARY
        primary_person = dominant_person
        if config.pinned_track_id is not None:
            pinned = next((p for p in fp.tracks if p.track_id == config.pinned_track_id), None)
            if pinned is not None:
                primary_person = pinned
        elif config.director_mode == "speaker_lock" and shot_lock_tid is not None:
            locked = next((p for p in persons if p.track_id == shot_lock_tid), None)
            if locked is not None:
                primary_person = locked

        # Listener showing sudden expression deviation
        listener_reactor: TrackedSubject | None = None
        if len(persons) >= 2 and primary_person is not None:
            non_prim = [p for p in persons if p.track_id != primary_person.track_id]
            if non_prim:
                cand = max(non_prim, key=lambda p: p.expression_score)
                if cand.expression_score >= reaction_thresh:
                    listener_reactor = cand

        # Rapid back-and-forth dialogue check
        w_start = max(0, i - turn_win + 1)
        seq = [tid for tid in top_speaker_ids[w_start : i + 1] if tid is not None]
        switches = sum(1 for k in range(1, len(seq)) if seq[k] != seq[k - 1])
        is_rapid_turn = switches >= 2 and len(set(seq)) >= 2
        is_overlap = len(active_speakers) >= 2 and (fp.vad_prob >= 0.15 or all(p.asd_score >= 0.48 for p in active_speakers[:2]))

        # Top-2 separation check
        top2_separated = False
        if len(persons) >= 2:
            b1 = _person_anchor(persons[0])
            b2 = _person_anchor(persons[1])
            span = max(b1.x2, b2.x2) - min(b1.x1, b2.x1)
            sep = abs(b2.cx - b1.cx)
            top2_separated = (span > crop_w * 0.92) or (sep > crop_w * 0.68)

        three_plus_wide = False
        if len(persons) >= 3:
            xs = [_person_anchor(p).cx for p in persons[:3]]
            if (max(xs) - min(xs)) > crop_w * 1.55 and len(active_speakers) >= 2:
                three_plus_wide = True

        # Top foreground HOI object
        top_hoi_obj: TrackedSubject | None = None
        if objects and config.subject_priority != "human_only":
            cand_obj = objects[0]
            if cand_obj.hoi_score >= 0.25 or config.subject_priority == "object_focus":
                top_hoi_obj = cand_obj

        # --- Compute state emission scores ---
        # 0: SINGLE_PRIMARY
        emit[i, STATE_SINGLE_PRIMARY] = 1.25 + 0.85 * config.dominance_bias
        if primary_person is not None and primary_person.is_speaking and not is_overlap:
            emit[i, STATE_SINGLE_PRIMARY] += 0.55

        # 1: REACTION_CUTAWAY
        if listener_reactor is not None:
            speaker_low_intensity = (
                primary_person is None
                or not primary_person.is_speaking
                or fp.vad_prob < 0.45
                or fp.audio_rms < 0.025
            )
            if speaker_low_intensity:
                emit[i, STATE_REACTION_CUTAWAY] = (
                    1.65 + 1.50 * config.reaction_sensitivity + 1.40 * listener_reactor.expression_score
                )
            else:
                emit[i, STATE_REACTION_CUTAWAY] = 0.60 + 0.80 * config.reaction_sensitivity

        # 2: SPLIT_TWO_SPEAKERS
        if len(persons) >= 2:
            s_split = -0.35 + 1.35 * config.split_tendency
            if is_overlap:
                s_split += 2.25
            if is_rapid_turn:
                s_split += 1.75
            if listener_reactor is not None and primary_person is not None and primary_person.is_speaking and fp.vad_prob >= 0.40:
                # High-intensity dominant speaker + listener reaction -> split-screen
                s_split += 1.65 * config.reaction_sensitivity + 1.15
            if not top2_separated and config.director_mode != "split_screen_only":
                s_split -= 1.0
            emit[i, STATE_SPLIT_TWO_SPEAKERS] = s_split

        # 3, 4, 5: HOI states
        if top_hoi_obj is not None:
            if primary_person is not None:
                p_box = _person_anchor(primary_person)
                o_box = top_hoi_obj.bbox
                union_span = max(p_box.x2, o_box.x2) - min(p_box.x1, o_box.x1)
                if union_span <= crop_w * 1.12:
                    emit[i, STATE_HOI_JOINT] = 1.40 + 1.55 * top_hoi_obj.hoi_score
                else:
                    emit[i, STATE_HOI_SPLIT] = (
                        0.75 + 1.75 * top_hoi_obj.hoi_score + 0.70 * config.split_tendency
                    )
            emit[i, STATE_HOI_OBJECT_HERO] = 0.45 + 1.70 * top_hoi_obj.hoi_score
            if config.subject_priority == "object_focus":
                emit[i, STATE_HOI_OBJECT_HERO] += 3.20
            elif config.subject_priority == "human_object_split":
                emit[i, STATE_HOI_SPLIT] += 3.20

        # 6: WIDE_BLUR
        if config.wide_fallback:
            emit[i, STATE_WIDE_BLUR] = 3.25 if three_plus_wide else -2.50
        else:
            emit[i, STATE_WIDE_BLUR] = -1e6

        # Apply Director Mode & Subject Priority constraints
        if not config.enable_split_screen or config.director_mode == "pan_zoom_only":
            emit[i, STATE_SPLIT_TWO_SPEAKERS] = -1e6
            emit[i, STATE_HOI_SPLIT] = -1e6
        elif config.director_mode == "split_screen_only":
            if len(persons) >= 2:
                emit[i, STATE_SPLIT_TWO_SPEAKERS] += 6.0
            elif top_hoi_obj is not None and primary_person is not None:
                emit[i, STATE_HOI_SPLIT] += 6.0
        elif config.director_mode == "speaker_lock":
            emit[i, STATE_SINGLE_PRIMARY] += 8.0
            emit[i, STATE_REACTION_CUTAWAY] = -1e6
            emit[i, STATE_SPLIT_TWO_SPEAKERS] = -1e6
        elif config.director_mode == "reaction_aware" and listener_reactor is not None:
            emit[i, STATE_REACTION_CUTAWAY] += 1.25
            if config.enable_split_screen and len(persons) >= 2:
                emit[i, STATE_SPLIT_TWO_SPEAKERS] += 1.10

        if config.subject_priority == "human_only":
            emit[i, STATE_HOI_JOINT] = -1e6
            emit[i, STATE_HOI_OBJECT_HERO] = -1e6
            emit[i, STATE_HOI_SPLIT] = -1e6

        frame_meta.append(
            {
                "persons": persons,
                "primary_person": primary_person,
                "listener_reactor": listener_reactor,
                "top_hoi_obj": top_hoi_obj,
                "is_overlap": is_overlap,
                "is_rapid_turn": is_rapid_turn,
            }
        )

    # Viterbi decoding with transition penalty for shot stability (Leake et al.)
    trans_pen = 3.2 * max(0.5, min(2.0, fps / 25.0))
    dp = np.zeros((n, NUM_STATES), dtype=np.float64)
    back = np.zeros((n, NUM_STATES), dtype=np.int32)
    dp[0] = emit[0]

    for i in range(1, n):
        for s in range(NUM_STATES):
            scores = dp[i - 1] - trans_pen
            scores[s] = dp[i - 1, s]  # zero penalty to stay in same state
            best_prev = int(np.argmax(scores))
            dp[i, s] = emit[i, s] + float(scores[best_prev])
            back[i, s] = best_prev

    states = [0] * n
    states[n - 1] = int(np.argmax(dp[n - 1]))
    for i in range(n - 2, -1, -1):
        states[i] = int(back[i + 1, states[i + 1]])

    # Build FrameDirectorDecision list + apply SegmentOverrides
    decisions: list[FrameDirectorDecision] = []
    for i, fp in enumerate(shot_frames):
        st = states[i]
        meta_i = frame_meta[i]
        persons: list[TrackedSubject] = meta_i["persons"]  # type: ignore[assignment]
        primary_person: TrackedSubject | None = meta_i["primary_person"]  # type: ignore[assignment]
        listener_reactor: TrackedSubject | None = meta_i["listener_reactor"]  # type: ignore[assignment]
        top_hoi_obj: TrackedSubject | None = meta_i["top_hoi_obj"]  # type: ignore[assignment]

        ov = _find_override(fp.timestamp_sec, config.segment_overrides)
        forced_tid = ov.pin_track_id if (ov and ov.pin_track_id is not None) else config.pinned_track_id
        if ov is not None and ov.mode != "auto":
            if ov.mode == "single":
                st = STATE_SINGLE_PRIMARY
            elif ov.mode == "split":
                st = STATE_SPLIT_TWO_SPEAKERS if len(persons) >= 2 else STATE_HOI_SPLIT
            elif ov.mode == "wide_blur":
                st = STATE_WIDE_BLUR

        if forced_tid is not None:
            forced_trk = next((t for t in fp.tracks if t.track_id == forced_tid), None)
            if forced_trk is not None and st in (STATE_SINGLE_PRIMARY, STATE_REACTION_CUTAWAY):
                primary_person = forced_trk
                st = STATE_SINGLE_PRIMARY

        # Resolve mode, track IDs, active panel flags, and human-readable reason
        if st == STATE_SPLIT_TWO_SPEAKERS and len(persons) >= 2:
            p1, p2 = persons[0], persons[1]
            # Order left-to-right so top/bottom panels remain spatially consistent
            b1 = _person_anchor(p1)
            b2 = _person_anchor(p2)
            if b1.cx > b2.cx:
                p1, p2 = p2, p1
            flags = [
                bool(p1.is_speaking or p1.expression_score >= reaction_thresh),
                bool(p2.is_speaking or p2.expression_score >= reaction_thresh),
            ]
            reason = (
                "Overlap Split"
                if meta_i["is_overlap"]
                else ("Dialogue Split" if meta_i["is_rapid_turn"] else "Reaction Split")
            )
            decisions.append(
                FrameDirectorDecision(
                    state=st,
                    mode="split",
                    primary_track_id=p1.track_id,
                    secondary_track_id=p2.track_id,
                    panel_active_flags=flags,
                    reason=reason,
                )
            )
        elif st == STATE_HOI_SPLIT and primary_person is not None and top_hoi_obj is not None:
            flags = [bool(primary_person.is_speaking), bool(top_hoi_obj.hoi_score >= 0.30)]
            decisions.append(
                FrameDirectorDecision(
                    state=st,
                    mode="split",
                    primary_track_id=primary_person.track_id,
                    secondary_track_id=top_hoi_obj.track_id,
                    panel_active_flags=flags,
                    reason="Presenter + Object Split",
                )
            )
        elif st == STATE_WIDE_BLUR:
            decisions.append(
                FrameDirectorDecision(
                    state=st,
                    mode="wide_blur",
                    primary_track_id=primary_person.track_id if primary_person else None,
                    secondary_track_id=None,
                    panel_active_flags=[],
                    reason="Wide Multi-Subject Blur",
                )
            )
        elif st == STATE_REACTION_CUTAWAY and listener_reactor is not None:
            lbl = listener_reactor.expression_label or "reaction"
            decisions.append(
                FrameDirectorDecision(
                    state=st,
                    mode="single",
                    primary_track_id=listener_reactor.track_id,
                    secondary_track_id=None,
                    panel_active_flags=[True],
                    reason=f"Reaction Cutaway ({lbl})",
                )
            )
        elif st == STATE_HOI_OBJECT_HERO and top_hoi_obj is not None:
            decisions.append(
                FrameDirectorDecision(
                    state=st,
                    mode="single",
                    primary_track_id=top_hoi_obj.track_id,
                    secondary_track_id=None,
                    panel_active_flags=[True],
                    reason=f"Product Focus ({top_hoi_obj.label})",
                )
            )
        elif st == STATE_HOI_JOINT and primary_person is not None and top_hoi_obj is not None:
            decisions.append(
                FrameDirectorDecision(
                    state=st,
                    mode="single",
                    primary_track_id=primary_person.track_id,
                    secondary_track_id=top_hoi_obj.track_id,
                    panel_active_flags=[True],
                    reason=f"Human + {top_hoi_obj.label}",
                )
            )
        else:
            tid = primary_person.track_id if primary_person is not None else (
                top_hoi_obj.track_id if top_hoi_obj is not None else None
            )
            reason = "Pinned Subject" if forced_tid is not None else "Active Speaker"
            decisions.append(
                FrameDirectorDecision(
                    state=STATE_SINGLE_PRIMARY,
                    mode="single",
                    primary_track_id=tid,
                    secondary_track_id=None,
                    panel_active_flags=[True],
                    reason=reason,
                )
            )

    return decisions

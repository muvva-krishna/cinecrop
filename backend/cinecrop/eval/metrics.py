"""Deterministic framing, smoothness, and runtime evaluation metrics."""

from __future__ import annotations

import numpy as np

from cinecrop.planners.base import build_shot_lookup, score_track
from cinecrop.schemas import (
    BBox,
    CameraFrameDecision,
    CropRect,
    EvalMetrics,
    FramePerception,
    ShotSegment,
    TrackedSubject,
)


def _horiz_overlap_ratio(box: BBox, crop: CropRect) -> float:
    """Fraction of box's horizontal span [x1, x2] inside crop [x1, x2]."""
    w = max(1e-6, box.x2 - box.x1)
    inter = max(0.0, min(box.x2, crop.x2) - max(box.x1, crop.x1))
    return float(min(1.0, inter / w))


def _is_box_contained(box: BBox, crops: list[CropRect], min_overlap: float = 0.85) -> bool:
    return any(_horiz_overlap_ratio(box, c) >= min_overlap for c in crops)


def _is_face_clipped(face: BBox, crops: list[CropRect], tol: float = 0.008) -> bool:
    """True if face is not cleanly contained inside any crop (partially or fully cut off)."""
    for c in crops:
        if face.x1 >= c.x1 - tol and face.x2 <= c.x2 + tol:
            return False
    return True


def _pick_primary_track(fp: FramePerception, active_id: int | None) -> TrackedSubject | None:
    if not fp.tracks:
        return None
    if active_id is not None:
        matched = next((t for t in fp.tracks if t.track_id == active_id), None)
        if matched is not None:
            return matched
    return max(fp.tracks, key=lambda t: score_track(t, active_id))


def compute_trajectory_metrics(
    frames: list[FramePerception],
    decisions: list[CameraFrameDecision],
    shots: list[ShotSegment],
    processing_fps: float = 0.0,
    stage_timings_ms: dict[str, float] | None = None,
) -> EvalMetrics:
    """Compute all deterministic framing, smoothness, and runtime metrics."""
    n = min(len(frames), len(decisions))
    if n == 0:
        return EvalMetrics(
            subject_containment_rate=1.0,
            face_clip_rate=0.0,
            active_speaker_capture_rate=1.0,
            rule_of_thirds_alignment=0.5,
            camera_accel_rms=0.0,
            camera_jerk_rms=0.0,
            static_hold_ratio=1.0,
            cut_reset_latency_frames=0.0,
            processing_fps=round(processing_fps, 2),
            stage_timings_ms=stage_timings_ms or {},
        )

    subject_frames = 0
    contained_frames = 0
    face_frames = 0
    clipped_face_frames = 0
    speaker_frames = 0
    captured_speaker_frames = 0
    thirds_scores: list[float] = []

    for i in range(n):
        fp = frames[i]
        dec = decisions[i]
        if not dec.crops:
            continue

        primary = _pick_primary_track(fp, dec.active_track_id)
        if primary is not None:
            subject_frames += 1
            anchor = primary.face_bbox if primary.face_bbox is not None else primary.bbox
            if _is_box_contained(anchor, dec.crops, min_overlap=0.80):
                contained_frames += 1

            # Rule-of-thirds alignment inside primary crop
            best_crop = max(dec.crops, key=lambda c: _horiz_overlap_ratio(anchor, c))
            cw = max(1e-6, best_crop.x2 - best_crop.x1)
            u = float(np.clip((anchor.cx - best_crop.x1) / cw, 0.0, 1.0))
            dist_third = min(abs(u - 1.0 / 3.0), abs(u - 2.0 / 3.0))
            thirds_scores.append(max(0.0, 1.0 - 3.0 * dist_third))

            if primary.face_bbox is not None:
                face_frames += 1
                if _is_face_clipped(primary.face_bbox, dec.crops):
                    clipped_face_frames += 1

        # Active speaker capture
        speakers = [t for t in fp.tracks if t.is_speaking]
        if speakers:
            speaker_frames += 1
            top_spk = max(speakers, key=lambda t: t.asd_score)
            spk_anchor = top_spk.face_bbox if top_spk.face_bbox is not None else top_spk.bbox
            if _is_box_contained(spk_anchor, dec.crops, min_overlap=0.75):
                captured_speaker_frames += 1

    containment_rate = (contained_frames / subject_frames) if subject_frames > 0 else 1.0
    face_clip_rate = (clipped_face_frames / face_frames) if face_frames > 0 else 0.0
    speaker_capture_rate = (
        (captured_speaker_frames / speaker_frames) if speaker_frames > 0 else containment_rate
    )
    thirds_alignment = float(np.mean(thirds_scores)) if thirds_scores else 0.5

    # Intra-shot kinematics
    norm_shots = build_shot_lookup(shots, n)
    vel_diffs: list[np.ndarray] = []
    acc_diffs: list[np.ndarray] = []
    jerk_diffs: list[np.ndarray] = []
    cut_latencies: list[float] = []

    centers = np.array([d.center_x for d in decisions[:n]], dtype=np.float64)

    for sh_idx, sh in enumerate(norm_shots):
        s, e = sh.start_frame, min(n, sh.end_frame)
        seg = centers[s:e]
        if len(seg) >= 2:
            vel_diffs.append(np.abs(np.diff(seg, n=1)))
        if len(seg) >= 3:
            acc_diffs.append(np.diff(seg, n=2))
        if len(seg) >= 4:
            jerk_diffs.append(np.diff(seg, n=3))

        # Cut reset latency for cuts after shot 0
        if sh_idx > 0 and len(seg) > 0:
            fp_cut = frames[s]
            if fp_cut.tracks:
                tgt = _pick_primary_track(fp_cut, None)
                if tgt is not None:
                    anchor = tgt.face_bbox if tgt.face_bbox is not None else tgt.bbox
                    tgt_x = anchor.cx
                    # Clamp target into valid range using first crop width
                    if decisions[s].crops:
                        cw = decisions[s].crops[0].x2 - decisions[s].crops[0].x1
                        tgt_x = float(np.clip(tgt_x, 0.5 * cw, 1.0 - 0.5 * cw))
                    tol = 0.06
                    lat = float(min(25, len(seg)))
                    for k in range(min(25, len(seg))):
                        if abs(seg[k] - tgt_x) <= tol:
                            lat = float(k)
                            break
                    cut_latencies.append(lat)

    if vel_diffs:
        all_v = np.concatenate(vel_diffs)
        static_hold_ratio = float(np.mean(all_v < 1e-3))
    else:
        static_hold_ratio = 1.0

    accel_rms = float(np.sqrt(np.mean(np.concatenate(acc_diffs) ** 2))) if acc_diffs else 0.0
    jerk_rms = float(np.sqrt(np.mean(np.concatenate(jerk_diffs) ** 2))) if jerk_diffs else 0.0
    cut_latency = float(np.mean(cut_latencies)) if cut_latencies else 0.0

    return EvalMetrics(
        subject_containment_rate=round(containment_rate, 4),
        face_clip_rate=round(face_clip_rate, 4),
        active_speaker_capture_rate=round(speaker_capture_rate, 4),
        rule_of_thirds_alignment=round(thirds_alignment, 4),
        camera_accel_rms=round(accel_rms, 6),
        camera_jerk_rms=round(jerk_rms, 6),
        static_hold_ratio=round(static_hold_ratio, 4),
        cut_reset_latency_frames=round(cut_latency, 2),
        processing_fps=round(processing_fps, 2),
        stage_timings_ms={k: round(v, 2) for k, v in (stage_timings_ms or {}).items()},
    )

"""Auto Viral Hook / Highlight Detector scoring audio energy, reactions, dialogue turns, and HOI."""

from __future__ import annotations

import numpy as np

from cinecrop.schemas import (
    CameraFrameDecision,
    FramePerception,
    HighlightClip,
    VideoMeta,
)


def _interval_iou(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    inter = max(0.0, min(a_e, b_e) - max(a_s, b_s))
    union = max(1e-6, (a_e - a_s) + (b_e - b_s) - inter)
    return inter / union


def detect_highlights(
    frames: list[FramePerception],
    decisions: list[CameraFrameDecision],
    meta: VideoMeta,
) -> list[HighlightClip]:
    """Identify top non-overlapping engaging segments suitable for Reels/Shorts."""
    if not frames or meta.duration_sec <= 1.0:
        return []

    duration = float(meta.duration_sec)
    n_sec = max(1, int(np.ceil(duration)))

    audio_bins = np.zeros(n_sec, dtype=np.float64)
    expr_bins = np.zeros(n_sec, dtype=np.float64)
    turn_bins = np.zeros(n_sec, dtype=np.float64)
    hoi_bins = np.zeros(n_sec, dtype=np.float64)
    counts = np.zeros(n_sec, dtype=np.float64)

    prev_spk: int | None = None
    for fp in frames:
        sec_idx = min(n_sec - 1, max(0, int(fp.timestamp_sec)))
        counts[sec_idx] += 1.0

        aud = float(np.clip(0.55 * fp.vad_prob + min(1.0, fp.audio_rms * 8.0) * 0.45, 0.0, 1.0))
        audio_bins[sec_idx] += aud

        persons = [t for t in fp.tracks if t.label == "person"]
        objs = [t for t in fp.tracks if t.label != "person"]

        max_expr = max((t.expression_score for t in persons), default=0.0)
        expr_bins[sec_idx] = max(expr_bins[sec_idx], max_expr)

        max_hoi = max((t.hoi_score for t in objs), default=0.0)
        hoi_bins[sec_idx] = max(hoi_bins[sec_idx], max_hoi)

        spks = [t for t in persons if t.is_speaking or t.asd_score >= 0.45]
        if len(spks) >= 2:
            turn_bins[sec_idx] += 0.6
        if spks:
            top_id = max(spks, key=lambda t: t.asd_score).track_id
            if prev_spk is not None and top_id != prev_spk:
                turn_bins[sec_idx] += 1.0
            prev_spk = top_id

    valid = counts > 0
    audio_bins[valid] /= counts[valid]
    turn_bins = np.clip(turn_bins / 3.0, 0.0, 1.0)

    # Combined per-second engagement score
    sec_scores = 0.35 * audio_bins + 0.30 * expr_bins + 0.20 * turn_bins + 0.15 * hoi_bins

    if duration >= 45.0:
        cand_lengths = [15, 25, 35, 45]
        max_clips = 5
        step = 2
    else:
        short_len = max(3, int(round(duration * 0.35)))
        long_len = max(short_len, min(15, int(round(duration * 0.60))))
        cand_lengths = sorted({short_len, long_len})
        max_clips = 3
        step = 1

    candidates: list[tuple[float, int, int]] = []
    for win_len in cand_lengths:
        if win_len > n_sec:
            continue
        for s in range(0, n_sec - win_len + 1, step):
            e = s + win_len
            avg_s = float(np.mean(sec_scores[s:e]))
            peak_s = float(np.max(sec_scores[s:e]))
            # Reward strong hooks (high average + strong peak)
            hook_score = 0.60 * avg_s + 0.40 * peak_s
            candidates.append((hook_score, s, e))

    if not candidates:
        candidates.append((float(np.mean(sec_scores)), 0, n_sec))

    candidates.sort(key=lambda x: x[0], reverse=True)

    selected: list[HighlightClip] = []
    for sc, s, e in candidates:
        s_sec = float(s)
        e_sec = min(duration, float(e))
        if e_sec - s_sec < 2.0:
            continue
        if any(_interval_iou(s_sec, e_sec, c.start_sec, c.end_sec) >= 0.25 for c in selected):
            continue

        reasons: list[str] = []
        if float(np.mean(audio_bins[s:e])) >= 0.40:
            reasons.append("High Energy Speech")
        if float(np.max(expr_bins[s:e])) >= 0.42:
            reasons.append("Reaction Spike")
        if float(np.mean(turn_bins[s:e])) >= 0.25:
            reasons.append("Fast Back-and-Forth")
        if float(np.max(hoi_bins[s:e])) >= 0.35:
            reasons.append("Product Interaction")
        if not reasons:
            reasons.append("Engaging Moment")

        title = f"Hook #{len(selected) + 1}: {reasons[0]}"
        selected.append(
            HighlightClip(
                clip_id=f"clip_{len(selected) + 1}",
                start_sec=round(s_sec, 2),
                end_sec=round(e_sec, 2),
                score=round(float(np.clip(sc * 100.0, 1.0, 99.9)), 1),
                title=title,
                reasons=reasons,
            )
        )
        if len(selected) >= max_clips:
            break

    return selected

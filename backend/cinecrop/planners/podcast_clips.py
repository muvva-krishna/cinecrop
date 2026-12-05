"""Podcast dead-air silence detection and keep-segment extraction for tight-paced Reels."""

from __future__ import annotations

import numpy as np

from cinecrop.schemas import FramePerception, TimeSegment


def compute_keep_segments(
    frames: list[FramePerception],
    duration_sec: float,
    min_silence_sec: float = 0.65,
    pre_pad_sec: float = 0.12,
    post_pad_sec: float = 0.15,
    min_segment_sec: float = 0.25,
) -> list[TimeSegment]:
    """
    Identify active speech intervals using an adaptive audio noise floor + ASD fallback.

    Returns a list of non-overlapping TimeSegment intervals to keep when jump-cutting silence.
    """
    if not frames or duration_sec <= 0.5:
        return [TimeSegment(start_sec=0.0, end_sec=max(0.1, float(duration_sec)))]

    rms_arr = np.array([float(fp.audio_rms) for fp in frames], dtype=np.float64)
    # Adaptive noise floor from quietest 15% of frames
    noise_floor = max(0.008, float(np.percentile(rms_arr, 15)) * 1.8)

    # If the clip has practically no audio track, keep the whole video gracefully
    if float(np.max(rms_arr)) < 1e-4 and all(fp.vad_prob < 0.05 for fp in frames):
        return [TimeSegment(start_sec=0.0, end_sec=round(float(duration_sec), 3))]

    speech_intervals: list[tuple[float, float]] = []
    in_speech = False
    seg_start = 0.0

    for fp in frames:
        has_active_spk = any(t.label == "person" and t.asd_score >= 0.55 for t in fp.tracks)
        is_speech = (fp.audio_rms >= noise_floor) or (fp.vad_prob >= 0.18) or has_active_spk
        ts = float(fp.timestamp_sec)

        if is_speech and not in_speech:
            in_speech = True
            seg_start = max(0.0, ts - pre_pad_sec)
        elif not is_speech and in_speech:
            in_speech = False
            seg_end = min(float(duration_sec), ts + post_pad_sec)
            if seg_end > seg_start:
                speech_intervals.append((seg_start, seg_end))

    if in_speech:
        speech_intervals.append((seg_start, float(duration_sec)))

    if not speech_intervals:
        return [TimeSegment(start_sec=0.0, end_sec=round(float(duration_sec), 3))]

    # Merge intervals separated by less than min_silence_sec
    merged: list[list[float]] = [[speech_intervals[0][0], speech_intervals[0][1]]]
    for s, e in speech_intervals[1:]:
        if s - merged[-1][1] < min_silence_sec:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    # Drop tiny noise blips shorter than min_segment_sec
    kept = [
        TimeSegment(start_sec=round(s, 3), end_sec=round(e, 3))
        for s, e in merged
        if (e - s) >= min_segment_sec
    ]
    if not kept:
        return [TimeSegment(start_sec=0.0, end_sec=round(float(duration_sec), 3))]

    return kept

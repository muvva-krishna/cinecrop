"""Tests for Preset Modes, Smart Director, Silence Trimming, Dynamic Zoom, HOI, Highlights, and Pro Renderer."""

from __future__ import annotations

import numpy as np

from cinecrop.media.video_io import _compose_frame
from cinecrop.planners import L1OptimalCinematographyPlanner
from cinecrop.planners.highlights import detect_highlights
from cinecrop.planners.podcast_clips import compute_keep_segments
from cinecrop.schemas import (
    BBox,
    CameraFrameDecision,
    CropRect,
    FramePerception,
    PlannerConfig,
    ShotSegment,
    TrackedSubject,
    VideoMeta,
)


def _meta(num_frames: int, fps: float = 25.0) -> VideoMeta:
    return VideoMeta(
        width=1920,
        height=1080,
        fps=fps,
        num_frames=num_frames,
        duration_sec=num_frames / fps,
        has_audio=True,
        video_codec="h264",
        audio_codec="aac",
    )


def _person(
    tid: int,
    cx: float,
    asd: float = 0.0,
    speaking: bool = False,
) -> TrackedSubject:
    return TrackedSubject(
        track_id=tid,
        label="person",
        bbox=BBox(x1=cx - 0.07, y1=0.18, x2=cx + 0.07, y2=0.88),
        face_bbox=BBox(x1=cx - 0.025, y1=0.22, x2=cx + 0.025, y2=0.35),
        conf=0.95,
        asd_score=asd,
        is_speaking=speaking,
    )


def test_preset_modes_podcast_smart_speaker_focus_and_split_cohost() -> None:
    """Verify fixed Preset Modes behave deterministically without tuning sliders."""
    n = 80
    meta = _meta(n)
    shots = [ShotSegment(shot_id=0, start_frame=0, end_frame=n)]

    # Frames 0..39: Speaker 1 dominates; Frames 40..79: Overlap / heated debate
    frames: list[FramePerception] = []
    for i in range(n):
        if i < 40:
            p1 = _person(1, 0.20, asd=0.90, speaking=True)
            p2 = _person(2, 0.80, asd=0.05, speaking=False)
        else:
            p1 = _person(1, 0.20, asd=0.82, speaking=True)
            p2 = _person(2, 0.80, asd=0.80, speaking=True)
        frames.append(
            FramePerception(
                frame_idx=i,
                timestamp_sec=i / 25.0,
                tracks=[p1, p2],
                audio_rms=0.05,
                vad_prob=0.80,
            )
        )

    planner = L1OptimalCinematographyPlanner()

    # 1) podcast_smart: single on #1 early, switches to split on debate overlap
    decs_smart = planner.plan(frames, shots, meta, PlannerConfig(preset_mode="podcast_smart"))
    assert any(d.mode == "single" and d.active_track_id == 1 for d in decs_smart[:35])
    assert any(d.mode == "split" for d in decs_smart[45:])

    # 2) speaker_focus: NEVER splits screen
    decs_focus = planner.plan(frames, shots, meta, PlannerConfig(preset_mode="speaker_focus"))
    assert all(d.mode == "single" for d in decs_focus)

    # 3) split_cohost: always 2-panel split
    decs_cohost = planner.plan(frames, shots, meta, PlannerConfig(preset_mode="split_cohost"))
    assert all(d.mode == "split" and len(d.crops) == 2 for d in decs_cohost)


def test_three_plus_faces_wide_blur_fallback() -> None:
    """Verify 3+ wide active speakers trigger wide_blur fallback in podcast_smart."""
    n = 40
    meta = _meta(n)
    shots = [ShotSegment(shot_id=0, start_frame=0, end_frame=n)]
    frames = [
        FramePerception(
            frame_idx=i,
            timestamp_sec=i / 25.0,
            tracks=[
                _person(1, 0.15, asd=0.82, speaking=True),
                _person(2, 0.50, asd=0.80, speaking=True),
                _person(3, 0.85, asd=0.79, speaking=True),
            ],
            vad_prob=0.75,
            audio_rms=0.05,
        )
        for i in range(n)
    ]

    decs = L1OptimalCinematographyPlanner().plan(
        frames, shots, meta, PlannerConfig(preset_mode="podcast_smart")
    )
    assert all(tr.subject_rank is not None for tr in frames[0].tracks)
    assert any(d.mode == "wide_blur" for d in decs)


def test_dynamic_zoom_zero_face_clipping() -> None:
    """Verify smooth_cinematic, creator_punch_in, and off zoom modes never clip faces."""
    n = 60
    meta = _meta(n)
    shots = [ShotSegment(shot_id=0, start_frame=0, end_frame=n)]
    frames = [
        FramePerception(
            frame_idx=i,
            timestamp_sec=i / 25.0,
            tracks=[_person(1, 0.72, asd=0.90, speaking=True)],
            vad_prob=0.85,
            audio_rms=0.05,
        )
        for i in range(n)
    ]
    planner = L1OptimalCinematographyPlanner()

    for style in ("smooth_cinematic", "creator_punch_in", "off"):
        cfg = PlannerConfig(
            preset_mode=None,
            director_mode="pan_zoom_only",
            zoom_style=style,  # type: ignore[arg-type]
            max_zoom=1.30,
        )
        decs = planner.plan(frames, shots, meta, cfg)
        for fp, d in zip(frames, decs):
            assert 1.0 <= d.zoom_scale <= 1.301
            if style == "off":
                assert d.zoom_scale == 1.0
            face = fp.tracks[0].face_bbox
            assert face is not None
            crop = d.crops[0]
            assert face.x1 >= crop.x1 - 0.005
            assert face.x2 <= crop.x2 + 0.005


def test_product_demo_hoi_and_clutter_filtering() -> None:
    """Verify product_demo frames foreground HOI objects while ignoring clutter."""
    n = 30
    meta = _meta(n)
    shots = [ShotSegment(shot_id=0, start_frame=0, end_frame=n)]
    frames = []
    for i in range(n):
        p = _person(1, 0.25, asd=0.75, speaking=True)
        chair = TrackedSubject(
            track_id=10,
            label="chair",
            bbox=BBox(x1=0.60, y1=0.40, x2=0.80, y2=0.90),
            conf=0.9,
            hoi_score=0.03,
        )
        bottle = TrackedSubject(
            track_id=11,
            label="bottle",
            bbox=BBox(x1=0.70, y1=0.35, x2=0.82, y2=0.65),
            conf=0.92,
            hoi_score=0.85,
        )
        frames.append(FramePerception(frame_idx=i, timestamp_sec=i / 25.0, tracks=[p, chair, bottle]))

    planner = L1OptimalCinematographyPlanner()
    decs_demo = planner.plan(frames, shots, meta, PlannerConfig(preset_mode="product_demo"))
    assert all(d.mode == "split" and d.panel_track_ids == [1, 11] for d in decs_demo)

    decs_smart = planner.plan(frames, shots, meta, PlannerConfig(preset_mode="podcast_smart"))
    assert all(d.active_track_id == 1 and d.mode == "single" for d in decs_smart)


def test_silence_trimmer_and_highlights_and_compositor() -> None:
    """Verify compute_keep_segments, detect_highlights, and _compose_frame."""
    n = 250  # 10s @ 25fps
    meta = _meta(n, fps=25.0)
    frames = []
    decs = []
    for i in range(n):
        ts = i / 25.0
        # Silence gap between 3.0s and 6.0s
        is_quiet = 3.0 <= ts <= 6.0
        frames.append(
            FramePerception(
                frame_idx=i,
                timestamp_sec=ts,
                tracks=[_person(1, 0.5, asd=0.05 if is_quiet else 0.85, speaking=not is_quiet)],
                vad_prob=0.0 if is_quiet else 0.85,
                audio_rms=0.001 if is_quiet else 0.05,
            )
        )
        decs.append(
            CameraFrameDecision(
                frame_idx=i,
                mode="single",
                crops=[CropRect(x1=0.3, y1=0.0, x2=0.7, y2=1.0)],
                center_x=0.5,
            )
        )

    segs = compute_keep_segments(frames, duration_sec=10.0)
    assert len(segs) == 2
    assert segs[0].end_sec < 3.5
    assert segs[1].start_sec > 5.5

    clips = detect_highlights(frames, decs, meta)
    assert len(clips) >= 1
    assert clips[0].end_sec > clips[0].start_sec
    assert clips[0].score > 0.0

    dummy = np.full((720, 1280, 3), 120, dtype=np.uint8)
    out_wb = _compose_frame(
        dummy,
        CameraFrameDecision(
            frame_idx=0,
            mode="wide_blur",
            crops=[CropRect(x1=0.0, y1=0.0, x2=1.0, y2=1.0)],
            center_x=0.5,
        ),
        1080,
        1920,
    )
    assert out_wb.shape == (1920, 1080, 3)

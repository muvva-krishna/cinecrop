"""Comprehensive tests for Smart Director, Dynamic Zoom, HOI, Highlights, Pro Renderer, and Re-plan API."""

from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient

from cinecrop.api.app import app
from cinecrop.media.video_io import _compose_frame
from cinecrop.planners import L1OptimalCinematographyPlanner
from cinecrop.planners.highlights import detect_highlights
from cinecrop.schemas import (
    BBox,
    CameraFrameDecision,
    CropRect,
    FramePerception,
    PlannerConfig,
    SegmentOverride,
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
    expr: float = 0.0,
    expr_lbl: str | None = None,
) -> TrackedSubject:
    return TrackedSubject(
        track_id=tid,
        label="person",
        bbox=BBox(x1=cx - 0.07, y1=0.18, x2=cx + 0.07, y2=0.88),
        face_bbox=BBox(x1=cx - 0.025, y1=0.22, x2=cx + 0.025, y2=0.35),
        conf=0.95,
        asd_score=asd,
        is_speaking=speaking,
        expression_score=expr,
        expression_label=expr_lbl,
    )


def test_smart_director_reaction_cutaway_vs_split_and_modes() -> None:
    """Verify dominant speaker holds single shot, reaction triggers cutaway or split, and mode flags work."""
    n = 90
    meta = _meta(n)
    shots = [ShotSegment(shot_id=0, start_frame=0, end_frame=n)]

    # Frames 0..49: Speaker 1 dominates; Frames 50..89: Speaker 2 makes big surprise expression while Speaker 1 talks loudly
    frames: list[FramePerception] = []
    for i in range(n):
        p1 = _person(1, 0.20, asd=0.88, speaking=True)
        if i >= 50:
            p2 = _person(2, 0.80, asd=0.05, speaking=False, expr=0.88, expr_lbl="surprise")
            vad = 0.80
            rms = 0.05
        else:
            p2 = _person(2, 0.80, asd=0.05, speaking=False, expr=0.05)
            vad = 0.70
            rms = 0.04
        frames.append(
            FramePerception(
                frame_idx=i,
                timestamp_sec=i / 25.0,
                tracks=[p1, p2],
                audio_rms=rms,
                vad_prob=vad,
            )
        )

    planner = L1OptimalCinematographyPlanner()

    # 1) auto_director: should hold single on #1 early, then switch to split when #2 reacts during high-intensity speech
    decs_auto = planner.plan(frames, shots, meta, PlannerConfig(director_mode="auto_director"))
    assert any(d.mode == "single" and d.active_track_id == 1 for d in decs_auto[:45])
    assert any(d.mode == "split" for d in decs_auto[55:])

    # 2) pan_zoom_only: NEVER emits split
    decs_pz = planner.plan(frames, shots, meta, PlannerConfig(director_mode="pan_zoom_only"))
    assert all(d.mode == "single" for d in decs_pz)

    # 3) split_screen_only: always emits split
    decs_sp = planner.plan(frames, shots, meta, PlannerConfig(director_mode="split_screen_only"))
    assert all(d.mode == "split" for d in decs_sp)

    # 4) speaker_lock on #2: always tracks #2
    decs_lock = planner.plan(
        frames, shots, meta, PlannerConfig(director_mode="speaker_lock", pinned_track_id=2)
    )
    assert all(d.mode == "single" and d.active_track_id == 2 for d in decs_lock)

    # 5) segment_overrides: force wide_blur on [1.0, 2.0]s
    decs_ov = planner.plan(
        frames,
        shots,
        meta,
        PlannerConfig(
            director_mode="auto_director",
            segment_overrides=[SegmentOverride(start_sec=1.0, end_sec=2.0, mode="wide_blur")],
        ),
    )
    assert all(d.mode == "wide_blur" for d in decs_ov[26:50])


def test_three_plus_faces_ranking_and_wide_blur_fallback() -> None:
    """Verify 3+ wide active speakers trigger wide_blur fallback when wide_fallback=True."""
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
        frames, shots, meta, PlannerConfig(director_mode="auto_director", wide_fallback=True)
    )
    assert all(tr.subject_rank is not None for tr in frames[0].tracks)
    assert any(d.mode == "wide_blur" for d in decs)


def test_dynamic_zoom_styles_and_zero_face_clipping() -> None:
    """Verify smooth_cinematic, creator_punch_in, and off zoom modes respect max_zoom and never clip face."""
    n = 60
    meta = _meta(n)
    shots = [ShotSegment(shot_id=0, start_frame=0, end_frame=n)]
    frames = [
        FramePerception(
            frame_idx=i,
            timestamp_sec=i / 25.0,
            tracks=[_person(1, 0.72, asd=0.90, speaking=True, expr=0.60 if i > 30 else 0.0)],
            vad_prob=0.85,
            audio_rms=0.05,
        )
        for i in range(n)
    ]
    planner = L1OptimalCinematographyPlanner()

    for style in ("smooth_cinematic", "creator_punch_in", "off"):
        cfg = PlannerConfig(
            director_mode="pan_zoom_only",
            zoom_style=style,  # type: ignore[arg-type]
            max_zoom=1.35,
        )
        decs = planner.plan(frames, shots, meta, cfg)
        for fp, d in zip(frames, decs):
            assert 1.0 <= d.zoom_scale <= 1.351
            if style == "off":
                assert d.zoom_scale == 1.0
            face = fp.tracks[0].face_bbox
            assert face is not None
            crop = d.crops[0]
            assert face.x1 >= crop.x1 - 0.005
            assert face.x2 <= crop.x2 + 0.005


def test_hoi_clutter_ignored_and_object_priorities() -> None:
    """Verify clutter objects are ignored while foreground HOI objects work across subject_priority modes."""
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
    decs_obj = planner.plan(frames, shots, meta, PlannerConfig(subject_priority="object_focus"))
    assert all(d.active_track_id == 11 for d in decs_obj)

    decs_split = planner.plan(frames, shots, meta, PlannerConfig(subject_priority="human_object_split"))
    assert all(d.mode == "split" and d.panel_track_ids == [1, 11] for d in decs_split)

    decs_human = planner.plan(frames, shots, meta, PlannerConfig(subject_priority="human_only"))
    assert all(d.active_track_id == 1 and d.mode == "single" for d in decs_human)


def test_highlights_and_pro_frame_compositing() -> None:
    """Verify detect_highlights and _compose_frame (wide_blur, split active border)."""
    n = 250
    meta = _meta(n, fps=25.0)
    frames = []
    decs = []
    for i in range(n):
        expr = 0.85 if 100 <= i <= 140 else 0.05
        frames.append(
            FramePerception(
                frame_idx=i,
                timestamp_sec=i / 25.0,
                tracks=[_person(1, 0.5, asd=0.8, speaking=True, expr=expr)],
                vad_prob=0.8 if 100 <= i <= 160 else 0.2,
                audio_rms=0.05 if 100 <= i <= 160 else 0.01,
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

    out_sp = _compose_frame(
        dummy,
        CameraFrameDecision(
            frame_idx=0,
            mode="split",
            crops=[
                CropRect(x1=0.1, y1=0.0, x2=0.5, y2=1.0),
                CropRect(x1=0.5, y1=0.0, x2=0.9, y2=1.0),
            ],
            center_x=0.5,
            panel_active_flags=[True, False],
        ),
        540,
        960,
        split_active_border=True,
    )
    assert out_sp.shape == (960, 540, 3)


def test_api_replan_and_export_clip_e2e() -> None:
    """Verify POST /api/jobs/{id}/replan and POST /api/jobs/{id}/export-clip."""
    client = TestClient(app)

    r_create = client.post(
        "/api/jobs",
        data={
            "sample_id": "two_speaker_talk",
            "director_mode": "auto_director",
            "zoom_style": "smooth_cinematic",
            "export_resolution": "standard",
        },
    )
    assert r_create.status_code in (200, 201), r_create.text
    job_id = r_create.json()["job_id"]

    deadline = time.time() + 120.0
    status_data = {}
    while time.time() < deadline:
        r_poll = client.get(f"/api/jobs/{job_id}")
        status_data = r_poll.json()
        if status_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    assert status_data.get("status") == "completed", status_data

    # Instant re-plan to pan_zoom_only + creator_punch_in
    r_replan = client.post(
        f"/api/jobs/{job_id}/replan",
        json={
            "planner": "l1_optimal",
            "asd_mode": "light_asd",
            "aspect_ratio": "9:16",
            "enable_split_screen": False,
            "director_mode": "pan_zoom_only",
            "zoom_style": "creator_punch_in",
            "max_zoom": 1.3,
        },
    )
    assert r_replan.status_code == 200, r_replan.text
    rep_json = r_replan.json()
    assert rep_json["status"] == "completed"
    decs = rep_json["analysis"]["trajectories"]["l1_optimal"]["decisions"]
    assert all(d["mode"] == "single" for d in decs)

    # Export a highlight clip
    r_clip = client.post(
        f"/api/jobs/{job_id}/export-clip",
        json={"start_sec": 0.5, "end_sec": 3.0, "clip_id": "hook_test"},
    )
    assert r_clip.status_code == 200, r_clip.text
    clip_url = r_clip.json()["clip_url"]
    r_dl = client.get(clip_url)
    assert r_dl.status_code == 200
    assert len(r_dl.content) > 5_000

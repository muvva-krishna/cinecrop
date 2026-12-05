"""Synthetic 2D tests for ByteTrackMOT occlusion persistence and L1OptimalCinematographyPlanner."""

from __future__ import annotations

import time

import numpy as np

from cinecrop.eval.metrics import compute_trajectory_metrics
from cinecrop.perception.detector import Detection
from cinecrop.perception.tracker import ByteTrackMOT
from cinecrop.planners import (
    CenterCropPlanner,
    L1OptimalCinematographyPlanner,
    RawTrackerPlanner,
)
from cinecrop.schemas import (
    BBox,
    FramePerception,
    PlannerConfig,
    ShotSegment,
    TrackedSubject,
    VideoMeta,
)


def _make_meta(num_frames: int, fps: float = 25.0) -> VideoMeta:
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


def test_bytetrack_id_persistence_across_occlusion() -> None:
    """Verify ByteTrackMOT preserves track_id across a brief occlusion gap."""
    tracker = ByteTrackMOT(max_lost_frames=10)
    vx = 0.015

    # Phase 1: 6 frames of steady rightward motion
    initial_ids: list[int] = []
    for f in range(6):
        cx = 0.20 + f * vx
        det = Detection(
            label="person",
            bbox=BBox(x1=cx - 0.06, y1=0.20, x2=cx + 0.06, y2=0.80),
            face_bbox=BBox(x1=cx - 0.025, y1=0.22, x2=cx + 0.025, y2=0.34),
            conf=0.9,
        )
        tracks = tracker.update([det], frame_bgr=None)
        assert len(tracks) == 1
        initial_ids.append(tracks[0].track_id)

    assert len(set(initial_ids)) == 1
    expected_id = initial_ids[0]

    # Phase 2: 3 frames of complete occlusion (0 detections)
    for _ in range(3):
        tracks = tracker.update([], frame_bgr=None)
        assert tracks == []

    # Phase 3: Subject reappears along predicted trajectory
    for f in range(9, 14):
        cx = 0.20 + f * vx
        det = Detection(
            label="person",
            bbox=BBox(x1=cx - 0.06, y1=0.20, x2=cx + 0.06, y2=0.80),
            face_bbox=BBox(x1=cx - 0.025, y1=0.22, x2=cx + 0.025, y2=0.34),
            conf=0.9,
        )
        tracks = tracker.update([det], frame_bgr=None)
        assert len(tracks) == 1
        assert tracks[0].track_id == expected_id


def test_l1_planner_inclusion_smoothness_and_containment() -> None:
    """Verify L1 planner avoids face slicing, beats RawTracker on jerk/accel, and beats CenterCrop on containment."""
    num_frames = 120
    meta = _make_meta(num_frames)
    shots = [ShotSegment(shot_id=0, start_frame=0, end_frame=num_frames)]
    cfg = PlannerConfig(aspect_ratio="9:16", enable_split_screen=False)

    rng = np.random.default_rng(123)
    frames: list[FramePerception] = []
    for i in range(num_frames):
        # Off-center oscillating subject with realistic detector jitter
        cx = float(np.clip(0.74 + 0.08 * np.sin(2.0 * np.pi * i / 45.0) + rng.normal(0.0, 0.008), 0.15, 0.88))
        person_box = BBox(x1=cx - 0.08, y1=0.18, x2=cx + 0.08, y2=0.88)
        face_box = BBox(x1=cx - 0.03, y1=0.20, x2=cx + 0.03, y2=0.33)
        frames.append(
            FramePerception(
                frame_idx=i,
                timestamp_sec=i / 25.0,
                tracks=[
                    TrackedSubject(
                        track_id=1,
                        label="person",
                        bbox=person_box,
                        face_bbox=face_box,
                        conf=0.95,
                        asd_score=0.92,
                        is_speaking=True,
                    )
                ],
            )
        )

    l1_dec = L1OptimalCinematographyPlanner().plan(frames, shots, meta, cfg)
    raw_dec = RawTrackerPlanner().plan(frames, shots, meta, cfg)
    center_dec = CenterCropPlanner().plan(frames, shots, meta, cfg)

    l1_metrics = compute_trajectory_metrics(frames, l1_dec, shots)
    raw_metrics = compute_trajectory_metrics(frames, raw_dec, shots)
    center_metrics = compute_trajectory_metrics(frames, center_dec, shots)

    # Soft inclusion bounds: zero face clipping
    assert l1_metrics.face_clip_rate == 0.0
    for fp, dec in zip(frames, l1_dec):
        face = fp.tracks[0].face_bbox
        assert face is not None
        crop = dec.crops[0]
        assert face.x1 >= crop.x1 - 0.005
        assert face.x2 <= crop.x2 + 0.005

    # Strictly lower camera jerk & accel than RawTrackerPlanner
    assert l1_metrics.camera_jerk_rms < raw_metrics.camera_jerk_rms
    assert l1_metrics.camera_accel_rms < raw_metrics.camera_accel_rms

    # Strictly higher subject containment than CenterCropPlanner
    assert l1_metrics.subject_containment_rate > center_metrics.subject_containment_rate
    assert l1_metrics.subject_containment_rate >= 0.98


def test_l1_planner_activates_split_screen_on_wide_two_speakers() -> None:
    """Verify adaptive 2-speaker split-screen activates when two speakers are far apart."""
    num_frames = 40
    meta = _make_meta(num_frames)
    shots = [ShotSegment(shot_id=0, start_frame=0, end_frame=num_frames)]
    cfg = PlannerConfig(aspect_ratio="9:16", enable_split_screen=True)

    frames: list[FramePerception] = []
    for i in range(num_frames):
        t1 = TrackedSubject(
            track_id=1,
            label="person",
            bbox=BBox(x1=0.08, y1=0.20, x2=0.24, y2=0.85),
            face_bbox=BBox(x1=0.13, y1=0.22, x2=0.19, y2=0.35),
            conf=0.95,
            asd_score=0.90,
            is_speaking=True,
        )
        t2 = TrackedSubject(
            track_id=2,
            label="person",
            bbox=BBox(x1=0.76, y1=0.20, x2=0.92, y2=0.85),
            face_bbox=BBox(x1=0.81, y1=0.22, x2=0.87, y2=0.35),
            conf=0.95,
            asd_score=0.88,
            is_speaking=True,
        )
        frames.append(FramePerception(frame_idx=i, timestamp_sec=i / 25.0, tracks=[t1, t2]))

    decisions = L1OptimalCinematographyPlanner().plan(frames, shots, meta, cfg)
    split_frames = [d for d in decisions if d.mode == "split"]
    assert len(split_frames) >= 25
    for d in split_frames:
        assert len(d.crops) == 2


def test_l1_planner_3600_frame_shot_performance() -> None:
    """Verify sparse LP solves a 3,600-frame shot in under 2.0 seconds."""
    n = 3600
    t = np.linspace(0.0, 12.0, n)
    targets = np.clip(0.5 + 0.25 * np.sin(t), 0.2, 0.8)
    box_lefts = targets - 0.04
    box_rights = targets + 0.04
    has_subject = np.ones(n, dtype=bool)

    planner = L1OptimalCinematographyPlanner()
    t0 = time.perf_counter()
    sol = planner.solve_shot_lp(
        targets=targets,
        box_lefts=box_lefts,
        box_rights=box_rights,
        has_subject=has_subject,
        crop_w=9.0 / 16.0 * (9.0 / 16.0),
    )
    elapsed = time.perf_counter() - t0

    assert sol.shape == (n,)
    assert np.all(np.isfinite(sol))
    assert elapsed < 2.0, f"3600-frame LP took {elapsed:.3f}s (>= 2.0s)"

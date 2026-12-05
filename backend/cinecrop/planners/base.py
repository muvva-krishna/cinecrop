"""Abstract CameraPlanner interface, target priority scoring, and crop geometry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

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

ASPECT_RATIOS: dict[str, float] = {
    "9:16": 9.0 / 16.0,
    "4:5": 4.0 / 5.0,
    "1:1": 1.0,
}


def compute_crop_dims(
    src_w: int,
    src_h: int,
    aspect_ratio: str = "9:16",
    split_panel: bool = False,
) -> tuple[float, float]:
    """Return normalized (crop_w, crop_h) in [0, 1] preserving target aspect ratio without distortion."""
    src_ar = max(1e-6, float(src_w) / max(1, int(src_h)))
    target_ar = ASPECT_RATIOS.get(aspect_ratio, 9.0 / 16.0)
    if split_panel:
        # Stacked top/bottom half-panels have double the width-to-height ratio
        target_ar *= 2.0

    if src_ar >= target_ar:
        crop_h = 1.0
        crop_w = min(1.0, target_ar / src_ar)
    else:
        crop_w = 1.0
        crop_h = min(1.0, src_ar / target_ar)
    return float(crop_w), float(crop_h)


def clamp_center_x(center_x: float, crop_w: float) -> float:
    """Clamp horizontal crop center so [x - w/2, x + w/2] stays in [0, 1]."""
    half_w = 0.5 * crop_w
    if half_w >= 0.5:
        return 0.5
    return float(max(half_w, min(1.0 - half_w, center_x)))


def make_crop_rect(
    center_x: float,
    crop_w: float,
    crop_h: float = 1.0,
    center_y: float = 0.5,
) -> CropRect:
    """Construct a clamped normalized CropRect from center and dimensions."""
    cx = clamp_center_x(center_x, crop_w)
    half_h = 0.5 * crop_h
    cy = 0.5 if half_h >= 0.5 else float(max(half_h, min(1.0 - half_h, center_y)))
    x1 = max(0.0, cx - 0.5 * crop_w)
    x2 = min(1.0, x1 + crop_w)
    y1 = max(0.0, cy - half_h)
    y2 = min(1.0, y1 + crop_h)
    return CropRect(
        x1=round(x1, 5),
        y1=round(y1, 5),
        x2=round(x2, 5),
        y2=round(y2, 5),
    )


@dataclass(frozen=True)
class TargetObservation:
    """Resolved per-frame framing target and bounding interval."""

    center_x: float
    center_y: float
    box_left: float
    box_right: float
    track_id: int | None
    priority: float
    is_speaking: bool
    has_subject: bool


def _subject_anchor_box(track: TrackedSubject) -> BBox:
    """Return the primary framing box (face_bbox if available, else body/object bbox)."""
    return track.face_bbox if track.face_bbox is not None else track.bbox


def score_track(track: TrackedSubject, prev_active_id: int | None = None) -> float:
    """Compute target priority combining ASD, face/person prominence, and track hysteresis."""
    is_person = track.label == "person"
    ref = _subject_anchor_box(track)
    area = float(max(0.0, min(1.0, ref.w * ref.h)))
    area_term = min(1.0, area * 12.0)
    center_term = max(0.0, 1.0 - 0.5 * abs(ref.cx - 0.5))

    score = 0.0
    if is_person:
        score += 1.0
    else:
        score += 0.35

    if track.face_bbox is not None:
        score += 0.45

    score += 2.2 * float(max(0.0, min(1.0, track.asd_score)))
    if track.is_speaking:
        score += 1.25

    score += 0.55 * area_term + 0.20 * center_term + 0.15 * float(track.conf)

    if prev_active_id is not None and track.track_id == prev_active_id:
        score += 0.30

    return float(score)


def select_frame_target(
    frame: FramePerception,
    prev_active_id: int | None = None,
    fallback_cx: float = 0.5,
) -> TargetObservation:
    """Select the highest-priority subject (or motion fallback) for a single frame."""
    if frame.tracks:
        best = max(frame.tracks, key=lambda t: score_track(t, prev_active_id))
        pri = score_track(best, prev_active_id)
        anchor = _subject_anchor_box(best)
        # Pad face box slightly so soft inclusion leaves comfortable cheek/ear margin
        pad = 0.12 * anchor.w if best.face_bbox is not None else 0.04 * anchor.w
        box_left = max(0.0, anchor.x1 - pad)
        box_right = min(1.0, anchor.x2 + pad)
        return TargetObservation(
            center_x=float(anchor.cx),
            center_y=float(anchor.cy),
            box_left=float(box_left),
            box_right=float(box_right),
            track_id=best.track_id,
            priority=pri,
            is_speaking=bool(best.is_speaking),
            has_subject=True,
        )

    if frame.motion_centroid is not None and frame.motion_conf > 0.10:
        mx, my = frame.motion_centroid
        return TargetObservation(
            center_x=float(max(0.0, min(1.0, mx))),
            center_y=float(max(0.0, min(1.0, my))),
            box_left=float(max(0.0, mx - 0.05)),
            box_right=float(min(1.0, mx + 0.05)),
            track_id=None,
            priority=0.25 * float(frame.motion_conf),
            is_speaking=False,
            has_subject=False,
        )

    return TargetObservation(
        center_x=float(fallback_cx),
        center_y=0.5,
        box_left=float(max(0.0, fallback_cx - 0.05)),
        box_right=float(min(1.0, fallback_cx + 0.05)),
        track_id=None,
        priority=0.0,
        is_speaking=False,
        has_subject=False,
    )


def build_shot_lookup(shots: list[ShotSegment], num_frames: int) -> list[ShotSegment]:
    """Ensure shots cover [0, num_frames) cleanly in ascending order."""
    if num_frames <= 0:
        return []
    if not shots:
        return [ShotSegment(shot_id=0, start_frame=0, end_frame=num_frames)]
    ordered = sorted(shots, key=lambda s: s.start_frame)
    normalized: list[ShotSegment] = []
    cursor = 0
    for idx, sh in enumerate(ordered):
        s = max(cursor, min(num_frames, sh.start_frame))
        e = max(s, min(num_frames, sh.end_frame))
        if e > s:
            normalized.append(ShotSegment(shot_id=idx, start_frame=s, end_frame=e))
            cursor = e
    if not normalized:
        return [ShotSegment(shot_id=0, start_frame=0, end_frame=num_frames)]
    if normalized[-1].end_frame < num_frames:
        last = normalized[-1]
        normalized[-1] = ShotSegment(
            shot_id=last.shot_id,
            start_frame=last.start_frame,
            end_frame=num_frames,
        )
    return normalized


class CameraPlanner(ABC):
    """Abstract base class for virtual camera trajectory planners."""

    name: str = "base"

    @abstractmethod
    def plan(
        self,
        frames: list[FramePerception],
        shots: list[ShotSegment],
        meta: VideoMeta,
        config: PlannerConfig,
    ) -> list[CameraFrameDecision]:
        """Generate per-frame CameraFrameDecision list matching len(frames)."""

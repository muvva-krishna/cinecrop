"""Pydantic v2 data contracts shared across perception, planners, eval, and API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class VideoMeta(BaseModel):
    """Probed metadata for an input video file."""

    width: int
    height: int
    fps: float
    num_frames: int
    duration_sec: float
    has_audio: bool
    video_codec: str
    audio_codec: str | None = None


class BBox(BaseModel):
    """Normalized [0, 1] bounding box."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)


class TrackedSubject(BaseModel):
    """A tracked person, face, or COCO object in a single frame."""

    track_id: int
    label: str
    bbox: BBox
    face_bbox: BBox | None = None
    conf: float = 1.0
    asd_score: float = 0.0
    is_speaking: bool = False
    dominance_score: float = 0.0
    hoi_score: float = 0.0
    subject_rank: int | None = None


class FramePerception(BaseModel):
    """Per-frame perception outputs (tracks, audio VAD/RMS, optional motion & attention)."""

    frame_idx: int
    timestamp_sec: float
    tracks: list[TrackedSubject]
    audio_rms: float = 0.0
    vad_prob: float = 0.0
    motion_centroid: tuple[float, float] | None = None
    motion_conf: float = 0.0
    attention_grid: list[list[float]] | None = None


class ShotSegment(BaseModel):
    """Frame-accurate shot boundary [start_frame, end_frame)."""

    shot_id: int
    start_frame: int
    end_frame: int


class CropRect(BaseModel):
    """Normalized [0, 1] crop rectangle in source video coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float


class TimeSegment(BaseModel):
    """Kept time interval [start_sec, end_sec] in source video coordinates."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)


PresetMode = Literal["podcast_smart", "speaker_focus", "split_cohost", "product_demo"]
ClipMode = Literal["full", "remove_silence", "best_moments", "custom_trim"]


class SegmentOverride(BaseModel):
    """User-specified framing override for a time range [start_sec, end_sec]."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    mode: Literal["auto", "single", "split", "wide_blur"] = "auto"
    pin_track_id: int | None = None


class HighlightClip(BaseModel):
    """Detected viral hook / highlight segment in the video."""

    clip_id: str
    start_sec: float
    end_sec: float
    score: float
    title: str
    reasons: list[str] = Field(default_factory=list)


class CameraFrameDecision(BaseModel):
    """Virtual camera framing decision for a single frame."""

    frame_idx: int
    mode: Literal["single", "split", "wide_blur"]
    crops: list[CropRect]
    center_x: float
    center_y: float = 0.5
    zoom_scale: float = 1.0
    active_track_id: int | None = None
    director_reason: str | None = None
    panel_track_ids: list[int | None] = Field(default_factory=list)
    panel_active_flags: list[bool] = Field(default_factory=list)


class PlannerConfig(BaseModel):
    """Configuration for a reframing pipeline run."""

    planner: Literal["center_crop", "raw_tracker", "kalman_deadband", "l1_optimal"] = "l1_optimal"
    asd_mode: Literal["light_asd", "heuristic"] = "light_asd"
    aspect_ratio: Literal["9:16", "4:5", "1:1"] = "9:16"
    preset_mode: PresetMode | None = "podcast_smart"
    clip_mode: ClipMode = "full"
    clip_start_sec: float | None = None
    clip_end_sec: float | None = None
    enable_split_screen: bool = True
    enable_vlm_judge: bool = False
    director_mode: Literal[
        "auto_director",
        "pan_zoom_only",
        "split_screen_only",
        "speaker_lock",
    ] = "auto_director"
    zoom_style: Literal["smooth_cinematic", "creator_punch_in", "off"] = "smooth_cinematic"
    max_zoom: float = Field(default=1.25, ge=1.0, le=1.6)
    subject_priority: Literal[
        "auto_hoi",
        "human_only",
        "object_focus",
        "human_object_split",
    ] = "human_only"
    dominance_bias: float = Field(default=0.65, ge=0.0, le=1.0)
    split_tendency: float = Field(default=0.58, ge=0.0, le=1.0)
    wide_fallback: bool = True
    split_active_border: bool = True
    export_resolution: Literal["standard", "hd_1080p"] = "standard"
    pinned_track_id: int | None = None
    segment_overrides: list[SegmentOverride] = Field(default_factory=list)


class EvalMetrics(BaseModel):
    """Quantitative framing, smoothness, and runtime metrics for a trajectory."""

    subject_containment_rate: float
    face_clip_rate: float
    active_speaker_capture_rate: float
    rule_of_thirds_alignment: float
    camera_accel_rms: float
    camera_jerk_rms: float
    static_hold_ratio: float
    cut_reset_latency_frames: float
    processing_fps: float
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)


class VLMJudgeResult(BaseModel):
    """Structured VLM framing critique and scores."""

    status: Literal["ok", "skipped", "error"]
    model: str | None = None
    project_id: str | None = None
    subject_framing: float | None = None
    headroom_and_clipping: float | None = None
    composition_aesthetics: float | None = None
    context_preservation: float | None = None
    composite_score: float | None = None
    critiques: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


class PlannerTrajectory(BaseModel):
    """Complete trajectory and evaluation metrics for a single planner."""

    planner: str
    decisions: list[CameraFrameDecision]
    metrics: EvalMetrics


class AnalysisPayload(BaseModel):
    """Full analysis payload persisted per job and served to the frontend."""

    job_id: str
    original_filename: str = "video.mp4"
    created_at: str = ""
    meta: VideoMeta
    config: PlannerConfig
    shots: list[ShotSegment]
    frames: list[FramePerception]
    trajectories: dict[str, PlannerTrajectory]
    vlm_judge: VLMJudgeResult | None = None
    highlights: list[HighlightClip] = Field(default_factory=list)
    keep_segments: list[TimeSegment] = Field(default_factory=list)
    trimmed_duration_sec: float | None = None

export type PlannerName =
  | "l1_optimal"
  | "kalman_deadband"
  | "raw_tracker"
  | "center_crop";

export type AsdMode = "light_asd" | "heuristic";
export type AspectRatio = "9:16" | "4:5" | "1:1";
export type DirectorMode =
  | "auto_director"
  | "pan_zoom_only"
  | "split_screen_only"
  | "speaker_lock"
  | "reaction_aware";
export type ZoomStyle = "smooth_cinematic" | "creator_punch_in" | "off";
export type SubjectPriority =
  | "auto_hoi"
  | "human_only"
  | "object_focus"
  | "human_object_split";
export type ExportResolution = "standard" | "hd_1080p";

export interface VideoMeta {
  width: number;
  height: number;
  fps: number;
  num_frames: number;
  duration_sec: number;
  has_audio: boolean;
  video_codec: string;
  audio_codec: string | null;
}

export interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface TrackedSubject {
  track_id: number;
  label: string;
  bbox: BBox;
  face_bbox: BBox | null;
  conf: number;
  asd_score: number;
  is_speaking: boolean;
  expression_score?: number;
  expression_label?: string | null;
  dominance_score?: number;
  hoi_score?: number;
  subject_rank?: number | null;
}

export interface FramePerception {
  frame_idx: number;
  timestamp_sec: number;
  tracks: TrackedSubject[];
  audio_rms: number;
  vad_prob: number;
  motion_centroid: [number, number] | null;
  motion_conf: number;
  attention_grid: number[][] | null;
}

export interface ShotSegment {
  shot_id: number;
  start_frame: number;
  end_frame: number;
}

export interface CropRect {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface SegmentOverride {
  start_sec: number;
  end_sec: number;
  mode: "auto" | "single" | "split" | "wide_blur";
  pin_track_id: number | null;
}

export interface HighlightClip {
  clip_id: string;
  start_sec: number;
  end_sec: number;
  score: number;
  title: string;
  reasons: string[];
}

export interface CameraFrameDecision {
  frame_idx: number;
  mode: "single" | "split" | "wide_blur";
  crops: CropRect[];
  center_x: number;
  center_y?: number;
  zoom_scale?: number;
  active_track_id: number | null;
  director_reason?: string | null;
  panel_track_ids?: (number | null)[];
  panel_active_flags?: boolean[];
}

export interface PlannerConfig {
  planner: PlannerName;
  asd_mode: AsdMode;
  aspect_ratio: AspectRatio;
  enable_split_screen: boolean;
  enable_vlm_judge: boolean;
  director_mode: DirectorMode;
  zoom_style: ZoomStyle;
  max_zoom: number;
  subject_priority: SubjectPriority;
  dominance_bias: number;
  reaction_sensitivity: number;
  split_tendency: number;
  wide_fallback: boolean;
  split_active_border: boolean;
  export_resolution: ExportResolution;
  pinned_track_id: number | null;
  segment_overrides: SegmentOverride[];
}

export interface EvalMetrics {
  subject_containment_rate: number;
  face_clip_rate: number;
  active_speaker_capture_rate: number;
  rule_of_thirds_alignment: number;
  camera_accel_rms: number;
  camera_jerk_rms: number;
  static_hold_ratio: number;
  cut_reset_latency_frames: number;
  processing_fps: number;
  stage_timings_ms: Record<string, number>;
}

export interface VLMFrameCritique {
  frame_idx?: number;
  timestamp_sec?: number;
  issue?: string;
  note?: string;
  score?: number;
  [key: string]: unknown;
}

export interface VLMJudgeResult {
  status: "ok" | "skipped" | "error";
  model: string | null;
  project_id: string | null;
  subject_framing: number | null;
  headroom_and_clipping: number | null;
  composition_aesthetics: number | null;
  context_preservation: number | null;
  composite_score: number | null;
  critiques: VLMFrameCritique[];
  usage: Record<string, unknown>;
  reason: string | null;
}

export interface PlannerTrajectory {
  planner: string;
  decisions: CameraFrameDecision[];
  metrics: EvalMetrics;
}

export interface AnalysisPayload {
  job_id: string;
  meta: VideoMeta;
  config: PlannerConfig;
  shots: ShotSegment[];
  frames: FramePerception[];
  trajectories: Record<string, PlannerTrajectory>;
  vlm_judge: VLMJudgeResult | null;
  highlights?: HighlightClip[];
}

export interface HealthStatus {
  status: string;
  ffmpeg: boolean;
  ffprobe: boolean;
  yunet_onnx: boolean;
  yolo_onnx: boolean;
  light_asd_onnx: boolean;
  vertex_adc: boolean;
  gemini_api_key: boolean;
  gcp_project_id: string | null;
  gemini_vlm_model: string | null;
}

export interface SampleClip {
  id: string;
  title: string;
  description?: string;
  category?: string;
  duration_sec?: number;
  width?: number;
  height?: number;
  filename?: string;
  video_url: string;
}

export interface JobStatus {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  stage: string;
  progress: number;
  message: string;
  error?: string | null;
  config: PlannerConfig;
  original_url: string;
  reframed_url: string | null;
  analysis_url: string | null;
}

export interface JobEvent {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  stage: string;
  progress: number;
  message: string;
  error?: string | null;
}

export interface BenchmarkClipRow {
  sample_id: string;
  title?: string;
  planner: string;
  asd_mode: string;
  metrics: EvalMetrics;
  vlm_judge?: VLMJudgeResult | null;
}

export interface BenchmarkSummaryRow {
  planner: string;
  asd_mode: string;
  subject_containment_rate: number;
  face_clip_rate: number;
  active_speaker_capture_rate: number;
  rule_of_thirds_alignment: number;
  camera_accel_rms: number;
  camera_jerk_rms: number;
  static_hold_ratio: number;
  cut_reset_latency_frames: number;
  processing_fps: number;
  stage_timings_ms: Record<string, number>;
}

export interface BenchmarkReport {
  generated_at?: string;
  clips?: BenchmarkClipRow[];
  summary?: BenchmarkSummaryRow[];
  asd_comparison?: Record<string, unknown>;
  vlm_summary?: VLMJudgeResult | null;
  [key: string]: unknown;
}

export interface ModelCard {
  name?: string;
  architecture?: string;
  source?: string;
  license?: string;
  input_shape?: Record<string, unknown> | string;
  output_shape?: Record<string, unknown> | string;
  parameters?: number;
  onnx_size_mb?: number;
  pytorch_onnx_max_abs_diff?: number;
  [key: string]: unknown;
}

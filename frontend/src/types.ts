export type PlannerName =
  | "l1_optimal"
  | "kalman_deadband"
  | "raw_tracker"
  | "center_crop";

export type AsdMode = "light_asd" | "heuristic";
export type AspectRatio = "9:16" | "4:5" | "1:1";
export type ExportResolution = "standard" | "hd_1080p";
export type PresetMode =
  | "podcast_smart"
  | "speaker_focus"
  | "split_cohost"
  | "product_demo";
export type ClipMode =
  | "full"
  | "remove_silence"
  | "best_moments"
  | "custom_trim";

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

export interface TimeSegment {
  start_sec: number;
  end_sec: number;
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
  preset_mode: PresetMode | null;
  clip_mode: ClipMode;
  clip_start_sec: number | null;
  clip_end_sec: number | null;
  export_resolution: ExportResolution;
  pinned_track_id: number | null;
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

export interface PlannerTrajectory {
  planner: string;
  decisions: CameraFrameDecision[];
  metrics: EvalMetrics;
}

export interface AnalysisPayload {
  job_id: string;
  original_filename: string;
  created_at: string;
  meta: VideoMeta;
  config: PlannerConfig;
  shots: ShotSegment[];
  frames: FramePerception[];
  trajectories: Record<string, PlannerTrajectory>;
  highlights?: HighlightClip[];
  keep_segments?: TimeSegment[];
  trimmed_duration_sec?: number | null;
}

export interface HealthStatus {
  status: string;
  ffmpeg: boolean;
  ffprobe: boolean;
  yunet_onnx: boolean;
  yolo_onnx: boolean;
  light_asd_onnx: boolean;
  mediapipe_available?: boolean;
  hand_landmarker_task?: boolean;
}

export interface PresetMeta {
  id: PresetMode;
  name: string;
  tagline: string;
  description: string;
}

export interface ClipModeMeta {
  id: ClipMode;
  name: string;
  description: string;
}

export interface JobSummary {
  job_id: string;
  original_filename: string;
  created_at: string;
  status: string;
  duration_sec: number;
  trimmed_duration_sec: number | null;
  aspect_ratio: AspectRatio;
  export_resolution: ExportResolution;
  preset_mode: PresetMode | null;
  clip_mode: ClipMode;
  original_url: string;
  reframed_url: string | null;
}

export interface JobStatus {
  job_id: string;
  original_filename?: string;
  created_at?: string;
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

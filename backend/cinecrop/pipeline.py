"""End-to-end CineCrop reframing pipeline: probe -> perception -> ASD -> planners -> render -> eval."""

from __future__ import annotations

import tempfile
import time
import wave
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
import shutil

import numpy as np

from cinecrop.eval.metrics import compute_trajectory_metrics
from cinecrop.eval.vlm_judge import GeminiVLMJudge
from cinecrop.media.video_io import (
    extract_audio_wav,
    iter_video_frames,
    probe_video,
    render_reframed_video,
)
from cinecrop.models.asd_inference import HeuristicASDScorer, LightASDInferencer
from cinecrop.perception.detector import DualStageDetector
from cinecrop.perception.hoi import HOIAnalyzer
from cinecrop.perception.motion import MotionEstimator
from cinecrop.perception.shot_detector import ShotDetector
from cinecrop.perception.tracker import ByteTrackMOT
from cinecrop.planners import get_all_planners
from cinecrop.planners.highlights import detect_highlights
from cinecrop.planners.podcast_clips import compute_keep_segments
from cinecrop.planners.presets import resolve_preset_config
from cinecrop.schemas import (
    AnalysisPayload,
    FramePerception,
    PlannerConfig,
    PlannerTrajectory,
    ShotSegment,
    TimeSegment,
    VideoMeta,
    VLMJudgeResult,
)

ProgressCallback = Callable[[str, float, str], None]


def _load_wav_mono_16k(wav_path: Path) -> np.ndarray | None:
    if not wav_path.is_file():
        return None
    with wave.open(str(wav_path), "rb") as wf:
        n_frames = wf.getnframes()
        if n_frames <= 0:
            return None
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples


def _compute_frame_audio_stats(
    audio_16k: np.ndarray | None,
    frame_idx: int,
    fps: float,
    sample_rate: int = 16000,
    timestamp_sec: float | None = None,
) -> tuple[float, float]:
    if audio_16k is None or audio_16k.size == 0 or fps <= 0:
        return 0.0, 0.0
    samples_per_frame = int(round(sample_rate / fps))
    center = (
        int(round(timestamp_sec * sample_rate))
        if timestamp_sec is not None
        else int(round(frame_idx * (sample_rate / fps)))
    )
    half = max(160, samples_per_frame // 2)
    s = max(0, center - half)
    e = min(int(audio_16k.size), center + half)
    if e <= s:
        return 0.0, 0.0
    seg = audio_16k[s:e]
    rms = float(np.sqrt(np.mean(seg * seg)))
    # Smooth energy-based VAD probability in [0, 1]
    vad = float(np.clip((rms - 0.008) / 0.06, 0.0, 1.0))
    return round(rms, 5), round(vad, 4)


class ReframingPipeline:
    """Orchestrates video perception, ASD, multi-planner optimization, rendering, and evaluation."""

    def __init__(
        self,
        detector: DualStageDetector | None = None,
        shot_detector: ShotDetector | None = None,
        light_asd: LightASDInferencer | None = None,
        heuristic_asd: HeuristicASDScorer | None = None,
        vlm_judge: GeminiVLMJudge | None = None,
    ) -> None:
        self._detector = detector
        self._shot_detector = shot_detector or ShotDetector()
        self._light_asd = light_asd
        self._heuristic_asd = heuristic_asd or HeuristicASDScorer()
        self._hoi_analyzer = HOIAnalyzer()
        self._vlm_judge = vlm_judge or GeminiVLMJudge()

    def _get_detector(self) -> DualStageDetector:
        if self._detector is None:
            self._detector = DualStageDetector()
        return self._detector

    def _get_light_asd(self) -> LightASDInferencer:
        if self._light_asd is None:
            self._light_asd = LightASDInferencer()
        return self._light_asd

    def run_perception(
        self,
        video_path: str | Path,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[VideoMeta, list[ShotSegment], list[FramePerception], list[np.ndarray], np.ndarray | None, dict[str, float]]:
        """Run probe, audio extraction, shot detection, YuNet+YOLO, ByteTrack, and Motion."""
        src_path = Path(video_path)
        timings: dict[str, float] = {}

        def report(stage: str, prog: float, msg: str) -> None:
            if progress_cb is not None:
                progress_cb(stage, prog, msg)

        report("probe_audio", 0.08, "Probing video & extracting 16kHz audio")
        t0 = time.perf_counter()
        meta = probe_video(src_path)
        audio_16k: np.ndarray | None = None
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "audio_16k.wav"
            if extract_audio_wav(src_path, wav_path, sample_rate=16000):
                audio_16k = _load_wav_mono_16k(wav_path)
        timings["probe_audio_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        report("shot_detect", 0.16, "Detecting shot boundaries (PySceneDetect)")
        t0 = time.perf_counter()
        shots = self._shot_detector.detect(src_path, num_frames=meta.num_frames)
        shot_starts = {sh.start_frame for sh in shots if sh.start_frame > 0}
        timings["shot_detect_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        report("detection_tracking", 0.25, "Running YuNet + YOLO ONNX & ByteTrack MOT")
        detector = self._get_detector()
        tracker = ByteTrackMOT()
        motion = MotionEstimator()

        frames: list[FramePerception] = []
        video_frames_bgr: list[np.ndarray] = []

        t_det = 0.0
        t_trk = 0.0
        t_mot = 0.0
        total_est = max(1, meta.num_frames)

        for frame_idx, ts, frame_bgr in iter_video_frames(src_path):
            if frame_idx in shot_starts:
                tracker.reset()
                motion.reset()

            t1 = time.perf_counter()
            dets = detector.detect(frame_bgr)
            t2 = time.perf_counter()
            tracks = tracker.update(dets, frame_bgr=frame_bgr)
            t3 = time.perf_counter()
            mot_centroid, mot_conf, attn_grid = motion.update(frame_bgr)
            t4 = time.perf_counter()

            t_det += (t2 - t1) * 1000.0
            t_trk += (t3 - t2) * 1000.0
            t_mot += (t4 - t3) * 1000.0

            rms, vad = _compute_frame_audio_stats(
                audio_16k, frame_idx, meta.fps, timestamp_sec=ts
            )
            frames.append(
                FramePerception(
                    frame_idx=frame_idx,
                    timestamp_sec=round(ts, 4),
                    tracks=tracks,
                    audio_rms=rms,
                    vad_prob=vad,
                    motion_centroid=mot_centroid,
                    motion_conf=mot_conf,
                    attention_grid=attn_grid,
                )
            )
            video_frames_bgr.append(frame_bgr)

            if frame_idx % 25 == 0:
                frac = 0.25 + 0.35 * (frame_idx / total_est)
                report("detection_tracking", frac, f"Perceiving frame {frame_idx + 1}/{total_est}")

        timings["detect_onnx_ms"] = round(t_det, 2)
        timings["bytetrack_ms"] = round(t_trk, 2)
        timings["optical_flow_ms"] = round(t_mot, 2)

        return meta, shots, frames, video_frames_bgr, audio_16k, timings

    def score_asd(
        self,
        frames: list[FramePerception],
        video_frames_bgr: list[np.ndarray],
        audio_16k: np.ndarray | None,
        fps: float,
        asd_mode: str = "light_asd",
    ) -> tuple[list[FramePerception], float]:
        """Run Light-ASD ONNX or Heuristic ASD and return (frames, elapsed_ms)."""
        t0 = time.perf_counter()
        if asd_mode == "light_asd":
            self._get_light_asd().score_video_tracks(
                frames=frames,
                video_frames_bgr=video_frames_bgr,
                audio_16k=audio_16k,
                fps=fps,
            )
        else:
            self._heuristic_asd.score_frames(frames)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return frames, elapsed_ms

    def _resolve_clip_timing(
        self,
        frames: list[FramePerception],
        meta: VideoMeta,
        cfg: PlannerConfig,
    ) -> tuple[list[TimeSegment], float | None, float | None, float]:
        """Compute keep_segments, custom start/end, and resulting trimmed_duration_sec."""
        if cfg.clip_mode == "remove_silence":
            segs = compute_keep_segments(frames=frames, duration_sec=meta.duration_sec)
            dur = round(sum(max(0.0, s.end_sec - s.start_sec) for s in segs), 2)
            return segs, None, None, dur
        if cfg.clip_mode == "custom_trim":
            s = max(0.0, float(cfg.clip_start_sec or 0.0))
            e = min(meta.duration_sec, float(cfg.clip_end_sec or meta.duration_sec))
            if e <= s:
                s, e = 0.0, meta.duration_sec
            return [TimeSegment(start_sec=round(s, 3), end_sec=round(e, 3))], s, e, round(e - s, 2)
        return [], None, None, round(meta.duration_sec, 2)

    def run(
        self,
        video_path: str | Path,
        output_path: str | Path,
        config: PlannerConfig | None = None,
        job_id: str = "job",
        original_filename: str | None = None,
        progress_cb: ProgressCallback | None = None,
        render_video: bool = True,
    ) -> AnalysisPayload:
        """Execute full reframing pipeline and return AnalysisPayload."""
        cfg = resolve_preset_config(config or PlannerConfig())
        src_path = Path(video_path)
        dst_path = Path(output_path)
        orig_name = original_filename or src_path.name

        def report(stage: str, prog: float, msg: str) -> None:
            if progress_cb is not None:
                progress_cb(stage, prog, msg)

        t_pipeline_start = time.perf_counter()
        meta, shots, frames, video_frames_bgr, audio_16k, timings = self.run_perception(
            src_path, progress_cb=progress_cb
        )

        report("asd", 0.62, f"Scoring active speakers ({cfg.asd_mode})")
        frames, asd_ms = self.score_asd(
            frames=frames,
            video_frames_bgr=video_frames_bgr,
            audio_16k=audio_16k,
            fps=meta.fps,
            asd_mode=cfg.asd_mode,
        )
        timings["asd_ms"] = asd_ms

        if cfg.subject_priority != "human_only":
            report("hoi", 0.69, "Analyzing hand-object interaction")
            t_hoi0 = time.perf_counter()
            self._hoi_analyzer.analyze_frames(frames, video_frames_bgr, meta.fps)
            timings["hoi_ms"] = round((time.perf_counter() - t_hoi0) * 1000.0, 2)

        report("planners", 0.76, "Optimizing Smart Director & camera trajectories")
        planners = get_all_planners()
        trajectories: dict[str, PlannerTrajectory] = {}
        decisions_by_planner: dict[str, list] = {}

        for p_name, planner in planners.items():
            tp0 = time.perf_counter()
            decisions = planner.plan(frames=frames, shots=shots, meta=meta, config=cfg)
            p_ms = round((time.perf_counter() - tp0) * 1000.0, 2)
            decisions_by_planner[p_name] = decisions
            timings[f"planner_{p_name}_ms"] = p_ms

        # Release raw BGR frame buffers before FFmpeg render to keep peak RSS low
        video_frames_bgr.clear()

        selected_decisions = decisions_by_planner.get(cfg.planner) or decisions_by_planner["l1_optimal"]
        highlights = detect_highlights(frames=frames, decisions=selected_decisions, meta=meta)
        keep_segs, trim_s, trim_e, trimmed_dur = self._resolve_clip_timing(frames, meta, cfg)

        render_ms = 0.0
        if render_video:
            report("render", 0.84, f"Rendering {cfg.aspect_ratio} MP4 ({cfg.export_resolution})")
            tr0 = time.perf_counter()
            render_reframed_video(
                video_path=src_path,
                decisions=selected_decisions,
                out_path=dst_path,
                aspect_ratio=cfg.aspect_ratio,
                export_resolution=cfg.export_resolution,
                split_active_border=cfg.split_active_border,
                start_sec=trim_s,
                end_sec=trim_e,
                keep_segments=keep_segs if cfg.clip_mode == "remove_silence" else None,
            )
            render_ms = round((time.perf_counter() - tr0) * 1000.0, 2)
            timings["render_ffmpeg_ms"] = render_ms

        total_compute_sec = max(1e-6, time.perf_counter() - t_pipeline_start - (render_ms / 1000.0))
        processing_fps = round(len(frames) / total_compute_sec, 2) if frames else 0.0

        # Populate trajectories and deterministic EvalMetrics
        for p_name, decs in decisions_by_planner.items():
            metrics = compute_trajectory_metrics(
                frames=frames,
                decisions=decs,
                shots=shots,
                processing_fps=processing_fps,
                stage_timings_ms=timings,
            )
            trajectories[p_name] = PlannerTrajectory(
                planner=p_name,
                decisions=decs,
                metrics=metrics,
            )

        vlm_result: VLMJudgeResult | None = None
        if cfg.enable_vlm_judge and render_video and dst_path.is_file():
            report("vlm_judge", 0.94, "Running Gemini VLM cinematography judge")
            tv0 = time.perf_counter()
            vlm_result = self._vlm_judge.evaluate(src_path, dst_path)
            timings["vlm_judge_ms"] = round((time.perf_counter() - tv0) * 1000.0, 2)

        report("completed", 1.0, "Pipeline complete")
        return AnalysisPayload(
            job_id=job_id,
            original_filename=orig_name,
            created_at=datetime.now(timezone.utc).isoformat(),
            meta=meta,
            config=cfg,
            shots=shots,
            frames=frames,
            trajectories=trajectories,
            vlm_judge=vlm_result,
            highlights=highlights,
            keep_segments=keep_segs,
            trimmed_duration_sec=trimmed_dur,
        )

    def replan_from_analysis(
        self,
        analysis: AnalysisPayload,
        input_path: str | Path,
        output_path: str | Path,
        new_config: PlannerConfig,
        variant_cache_path: str | Path | None = None,
    ) -> AnalysisPayload:
        """Instantly re-plan camera trajectory & re-render MP4 from cached perception frames."""
        src_path = Path(input_path)
        dst_path = Path(output_path)
        eff_cfg = resolve_preset_config(new_config)

        t0 = time.perf_counter()
        if eff_cfg.subject_priority != "human_only":
            has_hoi = any(
                tr.hoi_score > 0.0
                for fp in analysis.frames
                for tr in fp.tracks
                if tr.label != "person"
            )
            if not has_hoi:
                self._hoi_analyzer.analyze_frames(analysis.frames, [], analysis.meta.fps)

        planners = get_all_planners()
        planner_key = eff_cfg.planner if eff_cfg.planner in planners else "l1_optimal"
        planner = planners[planner_key]

        tp0 = time.perf_counter()
        selected_decisions = planner.plan(
            frames=analysis.frames,
            shots=analysis.shots,
            meta=analysis.meta,
            config=eff_cfg,
        )
        plan_ms = round((time.perf_counter() - tp0) * 1000.0, 2)
        timings: dict[str, float] = {f"planner_{planner_key}_ms": plan_ms}

        highlights = detect_highlights(
            frames=analysis.frames, decisions=selected_decisions, meta=analysis.meta
        )
        keep_segs, trim_s, trim_e, trimmed_dur = self._resolve_clip_timing(
            analysis.frames, analysis.meta, eff_cfg
        )

        tr0 = time.perf_counter()
        cache_p = Path(variant_cache_path) if variant_cache_path is not None else None
        if cache_p is not None and cache_p.is_file() and cache_p.stat().st_size > 1000:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache_p, dst_path)
        else:
            render_reframed_video(
                video_path=src_path,
                decisions=selected_decisions,
                out_path=dst_path,
                aspect_ratio=eff_cfg.aspect_ratio,
                export_resolution=eff_cfg.export_resolution,
                split_active_border=eff_cfg.split_active_border,
                start_sec=trim_s,
                end_sec=trim_e,
                keep_segments=keep_segs if eff_cfg.clip_mode == "remove_silence" else None,
            )
            if cache_p is not None and dst_path.is_file():
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst_path, cache_p)
        timings["render_ffmpeg_ms"] = round((time.perf_counter() - tr0) * 1000.0, 2)

        plan_sec = max(1e-6, time.perf_counter() - t0 - (timings["render_ffmpeg_ms"] / 1000.0))
        replan_fps = round(len(analysis.frames) / plan_sec, 2) if analysis.frames else 0.0

        trajectories = dict(analysis.trajectories)
        metrics = compute_trajectory_metrics(
            frames=analysis.frames,
            decisions=selected_decisions,
            shots=analysis.shots,
            processing_fps=replan_fps,
            stage_timings_ms=timings,
        )
        trajectories[planner_key] = PlannerTrajectory(
            planner=planner_key,
            decisions=selected_decisions,
            metrics=metrics,
        )

        return AnalysisPayload(
            job_id=analysis.job_id,
            original_filename=analysis.original_filename,
            created_at=analysis.created_at,
            meta=analysis.meta,
            config=eff_cfg,
            shots=analysis.shots,
            frames=analysis.frames,
            trajectories=trajectories,
            vlm_judge=analysis.vlm_judge,
            highlights=highlights,
            keep_segments=keep_segs,
            trimmed_duration_sec=trimmed_dur,
        )

"""FastAPI backend for CineCrop Reframing Studio & Benchmark Lab."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from cinecrop.config import (
    BENCHMARKS_DIR,
    JOBS_DIR,
    SAMPLES_DIR,
    WEIGHTS_DIR,
    get_settings,
)
from cinecrop.planners.presets import CLIP_MODE_DEFINITIONS, PRESET_DEFINITIONS, resolve_preset_config
from cinecrop.schemas import AnalysisPayload, PlannerConfig, SegmentOverride

app = FastAPI(title="CineCrop API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@dataclass
class JobRecord:
    """In-memory state and SSE event log for a reframing job."""

    job_id: str
    job_dir: Path
    input_path: Path
    output_path: Path
    analysis_path: Path
    config: PlannerConfig
    original_filename: str = "video.mp4"
    created_at: str = ""
    status: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Queued"
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    cond: threading.Condition = field(default_factory=threading.Condition)

    def push_event(
        self,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        error: str | None = None,
    ) -> None:
        with self.cond:
            if status is not None:
                self.status = status
            if stage is not None:
                self.stage = stage
            if progress is not None:
                self.progress = float(max(0.0, min(1.0, progress)))
            if message is not None:
                self.message = message
            if error is not None:
                self.error = error
            self.events.append(
                {
                    "job_id": self.job_id,
                    "status": self.status,
                    "stage": self.stage,
                    "progress": self.progress,
                    "message": self.message,
                    "error": self.error,
                }
            )
            self.cond.notify_all()

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "original_filename": self.original_filename,
            "created_at": self.created_at,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "error": self.error,
            "config": self.config.model_dump(),
            "original_url": f"/api/jobs/{self.job_id}/video/original",
            "reframed_url": (
                f"/api/jobs/{self.job_id}/video/reframed"
                if self.status == "completed" and self.output_path.exists()
                else None
            ),
            "analysis_url": (
                f"/api/jobs/{self.job_id}/analysis"
                if self.status == "completed" and self.analysis_path.exists()
                else None
            ),
        }


_JOBS: dict[str, JobRecord] = {}
_JOBS_LOCK = threading.Lock()


def _has_vertex_adc() -> bool:
    env_creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if env_creds and Path(env_creds).is_file():
        return True
    default_adc = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    return default_adc.is_file()


def _load_samples_manifest() -> list[dict[str, Any]]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.is_file():
        return []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = raw.get("samples", raw) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or item.get("sample_id") or Path(item.get("filename", "")).stem)
        entry = dict(item)
        entry["id"] = sid
        entry.setdefault("title", sid.replace("_", " ").title())
        entry["video_url"] = f"/api/samples/{sid}/video"
        out.append(entry)
    return out


def _resolve_sample_path(sample_id: str) -> Path | None:
    for item in _load_samples_manifest():
        if item["id"] == sample_id:
            filename = item.get("filename") or f"{sample_id}.mp4"
            p = SAMPLES_DIR / filename
            if p.is_file():
                return p
    direct = SAMPLES_DIR / f"{sample_id}.mp4"
    if direct.is_file():
        return direct
    return None


def _iter_file_range(path: Path, start: int, end: int, chunk_size: int = 262144) -> Iterator[bytes]:
    with path.open("rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def _stream_video_range(
    path: Path,
    request: Request,
    download_name: str | None = None,
) -> StreamingResponse:
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")

    file_size = path.stat().st_size
    range_header = request.headers.get("range")
    headers: dict[str, str] = {
        "Accept-Ranges": "bytes",
    }
    if download_name:
        headers["Content-Disposition"] = f'attachment; filename="{download_name}"'

    if range_header:
        match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
        if not match:
            raise HTTPException(status_code=416, detail="Invalid Range header")
        start_str, end_str = match.groups()
        start = int(start_str) if start_str else 0
        end = int(end_str) if end_str else file_size - 1
        if start >= file_size or end < start:
            raise HTTPException(
                status_code=416,
                detail="Requested range not satisfiable",
                headers={"Content-Range": f"bytes */{file_size}"},
            )
        end = min(end, file_size - 1)
        content_length = end - start + 1
        headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
        headers["Content-Length"] = str(content_length)
        return StreamingResponse(
            _iter_file_range(path, start, end),
            status_code=206,
            media_type="video/mp4",
            headers=headers,
        )

    headers["Content-Length"] = str(file_size)
    return StreamingResponse(
        _iter_file_range(path, 0, file_size - 1),
        status_code=200,
        media_type="video/mp4",
        headers=headers,
    )


def _variant_cache_path(job_dir: Path, cfg: PlannerConfig) -> Path:
    import hashlib

    eff = resolve_preset_config(cfg)
    key_obj = {
        "preset_mode": eff.preset_mode,
        "director_mode": eff.director_mode,
        "clip_mode": eff.clip_mode,
        "clip_start_sec": eff.clip_start_sec,
        "clip_end_sec": eff.clip_end_sec,
        "aspect_ratio": eff.aspect_ratio,
        "export_resolution": eff.export_resolution,
        "pinned_track_id": eff.pinned_track_id,
        "planner": eff.planner,
    }
    digest = hashlib.sha1(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return job_dir / "renders" / f"{digest}.mp4"


def _run_job_worker(record: JobRecord) -> None:
    try:
        from cinecrop.pipeline import ReframingPipeline

        record.push_event(
            status="running",
            stage="init",
            progress=0.05,
            message="Initializing ReframingPipeline",
        )

        def on_progress(stage: str, progress: float, message: str = "") -> None:
            record.push_event(
                status="running",
                stage=stage,
                progress=progress,
                message=message or stage,
            )

        pipeline = ReframingPipeline()
        payload = pipeline.run(
            video_path=record.input_path,
            output_path=record.output_path,
            config=record.config,
            job_id=record.job_id,
            original_filename=record.original_filename,
            progress_cb=on_progress,
        )

        if isinstance(payload, AnalysisPayload):
            record.analysis_path.write_text(
                payload.model_dump_json(indent=2),
                encoding="utf-8",
            )
            if record.output_path.is_file():
                cache_p = _variant_cache_path(record.job_dir, payload.config)
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(record.output_path, cache_p)
        else:
            record.analysis_path.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )

        record.push_event(
            status="completed",
            stage="completed",
            progress=1.0,
            message="Reframing complete",
        )
    except Exception as exc:
        record.push_event(
            status="failed",
            stage="failed",
            progress=record.progress,
            message=str(exc),
            error=str(exc),
        )


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return runtime availability of FFmpeg, ONNX models, MediaPipe, and Vertex/Gemini credentials."""
    settings = get_settings()
    try:
        import mediapipe  # noqa: F401
        mp_avail = True
    except Exception:
        mp_avail = False
    return {
        "status": "ok",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "yunet_onnx": (WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx").is_file(),
        "yolo_onnx": (WEIGHTS_DIR / "yolo11n.onnx").is_file(),
        "light_asd_onnx": (WEIGHTS_DIR / "light_asd.onnx").is_file(),
        "mediapipe_available": mp_avail,
        "hand_landmarker_task": (WEIGHTS_DIR / "hand_landmarker.task").is_file(),
        "vertex_adc": _has_vertex_adc(),
        "gemini_api_key": bool(settings.gemini_api_key),
        "gcp_project_id": settings.gcp_project_id or None,
        "gemini_vlm_model": settings.gemini_vlm_model or None,
    }


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    """List built-in sample clips from data/samples/manifest.json."""
    return {"samples": _load_samples_manifest()}


@app.get("/api/samples/{sample_id}/video")
def stream_sample_video(sample_id: str, request: Request) -> StreamingResponse:
    """Range-enabled streaming for a built-in sample clip."""
    sample_path = _resolve_sample_path(sample_id)
    if sample_path is None:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found")
    return _stream_video_range(sample_path, request)


@app.get("/api/presets")
def list_presets() -> dict[str, Any]:
    """Return fixed-parameter framing presets and clipping modes."""
    return {
        "presets": [
            {k: v for k, v in p.items() if k != "params"}
            for p in PRESET_DEFINITIONS
        ],
        "clip_modes": CLIP_MODE_DEFINITIONS,
    }


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    """List persisted completed jobs on disk plus active in-memory jobs, newest first."""
    items_by_id: dict[str, dict[str, Any]] = {}

    if JOBS_DIR.is_dir():
        for job_dir in JOBS_DIR.iterdir():
            if not job_dir.is_dir():
                continue
            analysis_path = job_dir / "analysis.json"
            if not analysis_path.is_file():
                continue
            try:
                data = json.loads(analysis_path.read_text(encoding="utf-8"))
                jid = str(data.get("job_id") or job_dir.name)
                cfg = data.get("config", {})
                meta = data.get("meta", {})
                items_by_id[jid] = {
                    "job_id": jid,
                    "original_filename": data.get("original_filename") or "video.mp4",
                    "created_at": data.get("created_at") or "",
                    "status": "completed",
                    "duration_sec": meta.get("duration_sec", 0.0),
                    "trimmed_duration_sec": data.get("trimmed_duration_sec"),
                    "aspect_ratio": cfg.get("aspect_ratio", "9:16"),
                    "export_resolution": cfg.get("export_resolution", "standard"),
                    "preset_mode": cfg.get("preset_mode", "podcast_smart"),
                    "clip_mode": cfg.get("clip_mode", "full"),
                    "original_url": f"/api/jobs/{jid}/video/original",
                    "reframed_url": (
                        f"/api/jobs/{jid}/video/reframed"
                        if (job_dir / "reframed.mp4").is_file()
                        else None
                    ),
                }
            except Exception:
                continue

    with _JOBS_LOCK:
        for jid, rec in _JOBS.items():
            if jid not in items_by_id:
                items_by_id[jid] = {
                    "job_id": jid,
                    "original_filename": rec.original_filename,
                    "created_at": rec.created_at,
                    "status": rec.status,
                    "duration_sec": 0.0,
                    "trimmed_duration_sec": None,
                    "aspect_ratio": rec.config.aspect_ratio,
                    "export_resolution": rec.config.export_resolution,
                    "preset_mode": rec.config.preset_mode,
                    "clip_mode": rec.config.clip_mode,
                    "original_url": f"/api/jobs/{jid}/video/original",
                    "reframed_url": (
                        f"/api/jobs/{jid}/video/reframed"
                        if rec.status == "completed" and rec.output_path.exists()
                        else None
                    ),
                }

    ordered = sorted(
        items_by_id.values(),
        key=lambda x: str(x.get("created_at") or ""),
        reverse=True,
    )
    return {"jobs": ordered}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict[str, Any]:
    """Delete a saved job and its media files from disk."""
    with _JOBS_LOCK:
        _JOBS.pop(job_id, None)
    job_dir = JOBS_DIR / job_id
    if not job_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    shutil.rmtree(job_dir, ignore_errors=True)
    return {"deleted": True, "job_id": job_id}


@app.post("/api/jobs")
async def create_job(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    planner: str = Form(default="l1_optimal"),
    asd_mode: str = Form(default="light_asd"),
    aspect_ratio: str = Form(default="9:16"),
    preset_mode: str | None = Form(default="podcast_smart"),
    clip_mode: str = Form(default="full"),
    clip_start_sec: float | None = Form(default=None),
    clip_end_sec: float | None = Form(default=None),
    enable_split_screen: bool = Form(default=True),
    enable_vlm_judge: bool = Form(default=False),
    director_mode: str = Form(default="auto_director"),
    zoom_style: str = Form(default="smooth_cinematic"),
    max_zoom: float = Form(default=1.25),
    subject_priority: str = Form(default="human_only"),
    dominance_bias: float = Form(default=0.65),
    split_tendency: float = Form(default=0.58),
    wide_fallback: bool = Form(default=True),
    split_active_border: bool = Form(default=True),
    export_resolution: str = Form(default="standard"),
    pinned_track_id: int | None = Form(default=None),
    segment_overrides_json: str | None = Form(default=None),
) -> dict[str, Any]:
    """Create and launch a background reframing job from an uploaded file or sample_id."""
    from datetime import datetime, timezone

    try:
        overrides: list[SegmentOverride] = []
        if segment_overrides_json:
            raw_ov = json.loads(segment_overrides_json)
            if isinstance(raw_ov, list):
                overrides = [SegmentOverride(**item) for item in raw_ov]
        raw_cfg = PlannerConfig(
            planner=planner,  # type: ignore[arg-type]
            asd_mode=asd_mode,  # type: ignore[arg-type]
            aspect_ratio=aspect_ratio,  # type: ignore[arg-type]
            preset_mode=preset_mode if preset_mode else None,  # type: ignore[arg-type]
            clip_mode=clip_mode,  # type: ignore[arg-type]
            clip_start_sec=clip_start_sec,
            clip_end_sec=clip_end_sec,
            enable_split_screen=enable_split_screen,
            enable_vlm_judge=enable_vlm_judge,
            director_mode=director_mode,  # type: ignore[arg-type]
            zoom_style=zoom_style,  # type: ignore[arg-type]
            max_zoom=max_zoom,
            subject_priority=subject_priority,  # type: ignore[arg-type]
            dominance_bias=dominance_bias,
            split_tendency=split_tendency,
            wide_fallback=wide_fallback,
            split_active_border=split_active_border,
            export_resolution=export_resolution,  # type: ignore[arg-type]
            pinned_track_id=pinned_track_id,
            segment_overrides=overrides,
        )
        config = resolve_preset_config(raw_cfg)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid PlannerConfig: {exc}") from exc

    if file is None and not sample_id:
        raise HTTPException(status_code=400, detail="Provide either 'file' or 'sample_id'")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / "input.mp4"
    output_path = job_dir / "reframed.mp4"
    analysis_path = job_dir / "analysis.json"

    orig_filename = "video.mp4"
    if file is not None:
        orig_filename = Path(file.filename or "upload.mp4").name
        with input_path.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    else:
        sample_path = _resolve_sample_path(sample_id or "")
        if sample_path is None:
            raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found")
        orig_filename = sample_path.name
        shutil.copy2(sample_path, input_path)

    record = JobRecord(
        job_id=job_id,
        job_dir=job_dir,
        input_path=input_path,
        output_path=output_path,
        analysis_path=analysis_path,
        config=config,
        original_filename=orig_filename,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    record.push_event(
        status="queued",
        stage="queued",
        progress=0.02,
        message="Job queued",
    )

    with _JOBS_LOCK:
        _JOBS[job_id] = record

    worker = threading.Thread(target=_run_job_worker, args=(record,), daemon=True)
    worker.start()

    return record.to_status_dict()


def _get_job_or_404(job_id: str) -> JobRecord:
    with _JOBS_LOCK:
        record = _JOBS.get(job_id)
    if record is not None:
        return record

    # Fallback to persisted job directory on disk if server restarted
    job_dir = JOBS_DIR / job_id
    analysis_path = job_dir / "analysis.json"
    if analysis_path.is_file():
        data = json.loads(analysis_path.read_text(encoding="utf-8"))
        cfg = PlannerConfig(**data.get("config", {}))
        rec = JobRecord(
            job_id=job_id,
            job_dir=job_dir,
            input_path=job_dir / "input.mp4",
            output_path=job_dir / "reframed.mp4",
            analysis_path=analysis_path,
            config=cfg,
            original_filename=data.get("original_filename") or "video.mp4",
            created_at=data.get("created_at") or "",
            status="completed",
            stage="completed",
            progress=1.0,
            message="Completed",
        )
        with _JOBS_LOCK:
            _JOBS[job_id] = rec
        return rec

    raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    """Return current status and resource URLs for a job."""
    return _get_job_or_404(job_id).to_status_dict()


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
    """Server-Sent Events (SSE) stream of live stage progress for a job."""
    record = _get_job_or_404(job_id)

    async def event_generator():
        idx = 0
        while True:
            if await request.is_disconnected():
                break

            with record.cond:
                while idx >= len(record.events):
                    if record.status in ("completed", "failed"):
                        return
                    # Wait briefly in thread-friendly way via asyncio.to_thread
                    break

                pending = record.events[idx:]
                idx = len(record.events)
                done = record.status in ("completed", "failed")

            for ev in pending:
                yield f"data: {json.dumps(ev)}\n\n"

            if done and idx >= len(record.events):
                break

            if not pending:
                await asyncio.sleep(0.2)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/jobs/{job_id}/analysis")
def get_job_analysis(job_id: str) -> JSONResponse:
    """Return the persisted AnalysisPayload JSON for a completed job."""
    record = _get_job_or_404(job_id)
    if not record.analysis_path.is_file():
        raise HTTPException(status_code=409, detail="Analysis not ready yet")
    data = json.loads(record.analysis_path.read_text(encoding="utf-8"))
    return JSONResponse(content=data)


@app.get("/api/jobs/{job_id}/video/{variant}")
def stream_job_video(
    job_id: str,
    variant: str,
    request: Request,
    download: int = Query(default=0),
) -> StreamingResponse:
    """Range-enabled video streaming and optional download for original or reframed MP4."""
    record = _get_job_or_404(job_id)
    if variant == "original":
        path = record.input_path
        dl_name = f"{job_id}_original.mp4" if download else None
    elif variant == "reframed":
        path = record.output_path
        dl_name = f"cinecrop_{job_id}_reframed.mp4" if download else None
    else:
        raise HTTPException(status_code=400, detail="variant must be 'original' or 'reframed'")
    return _stream_video_range(path, request, download_name=dl_name)


@app.post("/api/jobs/{job_id}/replan")
def replan_job(job_id: str, new_config: PlannerConfig) -> JSONResponse:
    """Instantly re-plan trajectories & re-render MP4 from cached analysis.json without re-running CV."""
    import time as _time
    from cinecrop.pipeline import ReframingPipeline

    record = _get_job_or_404(job_id)
    if not record.analysis_path.is_file() or not record.input_path.is_file():
        raise HTTPException(status_code=409, detail="Job analysis or source video not ready yet")

    raw_data = json.loads(record.analysis_path.read_text(encoding="utf-8"))
    cached = AnalysisPayload(**raw_data)

    eff_cfg = resolve_preset_config(new_config)
    cache_p = _variant_cache_path(record.job_dir, eff_cfg)
    cached_hit = cache_p.is_file() and cache_p.stat().st_size > 1000

    pipeline = ReframingPipeline()
    updated = pipeline.replan_from_analysis(
        analysis=cached,
        input_path=record.input_path,
        output_path=record.output_path,
        new_config=new_config,
        variant_cache_path=cache_p,
    )
    record.config = updated.config
    record.analysis_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")

    ver = int(_time.time() * 1000)
    return JSONResponse(
        content={
            "status": "completed",
            "cached_hit": cached_hit,
            "reframed_url": f"/api/jobs/{job_id}/video/reframed?v={ver}",
            "analysis": json.loads(updated.model_dump_json()),
        }
    )


@app.post("/api/jobs/{job_id}/export-clip")
def export_highlight_clip(job_id: str, body: dict[str, Any]) -> JSONResponse:
    """Render a trimmed reframed MP4 clip for a selected Viral Hook / Highlight range."""
    from cinecrop.media.video_io import render_reframed_video

    record = _get_job_or_404(job_id)
    if not record.analysis_path.is_file() or not record.input_path.is_file():
        raise HTTPException(status_code=409, detail="Job analysis or source video not ready yet")

    start_sec = float(body.get("start_sec", 0.0))
    end_sec = float(body.get("end_sec", 0.0))
    clip_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(body.get("clip_id") or "hook"))[:32] or "hook"
    if end_sec <= start_sec:
        raise HTTPException(status_code=422, detail="end_sec must be greater than start_sec")

    cached = AnalysisPayload(**json.loads(record.analysis_path.read_text(encoding="utf-8")))
    traj = cached.trajectories.get(cached.config.planner) or next(iter(cached.trajectories.values()))
    clip_filename = f"clip_{clip_id}.mp4"
    clip_path = record.job_dir / clip_filename
    aspect = str(body.get("aspect_ratio") or cached.config.aspect_ratio)
    res_preset = str(body.get("export_resolution") or cached.config.export_resolution)

    render_reframed_video(
        video_path=record.input_path,
        decisions=traj.decisions,
        out_path=clip_path,
        aspect_ratio=aspect,
        export_resolution=res_preset,
        split_active_border=cached.config.split_active_border,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    return JSONResponse(
        content={
            "clip_filename": clip_filename,
            "clip_url": f"/api/jobs/{job_id}/clips/{clip_filename}",
            "download_url": f"/api/jobs/{job_id}/clips/{clip_filename}?download=1",
        }
    )


@app.get("/api/jobs/{job_id}/clips/{clip_filename}")
def stream_exported_clip(
    job_id: str,
    clip_filename: str,
    request: Request,
    download: int = Query(default=0),
) -> StreamingResponse:
    """Serve an exported highlight clip MP4 with HTTP Range & optional download."""
    record = _get_job_or_404(job_id)
    safe_name = Path(clip_filename).name
    clip_path = record.job_dir / safe_name
    dl_name = f"cinecrop_{job_id}_{safe_name}" if download else None
    return _stream_video_range(clip_path, request, download_name=dl_name)


@app.post("/api/benchmark/run")
def trigger_benchmark(enable_vlm_judge: bool = Query(default=False)) -> JSONResponse:
    """Run the full 4-planner benchmark suite across sample clips and return the report."""
    from cinecrop.eval.runner import run_benchmark

    result = run_benchmark(enable_vlm_judge=enable_vlm_judge)
    return JSONResponse(content=result)


@app.get("/api/benchmark/latest")
def get_latest_benchmark() -> JSONResponse:
    """Return data/benchmarks/latest.json if present."""
    latest_path = BENCHMARKS_DIR / "latest.json"
    if not latest_path.is_file():
        raise HTTPException(status_code=404, detail="No benchmark report generated yet")
    return JSONResponse(content=json.loads(latest_path.read_text(encoding="utf-8")))


@app.get("/api/model-card")
def get_model_card() -> JSONResponse:
    """Return backend/weights/asd_model_card.json if present."""
    card_path = WEIGHTS_DIR / "asd_model_card.json"
    if not card_path.is_file():
        raise HTTPException(status_code=404, detail="Model card not found")
    return JSONResponse(content=json.loads(card_path.read_text(encoding="utf-8")))

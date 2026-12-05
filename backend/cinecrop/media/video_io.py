"""Video probing, audio extraction, frame iteration, and ffmpeg rendering."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from cinecrop.schemas import CameraFrameDecision, CropRect, TimeSegment, VideoMeta

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (540, 960),
    "4:5": (576, 720),
    "1:1": (720, 720),
}

ASPECT_DIMENSIONS_HD: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
}


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 25.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        den = float(den_s)
        return float(num_s) / den if den != 0 else 25.0
    return float(rate_str)


def probe_video(video_path: str | Path) -> VideoMeta:
    """Probe video metadata using ffprobe."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {res.stderr.strip()}")

    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RuntimeError(f"No video stream found in {path}")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(video_stream["width"])
    height = int(video_stream["height"])
    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    duration_sec = float(video_stream.get("duration") or fmt.get("duration") or 0.0)

    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        num_frames = int(nb_frames_raw)
    else:
        cap = cv2.VideoCapture(str(path))
        cap_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        num_frames = cap_frames if cap_frames > 0 else max(1, int(round(duration_sec * fps)))

    if duration_sec <= 0.0 and fps > 0.0:
        duration_sec = num_frames / fps

    return VideoMeta(
        width=width,
        height=height,
        fps=round(fps, 4),
        num_frames=num_frames,
        duration_sec=round(duration_sec, 4),
        has_audio=audio_stream is not None,
        video_codec=str(video_stream.get("codec_name", "unknown")),
        audio_codec=str(audio_stream.get("codec_name")) if audio_stream else None,
    )


def extract_audio_wav(
    video_path: str | Path,
    out_wav_path: str | Path,
    sample_rate: int = 16000,
) -> bool:
    """Extract 16kHz mono PCM WAV audio. Returns False gracefully if video is silent."""
    path = Path(video_path)
    out_path = Path(out_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = probe_video(path)
    if not meta.has_audio:
        return False

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed for {path}: {res.stderr.strip()}")
    return out_path.is_file() and out_path.stat().st_size > 44


def iter_video_frames(video_path: str | Path) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_idx, timestamp_sec, frame_bgr) for each frame in the video."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video with OpenCV: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0.0:
        fps = 25.0

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts = (pos_msec / 1000.0) if pos_msec and pos_msec > 0 else (frame_idx / fps)
            yield frame_idx, float(ts), frame
            frame_idx += 1
    finally:
        cap.release()


def _crop_and_resize(
    frame: np.ndarray,
    crop: CropRect,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    src_h, src_w = frame.shape[:2]
    x1 = max(0, min(src_w - 2, int(round(crop.x1 * src_w))))
    y1 = max(0, min(src_h - 2, int(round(crop.y1 * src_h))))
    x2 = max(x1 + 2, min(src_w, int(round(crop.x2 * src_w))))
    y2 = max(y1 + 2, min(src_h, int(round(crop.y2 * src_h))))

    patch = frame[y1:y2, x1:x2]
    interp = (
        cv2.INTER_AREA
        if (patch.shape[1] > out_w or patch.shape[0] > out_h)
        else cv2.INTER_LINEAR
    )
    return cv2.resize(patch, (out_w, out_h), interpolation=interp)


def _compose_wide_blur(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Compose a blurred-background vertical frame with full 16:9 wide shot centered."""
    src_h, src_w = frame.shape[:2]
    target_ar = out_w / max(1, out_h)
    src_ar = src_w / max(1, src_h)

    # 1) Background: center-crop to target aspect, downscale, blur strongly, upscale, darken
    if src_ar >= target_ar:
        bg_w = max(2, int(round(src_h * target_ar)))
        x0 = max(0, (src_w - bg_w) // 2)
        bg_patch = frame[:, x0 : x0 + bg_w]
    else:
        bg_h = max(2, int(round(src_w / target_ar)))
        y0 = max(0, (src_h - bg_h) // 2)
        bg_patch = frame[y0 : y0 + bg_h, :]

    small = cv2.resize(bg_patch, (max(32, out_w // 4), max(32, out_h // 4)), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (31, 31), 0)
    bg = cv2.resize(blurred, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    bg = (bg.astype(np.float32) * 0.42).astype(np.uint8)

    # 2) Foreground: fit full source frame proportionally to out_w
    fg_h = max(2, int(round(out_w / max(1e-6, src_ar))))
    fg_h = min(out_h, fg_h)
    fg = cv2.resize(frame, (out_w, fg_h), interpolation=cv2.INTER_AREA if src_w > out_w else cv2.INTER_LINEAR)
    y_off = (out_h - fg_h) // 2
    bg[y_off : y_off + fg_h, 0:out_w] = fg
    # Subtle top/bottom border around wide foreground
    if y_off >= 2:
        bg[y_off - 2 : y_off, :] = 40
        bg[y_off + fg_h : min(out_h, y_off + fg_h + 2), :] = 40
    return bg


def _compose_frame(
    frame: np.ndarray,
    decision: CameraFrameDecision | None,
    out_w: int,
    out_h: int,
    split_active_border: bool = True,
) -> np.ndarray:
    if decision is None or not decision.crops:
        # Center crop fallback
        src_h, src_w = frame.shape[:2]
        target_ar = out_w / out_h
        crop_w = min(1.0, (src_h * target_ar) / src_w)
        x1 = 0.5 - 0.5 * crop_w
        return _crop_and_resize(frame, CropRect(x1=x1, y1=0.0, x2=x1 + crop_w, y2=1.0), out_w, out_h)

    if decision.mode == "wide_blur":
        return _compose_wide_blur(frame, out_w, out_h)

    if decision.mode == "split" and len(decision.crops) >= 2:
        top_h = (out_h // 2) & ~1
        bot_h = out_h - top_h
        top = _crop_and_resize(frame, decision.crops[0], out_w, top_h)
        bot = _crop_and_resize(frame, decision.crops[1], out_w, bot_h)

        if split_active_border and decision.panel_active_flags:
            border_t = max(3, out_w // 180)
            if len(decision.panel_active_flags) > 0 and decision.panel_active_flags[0]:
                cv2.rectangle(top, (0, 0), (out_w - 1, top_h - 1), (129, 185, 16), border_t)
            if len(decision.panel_active_flags) > 1 and decision.panel_active_flags[1]:
                cv2.rectangle(bot, (0, 0), (out_w - 1, bot_h - 1), (129, 185, 16), border_t)

        composed = np.vstack([top, bot])
        # Crisp 4px dark divider between split panels
        composed[max(0, top_h - 2) : min(out_h, top_h + 2), :] = 18
        return composed

    return _crop_and_resize(frame, decision.crops[0], out_w, out_h)


def _in_keep_segments(ts: float, segments: list[TimeSegment]) -> bool:
    for seg in segments:
        if seg.start_sec - 1e-4 <= ts <= seg.end_sec + 1e-4:
            return True
    return False


def _detect_output_fps(src_path: Path, meta: VideoMeta) -> float:
    """Return a clean CFR output FPS (30.0 for VFR sources; source FPS for CFR sources)."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate",
        "-of",
        "json",
        str(src_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        try:
            streams = json.loads(res.stdout).get("streams", [])
            if streams:
                r_fps = _parse_fps(streams[0].get("r_frame_rate"))
                avg_fps = _parse_fps(streams[0].get("avg_frame_rate"))
                if abs(r_fps - avg_fps) > 1.0 or avg_fps > 60.5:
                    return 30.0
                # Non-integer fractional VFR average rates (e.g. 36.6241)
                if abs(avg_fps - round(avg_fps)) > 0.15 and abs(avg_fps - 29.97) > 0.05 and abs(avg_fps - 23.976) > 0.05 and abs(avg_fps - 59.94) > 0.05:
                    return 30.0
        except Exception:
            pass
    return float(meta.fps) if meta.fps > 0 else 25.0


def _iter_cfr_resampled_frames(
    src_path: Path,
    target_segments: list[tuple[float, int]],
    out_fps: float,
) -> Iterator[tuple[int, np.ndarray]]:
    """
    Stream source frames once and emit nearest-PTS frames at exact CFR timestamps.

    target_segments: list of (seg_start_sec, n_frames) in ascending order.
    """
    src_iter = iter_video_frames(src_path)
    try:
        curr_idx, curr_ts, curr_frame = next(src_iter)
    except StopIteration:
        return

    try:
        nxt_item: tuple[int, float, np.ndarray] | None = next(src_iter)
    except StopIteration:
        nxt_item = None

    for seg_start, n_frames in target_segments:
        for k in range(n_frames):
            t_out = seg_start + (k / out_fps)
            while nxt_item is not None and nxt_item[1] <= t_out:
                curr_idx, curr_ts, curr_frame = nxt_item
                try:
                    nxt_item = next(src_iter)
                except StopIteration:
                    nxt_item = None

            if nxt_item is not None and abs(nxt_item[1] - t_out) < abs(curr_ts - t_out):
                yield nxt_item[0], nxt_item[2]
            else:
                yield curr_idx, curr_frame


def render_reframed_video(
    video_path: str | Path,
    decisions: list[CameraFrameDecision],
    out_path: str | Path,
    aspect_ratio: str = "9:16",
    target_size: tuple[int, int] | None = None,
    export_resolution: str = "standard",
    split_active_border: bool = True,
    start_sec: float | None = None,
    end_sec: float | None = None,
    keep_segments: list[TimeSegment] | None = None,
) -> Path:
    """Render reframed video by piping PTS-aligned CFR BGR24 frames into ffmpeg and muxing audio."""
    src_path = Path(video_path)
    dst_path = Path(out_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    meta = probe_video(src_path)
    out_fps = _detect_output_fps(src_path, meta)

    if target_size is not None:
        out_w, out_h = target_size
    elif export_resolution == "hd_1080p":
        out_w, out_h = ASPECT_DIMENSIONS_HD.get(aspect_ratio, (1080, 1920))
    else:
        out_w, out_h = ASPECT_DIMENSIONS.get(aspect_ratio, (540, 960))
    out_w = out_w & ~1
    out_h = out_h & ~1

    decision_map = {d.frame_idx: d for d in decisions}

    clip_start = max(0.0, float(start_sec)) if start_sec is not None else None
    clip_end = min(meta.duration_sec, float(end_sec)) if end_sec is not None else None
    active_segments: list[TimeSegment] | None = None
    if keep_segments and len(keep_segments) >= 1:
        kept_dur = sum(max(0.0, s.end_sec - s.start_sec) for s in keep_segments)
        if kept_dur < meta.duration_sec - 0.25 or len(keep_segments) > 1:
            active_segments = keep_segments

    target_segments: list[tuple[float, int]] = []
    if active_segments is not None:
        for seg in active_segments:
            n_seg = max(1, int(round((seg.end_sec - seg.start_sec) * out_fps)))
            target_segments.append((float(seg.start_sec), n_seg))
    elif clip_start is not None and clip_end is not None and clip_end > clip_start:
        n_seg = max(1, int(round((clip_end - clip_start) * out_fps)))
        target_segments.append((clip_start, n_seg))
    else:
        n_seg = max(1, int(round(meta.duration_sec * out_fps)))
        target_segments.append((0.0, n_seg))

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{out_fps}",
        "-i",
        "-",
    ]
    audio_filter_complex: str | None = None
    if meta.has_audio:
        if active_segments is not None:
            cmd.extend(["-i", str(src_path)])
            filter_parts: list[str] = []
            concat_inputs: list[str] = []
            for idx_s, (seg_s, n_seg) in enumerate(target_segments):
                exact_dur = n_seg / out_fps
                seg_e = seg_s + exact_dur
                fade_d = min(0.012, exact_dur * 0.2)
                fade_out_st = max(0.0, exact_dur - fade_d)
                lbl = f"a{idx_s}"
                filter_parts.append(
                    f"[1:a]atrim=start={seg_s:.4f}:end={seg_e:.4f},"
                    f"asetpts=PTS-STARTPTS,"
                    f"afade=t=in:st=0:d={fade_d:.4f},"
                    f"afade=t=out:st={fade_out_st:.4f}:d={fade_d:.4f}[{lbl}]"
                )
                concat_inputs.append(f"[{lbl}]")
            if len(target_segments) == 1:
                audio_filter_complex = filter_parts[0].replace(f"[{lbl}]", "[aout]")
            else:
                audio_filter_complex = (
                    ";".join(filter_parts)
                    + ";"
                    + "".join(concat_inputs)
                    + f"concat=n={len(target_segments)}:v=0:a=1[aout]"
                )
            cmd.extend(["-filter_complex", audio_filter_complex, "-map", "0:v:0", "-map", "[aout]"])
        elif clip_start is not None and clip_end is not None and clip_end > clip_start:
            exact_dur = target_segments[0][1] / out_fps
            cmd.extend(
                [
                    "-ss",
                    f"{clip_start:.4f}",
                    "-t",
                    f"{exact_dur:.4f}",
                    "-i",
                    str(src_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                ]
            )
        else:
            cmd.extend(["-i", str(src_path), "-map", "0:v:0", "-map", "1:a:0"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "19" if export_resolution == "hd_1080p" else "20",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if meta.has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])

    cmd.extend(["-movflags", "+faststart", str(dst_path)])

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    try:
        for frame_idx, frame in _iter_cfr_resampled_frames(src_path, target_segments, out_fps):
            dec = decision_map.get(frame_idx)
            if dec is None and frame_idx < len(decisions):
                dec = decisions[frame_idx]
            out_frame = _compose_frame(
                frame,
                dec,
                out_w,
                out_h,
                split_active_border=split_active_border,
            )
            proc.stdin.write(out_frame.tobytes())
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        proc.wait()
    except Exception:
        proc.kill()
        proc.wait()
        raise

    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed: {stderr_bytes.decode('utf-8', errors='replace')}")

    return dst_path

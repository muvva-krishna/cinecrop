"""Shared synthetic H.264/AAC MP4 fixture for self-contained E2E tests (no data/samples required)."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest


def make_synthetic_podcast_mp4(dst_path: Path, duration_sec: float = 4.0, fps: int = 25) -> Path:
    """Create a 960x540 H.264/AAC MP4 with two person-like silhouettes and speech + silence segments."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 960, 540
    n_frames = int(round(duration_sec * fps))

    raw_vid = dst_path.with_suffix(".raw.mp4")
    raw_wav = dst_path.with_suffix(".raw.wav")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_vid), fourcc, float(fps), (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), 38, dtype=np.uint8)
        # Left speaker silhouette + face-like circle
        cx1 = int(220 + 15 * np.sin(2 * np.pi * i / 50))
        cv2.rectangle(frame, (cx1 - 55, 220), (cx1 + 55, 500), (160, 120, 90), -1)
        cv2.circle(frame, (cx1, 175), 42, (195, 165, 145), -1)
        # Right speaker silhouette + face-like circle
        cx2 = int(740 + 15 * np.cos(2 * np.pi * i / 50))
        cv2.rectangle(frame, (cx2 - 55, 220), (cx2 + 55, 500), (90, 130, 170), -1)
        cv2.circle(frame, (cx2, 175), 42, (195, 165, 145), -1)
        writer.write(frame)
    writer.release()

    # 16 kHz mono WAV: speech [0.0..1.2s], silence [1.2..2.6s], speech [2.6..4.0s]
    sr = 16000
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / sr
    tone = 0.25 * np.sin(2.0 * np.pi * 240.0 * t)
    env = np.where((t <= 1.2) | (t >= 2.6), 1.0, 0.0).astype(np.float32)
    pcm = np.clip(tone * env * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_vid),
            "-i",
            str(raw_wav),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(dst_path),
        ],
        check=True,
    )
    raw_vid.unlink(missing_ok=True)
    raw_wav.unlink(missing_ok=True)
    return dst_path


@pytest.fixture()
def synthetic_video_path(tmp_path: Path) -> Path:
    """Provide a self-contained 4s 960x540 H.264/AAC MP4 in tmp_path."""
    return make_synthetic_podcast_mp4(tmp_path / "synthetic_podcast.mp4")

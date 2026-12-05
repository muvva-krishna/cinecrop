"""End-to-end perception, ASD, L1 planning, and FFmpeg render test on a self-contained MP4."""

from __future__ import annotations

from pathlib import Path

from cinecrop.media.video_io import probe_video
from cinecrop.pipeline import ReframingPipeline
from cinecrop.schemas import PlannerConfig


def test_pipeline_real_sample_video(synthetic_video_path: Path, tmp_path: Path) -> None:
    """Run ReframingPipeline on synthetic 960x540 MP4 and verify outputs."""
    out_path = tmp_path / "reframed_9x16.mp4"
    pipeline = ReframingPipeline()
    cfg = PlannerConfig(
        planner="l1_optimal",
        asd_mode="light_asd",
        aspect_ratio="9:16",
        preset_mode="podcast_smart",
        enable_vlm_judge=False,
    )

    payload = pipeline.run(
        video_path=synthetic_video_path,
        output_path=out_path,
        config=cfg,
        job_id="test_real_video",
        original_filename="synthetic_podcast.mp4",
        render_video=True,
    )

    assert payload.meta.num_frames > 0
    assert len(payload.frames) == payload.meta.num_frames
    assert payload.original_filename == "synthetic_podcast.mp4"

    # Contiguous ShotSegments covering [0, num_frames)
    assert len(payload.shots) >= 1
    assert payload.shots[0].start_frame == 0
    assert payload.shots[-1].end_frame == payload.meta.num_frames
    for i in range(len(payload.shots)):
        assert payload.shots[i].end_frame > payload.shots[i].start_frame
        if i > 0:
            assert payload.shots[i].start_frame == payload.shots[i - 1].end_frame

    # Stage timings populated
    l1_traj = payload.trajectories["l1_optimal"]
    timings = l1_traj.metrics.stage_timings_ms
    for key in (
        "probe_audio_ms",
        "shot_detect_ms",
        "detect_onnx_ms",
        "bytetrack_ms",
        "asd_ms",
        "planner_l1_optimal_ms",
        "render_ffmpeg_ms",
    ):
        assert key in timings and timings[key] >= 0.0

    # Rendered 9:16 video with valid audio stream via ffprobe
    assert out_path.is_file() and out_path.stat().st_size > 10_000
    out_meta = probe_video(out_path)
    assert out_meta.width == 540 and out_meta.height == 960
    assert out_meta.has_audio is True
    assert out_meta.audio_codec is not None

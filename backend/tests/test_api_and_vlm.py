"""FastAPI TestClient E2E tests and GeminiVLMJudge payload / graceful-skip tests."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from cinecrop.api.app import app
from cinecrop.config import SAMPLES_DIR
from cinecrop.eval import vlm_judge as vlm_mod
from cinecrop.eval.vlm_judge import GeminiVLMJudge


def test_api_health_samples_and_model_card() -> None:
    """Verify /api/health, /api/samples, and /api/model-card endpoints."""
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["ffmpeg"] is True
    assert h["ffprobe"] is True
    assert h["light_asd_onnx"] is True

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    samples = r_samples.json()["samples"]
    assert len(samples) >= 4
    sample_ids = {s["id"] for s in samples}
    assert "single_presenter" in sample_ids

    r_card = client.get("/api/model-card")
    assert r_card.status_code == 200
    assert isinstance(r_card.json(), dict)


def test_api_job_e2e_and_range_download() -> None:
    """Submit a sample job, poll until completed, fetch analysis JSON and Range-streamed MP4."""
    client = TestClient(app)

    r_create = client.post(
        "/api/jobs",
        data={
            "sample_id": "single_presenter",
            "planner": "l1_optimal",
            "asd_mode": "light_asd",
            "aspect_ratio": "9:16",
            "enable_split_screen": "true",
            "enable_vlm_judge": "false",
        },
    )
    assert r_create.status_code in (200, 201), r_create.text
    job_id = r_create.json()["job_id"]

    status_data = {}
    deadline = time.time() + 120.0
    while time.time() < deadline:
        r_poll = client.get(f"/api/jobs/{job_id}")
        assert r_poll.status_code == 200
        status_data = r_poll.json()
        if status_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    assert status_data.get("status") == "completed", f"Job failed or timed out: {status_data}"

    r_analysis = client.get(f"/api/jobs/{job_id}/analysis")
    assert r_analysis.status_code == 200
    analysis = r_analysis.json()
    assert analysis["job_id"] == job_id
    assert "l1_optimal" in analysis["trajectories"]
    assert len(analysis["frames"]) == analysis["meta"]["num_frames"]

    # Full download
    r_video = client.get(f"/api/jobs/{job_id}/video/reframed")
    assert r_video.status_code == 200
    assert len(r_video.content) > 10_000

    # HTTP Range request for scrubbing
    r_range = client.get(
        f"/api/jobs/{job_id}/video/reframed",
        headers={"Range": "bytes=0-1023"},
    )
    assert r_range.status_code == 206
    assert len(r_range.content) == 1024
    assert r_range.headers["Content-Range"].startswith("bytes 0-1023/")


def test_vlm_judge_payload_and_graceful_skip(monkeypatch, tmp_path: Path) -> None:
    """Verify GeminiVLMJudge multimodal payload format and status='skipped' when ADC is absent."""
    judge = GeminiVLMJudge()
    sample_clip = SAMPLES_DIR / "single_presenter.mp4"
    assert sample_clip.is_file()

    pairs = judge.build_keyframe_jpegs(sample_clip, sample_clip, num_pairs=2)
    assert len(pairs) == 2
    parts = judge.build_request_parts(pairs)
    assert parts[0]["text"] == judge.PROMPT
    inline_parts = [p for p in parts if "inlineData" in p]
    assert len(inline_parts) == 2
    for ip in inline_parts:
        assert ip["inlineData"]["mimeType"] == "image/jpeg"
        decoded = base64.b64decode(ip["inlineData"]["data"])
        assert decoded[:2] == b"\xff\xd8"  # JPEG magic bytes

    # Simulate missing ADC & missing GEMINI_API_KEY
    monkeypatch.setattr(vlm_mod, "_mint_adc_token", lambda _gcloud_bin: (None, None))
    monkeypatch.setattr(
        vlm_mod,
        "get_settings",
        lambda: SimpleNamespace(
            gcp_project_id="",
            gcp_location="global",
            gemini_vlm_model="gemini-4-hydrogen",
            gemini_fallback_models=[],
            gemini_api_key="",
            gcloud_bin=None,
        ),
    )

    res = judge.evaluate(sample_clip, tmp_path / "nonexistent.mp4")
    assert res.status == "skipped"
    assert res.reason is not None

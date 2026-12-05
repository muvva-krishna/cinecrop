"""FastAPI TestClient E2E tests (presets, upload, replan, persistence, clip export) and VLM skip."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from cinecrop.api.app import app
from cinecrop.eval import vlm_judge as vlm_mod
from cinecrop.eval.vlm_judge import GeminiVLMJudge
from cinecrop.media.video_io import probe_video


def test_api_health_presets_and_model_card() -> None:
    """Verify /api/health, /api/presets, /api/samples, and /api/model-card endpoints."""
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["ffmpeg"] is True
    assert h["ffprobe"] is True
    assert h["light_asd_onnx"] is True

    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    pj = r_presets.json()
    assert {p["id"] for p in pj["presets"]} == {
        "podcast_smart",
        "speaker_focus",
        "split_cohost",
        "product_demo",
    }
    assert {c["id"] for c in pj["clip_modes"]} == {
        "full",
        "remove_silence",
        "best_moments",
        "custom_trim",
    }

    r_card = client.get("/api/model-card")
    assert r_card.status_code == 200
    assert isinstance(r_card.json(), dict)


def test_api_upload_replan_hd_persistence_and_delete(synthetic_video_path: Path) -> None:
    """Upload a video, verify persistence in GET /api/jobs, upgrade 720p->1080p via replan, and delete."""
    client = TestClient(app)

    with synthetic_video_path.open("rb") as f:
        r_create = client.post(
            "/api/jobs",
            files={"file": ("my_podcast.mp4", f, "video/mp4")},
            data={
                "preset_mode": "podcast_smart",
                "clip_mode": "full",
                "aspect_ratio": "9:16",
                "export_resolution": "standard",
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
        time.sleep(0.3)

    assert status_data.get("status") == "completed", status_data

    # Verify job appears in GET /api/jobs with original filename
    r_list = client.get("/api/jobs")
    assert r_list.status_code == 200
    listed = [j for j in r_list.json()["jobs"] if j["job_id"] == job_id]
    assert len(listed) == 1
    assert listed[0]["original_filename"] == "my_podcast.mp4"

    # Post-render upgrade to 1080p HD + remove_silence via /replan
    r_replan = client.post(
        f"/api/jobs/{job_id}/replan",
        json={
            "planner": "l1_optimal",
            "asd_mode": "light_asd",
            "aspect_ratio": "9:16",
            "preset_mode": "speaker_focus",
            "clip_mode": "remove_silence",
            "export_resolution": "hd_1080p",
        },
    )
    assert r_replan.status_code == 200, r_replan.text
    rep = r_replan.json()
    assert rep["analysis"]["config"]["export_resolution"] == "hd_1080p"
    assert rep["analysis"]["trimmed_duration_sec"] < 4.0

    # Verify Range streaming works on reframed output
    r_range = client.get(
        f"/api/jobs/{job_id}/video/reframed",
        headers={"Range": "bytes=0-1023"},
    )
    assert r_range.status_code == 206
    assert len(r_range.content) == 1024

    # Verify clip export
    r_clip = client.post(
        f"/api/jobs/{job_id}/export-clip",
        json={"start_sec": 0.2, "end_sec": 2.0, "clip_id": "hook_1"},
    )
    assert r_clip.status_code == 200, r_clip.text
    r_dl = client.get(r_clip.json()["clip_url"])
    assert r_dl.status_code == 200
    assert len(r_dl.content) > 5_000

    # Verify rendered MP4 dimensions are 1080x1920
    from cinecrop.config import JOBS_DIR

    meta_hd = probe_video(JOBS_DIR / job_id / "reframed.mp4")
    assert meta_hd.width == 1080 and meta_hd.height == 1920

    # Delete job cleanly
    r_del = client.delete(f"/api/jobs/{job_id}")
    assert r_del.status_code == 200
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_vlm_judge_payload_and_graceful_skip(
    synthetic_video_path: Path, monkeypatch, tmp_path: Path
) -> None:
    """Verify GeminiVLMJudge multimodal payload format and status='skipped' when ADC is absent."""
    judge = GeminiVLMJudge()
    pairs = judge.build_keyframe_jpegs(synthetic_video_path, synthetic_video_path, num_pairs=2)
    assert len(pairs) == 2
    parts = judge.build_request_parts(pairs)
    assert parts[0]["text"] == judge.PROMPT
    inline_parts = [p for p in parts if "inlineData" in p]
    assert len(inline_parts) == 2
    for ip in inline_parts:
        assert ip["inlineData"]["mimeType"] == "image/jpeg"
        decoded = base64.b64decode(ip["inlineData"]["data"])
        assert decoded[:2] == b"\xff\xd8"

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

    res = judge.evaluate(synthetic_video_path, tmp_path / "nonexistent.mp4")
    assert res.status == "skipped"
    assert res.reason is not None

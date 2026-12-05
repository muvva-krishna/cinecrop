"""Gemini VLM Cinematography Judge via Vertex AI ADC (with API key fallback)."""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from cinecrop.config import get_settings
from cinecrop.media.video_io import probe_video
from cinecrop.schemas import VLMJudgeResult


@contextmanager
def _force_ipv4() -> Iterator[None]:
    """Force IPv4 DNS resolution during Google API calls to avoid broken IPv6 routes."""
    orig_getaddrinfo = socket.getaddrinfo

    def ipv4_getaddrinfo(
        host: Any,
        port: Any,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[Any]:
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = ipv4_getaddrinfo  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]


def _http_post_json(
    url: str,
    payload: dict[str, Any] | bytes,
    headers: dict[str, str],
    timeout: float = 45.0,
) -> dict[str, Any]:
    if isinstance(payload, dict):
        body = json.dumps(payload).encode("utf-8")
    else:
        body = payload
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with _force_ipv4():
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    return json.loads(raw)


def _find_adc_file() -> Path | None:
    env_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    default_adc = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    if default_adc.is_file():
        return default_adc
    return None


def _mint_adc_token(gcloud_bin: str | None) -> tuple[str | None, str | None]:
    """Mint an OAuth2 access token from ADC JSON or gcloud CLI."""
    adc_path = _find_adc_file()
    if adc_path is not None:
        try:
            creds = json.loads(adc_path.read_text(encoding="utf-8"))
            if creds.get("type") == "authorized_user" and creds.get("refresh_token"):
                form = urllib.parse.urlencode(
                    {
                        "client_id": creds["client_id"],
                        "client_secret": creds["client_secret"],
                        "refresh_token": creds["refresh_token"],
                        "grant_type": "refresh_token",
                    }
                ).encode("utf-8")
                tok_resp = _http_post_json(
                    "https://oauth2.googleapis.com/token",
                    form,
                    {"Content-Type": "application/x-www-form-urlencoded"},
                    timeout=15.0,
                )
                token = tok_resp.get("access_token")
                if token:
                    return str(token), creds.get("quota_project_id")
        except Exception:
            pass

    if gcloud_bin:
        for args in (
            [gcloud_bin, "auth", "application-default", "print-access-token"],
            [gcloud_bin, "auth", "print-access-token"],
        ):
            try:
                res = subprocess.run(args, capture_output=True, text=True, timeout=15, check=False)
                tok = res.stdout.strip()
                if res.returncode == 0 and tok:
                    return tok, None
            except Exception:
                continue

    return None, None


def _sample_keyframe_indices(num_frames: int, k: int = 4) -> list[int]:
    if num_frames <= 0:
        return []
    if num_frames <= k:
        return list(range(num_frames))
    # Evenly spaced interior keyframes (15%, 38%, 62%, 85%)
    fracs = np.linspace(0.15, 0.85, k)
    return sorted({int(round(f * (num_frames - 1))) for f in fracs})


def _read_frame_at(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _compose_side_by_side_jpeg(
    orig_bgr: np.ndarray,
    reframed_bgr: np.ndarray,
    label: str,
    target_h: int = 360,
) -> bytes:
    """Composite labeled before/after keyframe pair into a compact JPEG."""
    oh, ow = orig_bgr.shape[:2]
    rh, rw = reframed_bgr.shape[:2]

    orig_w_scaled = max(1, int(round(ow * (target_h / max(1, oh)))))
    ref_w_scaled = max(1, int(round(rw * (target_h / max(1, rh)))))

    orig_r = cv2.resize(orig_bgr, (orig_w_scaled, target_h), interpolation=cv2.INTER_AREA)
    ref_r = cv2.resize(reframed_bgr, (ref_w_scaled, target_h), interpolation=cv2.INTER_AREA)

    gap = np.full((target_h, 12, 3), 24, dtype=np.uint8)
    canvas = np.hstack([orig_r, gap, ref_r])

    # Header bar with labels
    header = np.full((32, canvas.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(
        header,
        f"{label} | ORIGINAL (16:9)",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 230, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        "REFRAMED",
        (orig_w_scaled + 22, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (110, 231, 183),
        1,
        cv2.LINE_AA,
    )
    panel = np.vstack([header, canvas])
    ok, buf = cv2.imencode(".jpg", panel, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode VLM judge keyframe JPEG")
    return buf.tobytes()


class GeminiVLMJudge:
    """Evaluates reframed video quality using Gemini VLM on Vertex AI ADC or Gemini API."""

    PROMPT = (
        "You are a senior cinematography & video reframing evaluator. "
        "Each attached image shows a side-by-side keyframe pair: ORIGINAL (left) and REFRAMED (right). "
        "Score the reframing quality from 1.0 to 10.0 on:\n"
        "1. subject_framing: Is the primary subject / active speaker cleanly centered or rule-of-thirds framed?\n"
        "2. headroom_and_clipping: Are faces, heads, and eyes unclipped with natural headroom?\n"
        "3. composition_aesthetics: Does the crop look intentional, balanced, and cinematic?\n"
        "4. context_preservation: Is essential visual action/context preserved?\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "subject_framing": <float 1-10>,\n'
        '  "headroom_and_clipping": <float 1-10>,\n'
        '  "composition_aesthetics": <float 1-10>,\n'
        '  "context_preservation": <float 1-10>,\n'
        '  "critiques": [\n'
        '    {"keyframe": 1, "timestamp_sec": <float>, "score": <float 1-10>, "note": "<concise critique>"}\n'
        "  ]\n"
        "}"
    )

    def build_keyframe_jpegs(
        self,
        original_video: str | Path,
        reframed_video: str | Path,
        num_pairs: int = 4,
    ) -> list[tuple[int, float, bytes]]:
        """Extract evenly spaced before/after keyframe pairs as labeled JPEG bytes."""
        orig_path = Path(original_video)
        ref_path = Path(reframed_video)
        meta = probe_video(orig_path)
        indices = _sample_keyframe_indices(meta.num_frames, k=num_pairs)

        pairs: list[tuple[int, float, bytes]] = []
        for idx in indices:
            orig_bgr = _read_frame_at(orig_path, idx)
            ref_bgr = _read_frame_at(ref_path, idx)
            if orig_bgr is None or ref_bgr is None:
                continue
            ts = round(idx / max(1.0, meta.fps), 2)
            jpg = _compose_side_by_side_jpeg(
                orig_bgr,
                ref_bgr,
                label=f"KF#{len(pairs) + 1} t={ts:.2f}s",
            )
            pairs.append((idx, ts, jpg))
        return pairs

    def build_request_parts(
        self,
        keyframe_jpegs: list[tuple[int, float, bytes]],
    ) -> list[dict[str, Any]]:
        """Build Gemini multimodal parts payload with inlineData JPEGs."""
        parts: list[dict[str, Any]] = [{"text": self.PROMPT}]
        for k_i, (f_idx, ts, jpg_bytes) in enumerate(keyframe_jpegs, start=1):
            parts.append({"text": f"Keyframe {k_i} (frame={f_idx}, timestamp_sec={ts:.2f}):"})
            parts.append(
                {
                    "inlineData": {
                        "mimeType": "image/jpeg",
                        "data": base64.b64encode(jpg_bytes).decode("ascii"),
                    }
                }
            )
        return parts

    def evaluate(
        self,
        original_video: str | Path,
        reframed_video: str | Path,
        num_pairs: int = 4,
    ) -> VLMJudgeResult:
        """Evaluate reframed video via Vertex AI ADC or GEMINI_API_KEY; skip gracefully if unconfigured."""
        settings = get_settings()
        token, quota_project = _mint_adc_token(settings.gcloud_bin)
        project_id = settings.gcp_project_id or quota_project or ""
        api_key = settings.gemini_api_key

        use_vertex = bool(token and project_id)
        use_api_key = bool(api_key)

        if not use_vertex and not use_api_key:
            return VLMJudgeResult(
                status="skipped",
                project_id=project_id or None,
                reason="Neither Vertex AI ADC credentials nor GEMINI_API_KEY is configured.",
            )

        try:
            pairs = self.build_keyframe_jpegs(original_video, reframed_video, num_pairs=num_pairs)
            if not pairs:
                return VLMJudgeResult(
                    status="error",
                    project_id=project_id or None,
                    reason="No valid keyframes could be extracted for VLM evaluation.",
                )
            parts = self.build_request_parts(pairs)
        except Exception as exc:
            return VLMJudgeResult(
                status="error",
                project_id=project_id or None,
                reason=f"Keyframe preparation failed: {exc}",
            )

        models_to_try = [settings.gemini_vlm_model, *settings.gemini_fallback_models]
        # Deduplicate while preserving order
        seen: set[str] = set()
        ordered_models = [m for m in models_to_try if m and not (m in seen or seen.add(m))]

        body = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        last_err = ""
        for model in ordered_models:
            try:
                if use_vertex:
                    loc = settings.gcp_location or "global"
                    host = (
                        "aiplatform.googleapis.com"
                        if loc == "global"
                        else f"{loc}-aiplatform.googleapis.com"
                    )
                    url = (
                        f"https://{host}/v1/projects/{project_id}/locations/{loc}"
                        f"/publishers/google/models/{model}:generateContent"
                    )
                    headers = {
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    }
                    if quota_project or project_id:
                        headers["x-goog-user-project"] = quota_project or project_id
                else:
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{model}:generateContent?key={urllib.parse.quote(api_key)}"
                    )
                    headers = {"Content-Type": "application/json"}

                resp_json = _http_post_json(url, body, headers, timeout=45.0)
                parsed = self._parse_response(resp_json)
                return VLMJudgeResult(
                    status="ok",
                    model=model,
                    project_id=project_id or None,
                    subject_framing=parsed["subject_framing"],
                    headroom_and_clipping=parsed["headroom_and_clipping"],
                    composition_aesthetics=parsed["composition_aesthetics"],
                    context_preservation=parsed["context_preservation"],
                    composite_score=parsed["composite_score"],
                    critiques=parsed["critiques"],
                    usage=resp_json.get("usageMetadata", {}),
                )
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
                last_err = f"HTTP {exc.code} on {model}: {err_body}"
            except Exception as exc:
                last_err = f"{type(exc).__name__} on {model}: {exc}"

        return VLMJudgeResult(
            status="error",
            model=ordered_models[0] if ordered_models else None,
            project_id=project_id or None,
            reason=last_err or "All Gemini VLM model attempts failed.",
        )

    @staticmethod
    def _parse_response(resp_json: dict[str, Any]) -> dict[str, Any]:
        candidates = resp_json.get("candidates") or []
        if not candidates:
            raise ValueError("Empty candidates in Gemini response")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
        data = json.loads(text)

        sf = float(data["subject_framing"])
        hc = float(data["headroom_and_clipping"])
        ca = float(data["composition_aesthetics"])
        cp = float(data["context_preservation"])
        comp = round((sf + hc + ca + cp) / 4.0, 2)
        critiques = data.get("critiques", [])
        if not isinstance(critiques, list):
            critiques = []
        return {
            "subject_framing": round(sf, 2),
            "headroom_and_clipping": round(hc, 2),
            "composition_aesthetics": round(ca, 2),
            "context_preservation": round(cp, 2),
            "composite_score": comp,
            "critiques": critiques,
        }

"""Export Light-ASD PyTorch checkpoint to ONNX, verify parity, and write model card."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from cinecrop.config import WEIGHTS_DIR
from cinecrop.models.light_asd_arch import LightASDNet

LIGHT_ASD_URL = "https://raw.githubusercontent.com/Junhua-Liao/Light-ASD/main/weight/pretrain_AVA_CVPR.model"
CKPT_PATH = WEIGHTS_DIR / "pretrain_AVA_CVPR.model"
ONNX_PATH = WEIGHTS_DIR / "light_asd.onnx"
MODEL_CARD_PATH = WEIGHTS_DIR / "asd_model_card.json"


def download_checkpoint(ckpt_path: Path = CKPT_PATH) -> Path:
    """Download pretrain_AVA_CVPR.model if missing."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt_path.exists() or ckpt_path.stat().st_size == 0:
        urllib.request.urlretrieve(LIGHT_ASD_URL, ckpt_path)
    return ckpt_path


def load_pretrained_light_asd(ckpt_path: Path = CKPT_PATH) -> LightASDNet:
    """Load LightASDNet from checkpoint with strict=True."""
    ckpt_path = download_checkpoint(ckpt_path)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Strip optional DataParallel 'module.' prefix if ever present
    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    net = LightASDNet()
    net.load_state_dict(cleaned, strict=True)
    net.eval()
    return net


def export_and_verify(
    ckpt_path: Path = CKPT_PATH,
    onnx_path: Path = ONNX_PATH,
    model_card_path: Path = MODEL_CARD_PATH,
    window_frames: int = 25,
) -> dict:
    """Export LightASDNet to ONNX, verify PyTorch vs ORT parity, and write model card JSON."""
    net = load_pretrained_light_asd(ckpt_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_audio = torch.randn(1, window_frames * 4, 13, dtype=torch.float32)
    dummy_visual = torch.randint(0, 256, (1, window_frames, 112, 112), dtype=torch.float32)

    torch.onnx.export(
        net,
        (dummy_audio, dummy_visual),
        str(onnx_path),
        input_names=["audio_feature", "visual_feature"],
        output_names=["asd_probs"],
        dynamic_axes={
            "audio_feature": {0: "batch", 1: "audio_steps"},
            "visual_feature": {0: "batch", 1: "video_frames"},
            "asd_probs": {0: "batch", 1: "video_frames"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify numerical parity across two different window lengths
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_abs_diff = 0.0
    for t_v in (window_frames, 16):
        rng = np.random.default_rng(42 + t_v)
        audio_np = rng.standard_normal((1, t_v * 4, 13), dtype=np.float32)
        visual_np = rng.integers(0, 256, size=(1, t_v, 112, 112)).astype(np.float32)
        with torch.no_grad():
            pt_out = net(torch.from_numpy(audio_np), torch.from_numpy(visual_np)).numpy()
        ort_out = sess.run(["asd_probs"], {"audio_feature": audio_np, "visual_feature": visual_np})[0]
        diff = float(np.max(np.abs(pt_out - ort_out)))
        max_abs_diff = max(max_abs_diff, diff)

    if max_abs_diff >= 1e-4:
        raise AssertionError(f"PyTorch vs ONNX parity failed: max_abs_diff={max_abs_diff:.6e} >= 1e-4")

    # Benchmark CPU latency per 25-frame (1s) window
    bench_audio = np.random.default_rng(0).standard_normal((1, window_frames * 4, 13), dtype=np.float32)
    bench_visual = np.random.default_rng(1).integers(0, 256, size=(1, window_frames, 112, 112)).astype(np.float32)
    for _ in range(3):
        sess.run(["asd_probs"], {"audio_feature": bench_audio, "visual_feature": bench_visual})
    n_runs = 15
    t0 = time.perf_counter()
    for _ in range(n_runs):
        sess.run(["asd_probs"], {"audio_feature": bench_audio, "visual_feature": bench_visual})
    cpu_ms_per_window = ((time.perf_counter() - t0) / n_runs) * 1000.0

    total_params = sum(p.numel() for p in net.parameters())
    onnx_bytes = onnx_path.stat().st_size

    card = {
        "model_name": "Light-ASD (CVPR 2023)",
        "source_repo": "Junhua-Liao/Light-ASD",
        "checkpoint": ckpt_path.name,
        "onnx_file": onnx_path.name,
        "opset_version": 17,
        "total_params": int(total_params),
        "onnx_size_bytes": int(onnx_bytes),
        "onnx_size_mb": round(onnx_bytes / (1024 * 1024), 3),
        "parity_max_abs_diff": float(max_abs_diff),
        "parity_passed": bool(max_abs_diff < 1e-4),
        "cpu_ms_per_window": round(cpu_ms_per_window, 2),
        "window_frames": int(window_frames),
        "audio_sample_rate_hz": 16000,
        "mfcc_rate_hz": 100,
        "mfcc_dim": 13,
        "visual_input_size": [112, 112],
    }
    model_card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def ensure_light_asd_onnx() -> Path:
    """Ensure light_asd.onnx and asd_model_card.json exist on disk."""
    if not ONNX_PATH.exists() or not MODEL_CARD_PATH.exists():
        export_and_verify()
    return ONNX_PATH


if __name__ == "__main__":
    info = export_and_verify()
    print(json.dumps(info, indent=2))

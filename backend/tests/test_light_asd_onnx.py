"""Tests for Light-ASD ONNX export, PyTorch vs ONNX Runtime parity, and inference bounds."""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort
import pytest
import torch

from cinecrop.config import WEIGHTS_DIR
from cinecrop.models.asd_inference import LightASDInferencer
from cinecrop.models.export_light_asd import CKPT_PATH, MODEL_CARD_PATH, ONNX_PATH, load_pretrained_light_asd


def test_light_asd_onnx_and_model_card_exist() -> None:
    """Verify exported ONNX weights, checkpoint, and model card exist on disk."""
    assert ONNX_PATH.exists() and ONNX_PATH.stat().st_size > 1_000_000
    assert CKPT_PATH.exists() and CKPT_PATH.stat().st_size > 1_000_000
    assert MODEL_CARD_PATH.exists()

    card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    assert card["onnx_exists"] is True if "onnx_exists" in card else "model_name" in card or "num_parameters" in card
    assert WEIGHTS_DIR == ONNX_PATH.parent


@pytest.mark.parametrize("window_frames", [16, 25])
def test_pytorch_vs_onnx_numerical_parity(window_frames: int) -> None:
    """Verify PyTorch LightASDNet and ONNX Runtime match within max_abs_diff < 1e-4."""
    net = load_pretrained_light_asd(CKPT_PATH)
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(100 + window_frames)
    audio_np = rng.standard_normal((1, window_frames * 4, 13), dtype=np.float32)
    visual_np = rng.integers(0, 256, size=(1, window_frames, 112, 112)).astype(np.float32)

    with torch.no_grad():
        pt_out = net(torch.from_numpy(audio_np), torch.from_numpy(visual_np)).numpy()

    ort_out = sess.run(["asd_probs"], {"audio_feature": audio_np, "visual_feature": visual_np})[0]

    assert pt_out.shape == (1, window_frames)
    assert ort_out.shape == (1, window_frames)
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    assert max_abs_diff < 1e-4, f"max_abs_diff={max_abs_diff:.6e} >= 1e-4"


def test_light_asd_inferencer_output_bounds() -> None:
    """Verify LightASDInferencer returns finite probabilities in [0, 1] for valid inputs."""
    inferencer = LightASDInferencer(onnx_path=ONNX_PATH)
    rng = np.random.default_rng(7)
    audio_mfcc = rng.standard_normal((100, 13), dtype=np.float32)
    face_crops = rng.integers(0, 256, size=(25, 112, 112)).astype(np.float32)

    probs = inferencer.score_window(audio_mfcc, face_crops)
    assert probs.shape == (25,)
    assert np.all(np.isfinite(probs))
    assert float(np.min(probs)) >= 0.0
    assert float(np.max(probs)) <= 1.0

    # Empty window edge case
    empty_probs = inferencer.score_window(
        np.zeros((0, 13), dtype=np.float32),
        np.zeros((0, 112, 112), dtype=np.float32),
    )
    assert empty_probs.shape == (0,)

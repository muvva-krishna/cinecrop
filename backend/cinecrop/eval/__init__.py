"""Evaluation metrics, VLM judge, and benchmark runner for CineCrop."""

from cinecrop.eval.metrics import compute_trajectory_metrics
from cinecrop.eval.vlm_judge import GeminiVLMJudge

__all__ = ["GeminiVLMJudge", "compute_trajectory_metrics"]

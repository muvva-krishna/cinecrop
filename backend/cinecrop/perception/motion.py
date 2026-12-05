"""Lightweight Farneback optical flow fallback and 24x14 attention grid."""

from __future__ import annotations

import cv2
import numpy as np


class MotionEstimator:
    """Computes downsampled Farneback optical flow magnitude, centroid, and 24x14 attention grid."""

    GRID_W = 24
    GRID_H = 14
    WORK_W = 192  # 24 * 8
    WORK_H = 112  # 14 * 8

    def __init__(self, noise_floor: float = 0.5) -> None:
        self.noise_floor = noise_floor
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        """Reset previous frame state (e.g., on shot cut)."""
        self._prev_gray = None

    def update(
        self, frame_bgr: np.ndarray
    ) -> tuple[tuple[float, float] | None, float, list[list[float]]]:
        """
        Process next BGR frame and return:
            - motion_centroid: (cx, cy) normalized in [0, 1] or None if negligible motion
            - motion_conf: confidence scalar in [0, 1]
            - attention_grid: 14x24 (H x W) normalized float grid in [0, 1]
        """
        small = cv2.resize(frame_bgr, (self.WORK_W, self.WORK_H), interpolation=cv2.INTER_AREA)
        curr_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            self._prev_gray = curr_gray
            zeros = [[0.0] * self.GRID_W for _ in range(self.GRID_H)]
            return None, 0.0, zeros

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray,
            curr_gray,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=11,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        self._prev_gray = curr_gray

        mag = np.hypot(flow[..., 0], flow[..., 1])
        mag_clean = np.maximum(0.0, mag - self.noise_floor)

        # 24x14 attention grid (shape 14x24)
        grid_raw = cv2.resize(mag_clean, (self.GRID_W, self.GRID_H), interpolation=cv2.INTER_AREA)
        peak = float(grid_raw.max())
        denom = max(peak, 2.0)
        grid_norm = np.clip(grid_raw / denom, 0.0, 1.0)
        attention_grid = [[round(float(v), 3) for v in row] for row in grid_norm]

        total_mass = float(mag_clean.sum())
        if total_mass <= 1e-2 or peak < 0.35:
            return None, 0.0, attention_grid

        ys, xs = np.mgrid[0 : self.WORK_H, 0 : self.WORK_W]
        cx = float((xs * mag_clean).sum() / total_mass) / float(self.WORK_W)
        cy = float((ys * mag_clean).sum() / total_mass) / float(self.WORK_H)
        motion_conf = float(min(1.0, peak / 6.0))
        return (round(cx, 4), round(cy, 4)), round(motion_conf, 4), attention_grid

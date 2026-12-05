"""Facial expression deviation & reaction spike detection using MediaPipe Face Landmarker blendshapes."""

from __future__ import annotations

import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from cinecrop.config import WEIGHTS_DIR
from cinecrop.schemas import BBox, FramePerception, TrackedSubject

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)
FACE_LANDMARKER_PATH = WEIGHTS_DIR / "face_landmarker.task"

REACTION_BLENDSHAPES: tuple[str, ...] = (
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "eyeWideLeft",
    "eyeWideRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "jawOpen",
    "mouthPucker",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
)
_IDX = {name: i for i, name in enumerate(REACTION_BLENDSHAPES)}


def ensure_face_landmarker_task(path: Path = FACE_LANDMARKER_PATH) -> Path | None:
    """Download face_landmarker.task if missing; return None on offline/download failure."""
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(FACE_LANDMARKER_URL, headers={"User-Agent": "CineCrop/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp, path.open("wb") as out:
            out.write(resp.read())
        if path.is_file() and path.stat().st_size > 100_000:
            return path
    except Exception:
        path.unlink(missing_ok=True)
    return None


def _crop_padded_face(
    frame_bgr: np.ndarray,
    face_bbox: BBox | None,
    person_bbox: BBox,
    pad_scale: float = 1.65,
) -> np.ndarray | None:
    h, w = frame_bgr.shape[:2]
    if face_bbox is not None:
        box = face_bbox
    else:
        box = BBox(
            x1=person_bbox.x1 + 0.15 * person_bbox.w,
            y1=person_bbox.y1,
            x2=person_bbox.x2 - 0.15 * person_bbox.w,
            y2=person_bbox.y1 + 0.42 * person_bbox.h,
        )

    cx = box.cx * w
    cy = box.cy * h
    side = max(box.w * w, box.h * h) * pad_scale
    half = max(side * 0.5, 24.0)

    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(w, int(round(cx + half)))
    y2 = min(h, int(round(cy + half)))
    if x2 - x1 < 24 or y2 - y1 < 24:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    # Resize large crops down to <= 256px for fast CPU inference
    max_dim = max(crop.shape[:2])
    if max_dim > 256:
        s = 256.0 / max_dim
        crop = cv2.resize(
            crop,
            (max(24, int(round(crop.shape[1] * s))), max(24, int(round(crop.shape[0] * s)))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def _classify_expression_label(delta: np.ndarray) -> str:
    surprise = (
        max(0.0, float(delta[_IDX["browInnerUp"]]))
        + 0.5 * max(0.0, float(delta[_IDX["browOuterUpLeft"]] + delta[_IDX["browOuterUpRight"]]))
        + 0.6 * max(0.0, float(delta[_IDX["eyeWideLeft"]] + delta[_IDX["eyeWideRight"]]))
        + 0.3 * max(0.0, float(delta[_IDX["jawOpen"]]))
    )
    smile = (
        0.7 * max(0.0, float(delta[_IDX["mouthSmileLeft"]] + delta[_IDX["mouthSmileRight"]]))
        + 0.5 * max(0.0, float(delta[_IDX["cheekSquintLeft"]] + delta[_IDX["cheekSquintRight"]]))
    )
    skeptic = (
        0.7 * max(0.0, float(delta[_IDX["browDownLeft"]] + delta[_IDX["browDownRight"]]))
        + 0.5 * max(0.0, float(delta[_IDX["noseSneerLeft"]] + delta[_IDX["noseSneerRight"]]))
        + 0.5 * max(0.0, float(delta[_IDX["mouthFrownLeft"]] + delta[_IDX["mouthFrownRight"]]))
    )
    best_val, best_lbl = max(
        (surprise, "surprise"),
        (smile, "smile"),
        (skeptic, "skeptic"),
        key=lambda x: x[0],
    )
    return best_lbl if best_val >= 0.08 else "reaction"


class ExpressionAnalyzer:
    """Adaptive-sampling facial expression deviation detector (MediaPipe Blendshapes + fallback)."""

    def __init__(self, max_faces_per_frame: int = 4, target_hz: float = 10.0) -> None:
        self.max_faces_per_frame = max_faces_per_frame
        self.target_hz = target_hz
        self._landmarker = None
        self._mp = None
        self._init_attempted = False

    def _ensure_landmarker(self) -> bool:
        if self._init_attempted:
            return self._landmarker is not None
        self._init_attempted = True
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            task_path = ensure_face_landmarker_task()
            if task_path is None:
                return False

            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.35,
                min_face_presence_confidence=0.35,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
            self._mp = mp
            return True
        except Exception:
            self._landmarker = None
            return False

    def _extract_blendshapes(self, rgb_crop: np.ndarray) -> np.ndarray | None:
        if self._landmarker is None or self._mp is None:
            return None
        try:
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_crop)
            res = self._landmarker.detect(mp_img)
            if not res.face_blendshapes:
                return None
            cats = res.face_blendshapes[0]
            by_name = {c.category_name: float(c.score) for c in cats}
            return np.array([by_name.get(name, 0.0) for name in REACTION_BLENDSHAPES], dtype=np.float32)
        except Exception:
            return None

    def analyze_frames(
        self,
        frames: list[FramePerception],
        video_frames_bgr: Sequence[np.ndarray],
        fps: float,
    ) -> list[FramePerception]:
        """Populate expression_score and expression_label on person tracks using adaptive sampling."""
        if not frames or not video_frames_bgr:
            return frames

        use_mp = self._ensure_landmarker()
        stride = max(1, int(round(max(fps, 1.0) / self.target_hz)))
        n = min(len(frames), len(video_frames_bgr))

        # Per-track rolling neutral baseline & variance
        mu_map: dict[int, np.ndarray] = {}
        var_map: dict[int, np.ndarray] = {}
        prev_gray_map: dict[int, np.ndarray] = {}
        sampled_scores: dict[int, list[tuple[int, float, str | None]]] = defaultdict(list)

        sample_indices = set(range(0, n, stride))
        sample_indices.add(n - 1)

        for pos in sorted(sample_indices):
            fp = frames[pos]
            frame_bgr = video_frames_bgr[pos]
            persons = [t for t in fp.tracks if t.label == "person"]
            if not persons:
                continue

            # Prioritize faces with largest visual prominence / ASD / face box
            persons_ranked = sorted(
                persons,
                key=lambda t: (
                    (0.4 if t.face_bbox is not None else 0.0)
                    + 0.4 * t.asd_score
                    + min(0.5, t.bbox.w * t.bbox.h * 5.0)
                ),
                reverse=True,
            )[: self.max_faces_per_frame]

            for tr in persons_ranked:
                rgb_crop = _crop_padded_face(frame_bgr, tr.face_bbox, tr.bbox)
                if rgb_crop is None:
                    continue

                score = 0.0
                label: str | None = None

                if use_mp:
                    vec = self._extract_blendshapes(rgb_crop)
                    if vec is not None:
                        tid = tr.track_id
                        if tid not in mu_map:
                            mu_map[tid] = vec.copy()
                            var_map[tid] = np.full(len(REACTION_BLENDSHAPES), 0.015**2, dtype=np.float32)
                            score = 0.0
                        else:
                            delta = vec - mu_map[tid]
                            std = np.sqrt(np.maximum(var_map[tid], 0.015**2))
                            z = np.abs(delta) / std

                            # Suppress normal mouth-opening speech motion when person is actively speaking
                            weights = np.ones(len(REACTION_BLENDSHAPES), dtype=np.float32)
                            if tr.is_speaking or tr.asd_score >= 0.45:
                                weights[_IDX["jawOpen"]] = 0.30
                                weights[_IDX["mouthPucker"]] = 0.50
                            else:
                                weights[_IDX["jawOpen"]] = 0.90

                            # Weight upper-face & emotional cues higher
                            for k_name in ("browInnerUp", "browOuterUpLeft", "browOuterUpRight", "eyeWideLeft", "eyeWideRight", "mouthSmileLeft", "mouthSmileRight"):
                                weights[_IDX[k_name]] = 1.25

                            z_weighted = z * weights
                            agg_z = 0.55 * float(np.sqrt(np.mean(z_weighted**2))) + 0.45 * float(
                                np.percentile(z_weighted, 85)
                            )
                            score = float(np.clip((agg_z - 1.35) / 3.2, 0.0, 1.0))

                            # Update rolling baseline slowly on spikes so reactions stay visible
                            alpha = 0.02 if score >= 0.40 else 0.12
                            mu_map[tid] = (1.0 - alpha) * mu_map[tid] + alpha * vec
                            var_map[tid] = (1.0 - alpha) * var_map[tid] + alpha * (delta**2)

                            if score >= 0.40:
                                label = _classify_expression_label(delta)
                else:
                    # Lightweight pixel-delta fallback on normalized grayscale face patch
                    gray = cv2.resize(cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY), (48, 48)).astype(
                        np.float32
                    ) / 255.0
                    tid = tr.track_id
                    if tid in prev_gray_map:
                        diff = float(np.mean(np.abs(gray[:30, :] - prev_gray_map[tid][:30, :])))
                        score = float(np.clip((diff - 0.035) / 0.10, 0.0, 1.0))
                        if score >= 0.45:
                            label = "reaction"
                    prev_gray_map[tid] = gray

                sampled_scores[tr.track_id].append((pos, round(score, 4), label))

        # Interpolate sampled expression scores across all frames per track_id
        interp_map: dict[int, dict[int, tuple[float, str | None]]] = {}
        for tid, pts in sampled_scores.items():
            pts.sort(key=lambda x: x[0])
            per_frame: dict[int, tuple[float, str | None]] = {}
            for idx_p, (p0, s0, l0) in enumerate(pts):
                per_frame[p0] = (s0, l0)
                if idx_p + 1 < len(pts):
                    p1, s1, l1 = pts[idx_p + 1]
                    span = max(1, p1 - p0)
                    for k in range(p0 + 1, p1):
                        t = (k - p0) / span
                        s_interp = (1.0 - t) * s0 + t * s1
                        lbl = l0 if (l0 and t < 0.5) else (l1 if l1 and t >= 0.5 else (l0 or l1))
                        per_frame[k] = (round(float(s_interp), 4), lbl if s_interp >= 0.35 else None)
            interp_map[tid] = per_frame

        for pos in range(n):
            for tr in frames[pos].tracks:
                if tr.label != "person":
                    continue
                if tr.track_id in interp_map and pos in interp_map[tr.track_id]:
                    sc, lbl = interp_map[tr.track_id][pos]
                    tr.expression_score = sc
                    tr.expression_label = lbl

        return frames

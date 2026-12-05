"""Human-Object Interaction (HOI) saliency using conditional MediaPipe Hands + object motion & clutter filtering."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from cinecrop.config import WEIGHTS_DIR
from cinecrop.schemas import BBox, FramePerception, TrackedSubject

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
HAND_LANDMARKER_PATH = WEIGHTS_DIR / "hand_landmarker.task"

# Static background furniture/fixtures that should NOT steal camera focus unless actively handled
BACKGROUND_CLUTTER_CLASSES: frozenset[str] = frozenset(
    {
        "chair",
        "couch",
        "potted plant",
        "bed",
        "dining table",
        "toilet",
        "tv",
        "refrigerator",
        "oven",
        "sink",
        "bench",
        "clock",
        "vase",
    }
)


def ensure_hand_landmarker_task(path: Path = HAND_LANDMARKER_PATH) -> Path | None:
    """Download hand_landmarker.task if missing; return None on offline/download failure."""
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(HAND_LANDMARKER_URL, headers={"User-Agent": "CineCrop/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp, path.open("wb") as out:
            out.write(resp.read())
        if path.is_file() and path.stat().st_size > 100_000:
            return path
    except Exception:
        path.unlink(missing_ok=True)
    return None


def _box_distance(a: BBox, b: BBox) -> float:
    """Normalized Euclidean gap between two boxes (0.0 if overlapping)."""
    dx = max(0.0, max(a.x1 - b.x2, b.x1 - a.x2))
    dy = max(0.0, max(a.y1 - b.y2, b.y1 - a.y2))
    return float(np.hypot(dx, dy))


def _iou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(1e-9, a.w * a.h + b.w * b.h - inter)
    return float(inter / union)


class HOIAnalyzer:
    """Computes per-object Human-Object Interaction saliency with conditional MediaPipe Hands."""

    def __init__(self, target_hz: float = 10.0) -> None:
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

            task_path = ensure_hand_landmarker_task()
            if task_path is None:
                return False

            opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=4,
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.35,
            )
            self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)
            self._mp = mp
            return True
        except Exception:
            self._landmarker = None
            return False

    def _detect_hands(self, frame_bgr: np.ndarray) -> list[BBox]:
        if self._landmarker is None or self._mp is None:
            return []
        try:
            h, w = frame_bgr.shape[:2]
            if max(h, w) > 640:
                scale = 640.0 / max(h, w)
                resized = cv2.resize(
                    frame_bgr,
                    (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                resized = frame_bgr
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect(mp_img)
            hand_boxes: list[BBox] = []
            for lms in res.hand_landmarks:
                xs = [lm.x for lm in lms]
                ys = [lm.y for lm in lms]
                if not xs or not ys:
                    continue
                pad = 0.02
                x1 = max(0.0, min(xs) - pad)
                y1 = max(0.0, min(ys) - pad)
                x2 = min(1.0, max(xs) + pad)
                y2 = min(1.0, max(ys) + pad)
                hand_boxes.append(BBox(x1=x1, y1=y1, x2=max(x1 + 1e-3, x2), y2=max(y1 + 1e-3, y2)))
            return hand_boxes
        except Exception:
            return []

    def analyze_frames(
        self,
        frames: list[FramePerception],
        video_frames_bgr: Sequence[np.ndarray],
        fps: float,
    ) -> list[FramePerception]:
        """Populate hoi_score on non-person object tracks."""
        if not frames:
            return frames

        # Quick check: skip MediaPipe HandLandmarker initialization if video has zero objects
        has_any_objects = any(
            any(tr.label != "person" for tr in fp.tracks) for fp in frames
        )
        if not has_any_objects:
            return frames

        use_mp = self._ensure_landmarker() if video_frames_bgr else False
        stride = max(1, int(round(max(fps, 1.0) / self.target_hz)))
        n = len(frames)

        last_hands: list[BBox] = []
        prev_obj_centers: dict[int, tuple[float, float]] = {}
        ema_scores: dict[int, float] = {}

        for pos in range(n):
            fp = frames[pos]
            persons = [t for t in fp.tracks if t.label == "person"]
            objects = [t for t in fp.tracks if t.label != "person"]
            if not objects:
                continue

            if use_mp and pos < len(video_frames_bgr) and (pos % stride == 0 or pos == n - 1):
                # Only run hand detector when there's at least one foreground or non-clutter object,
                # or a person co-occurring with an object
                if persons or any(o.label not in BACKGROUND_CLUTTER_CLASSES for o in objects):
                    last_hands = self._detect_hands(video_frames_bgr[pos])
                else:
                    last_hands = []

            curr_centers: dict[int, tuple[float, float]] = {}
            for obj in objects:
                curr_centers[obj.track_id] = (obj.bbox.cx, obj.bbox.cy)

                # 1) Hand proximity / overlap
                hand_prox = 0.0
                if last_hands:
                    best_dist = min(_box_distance(obj.bbox, hb) for hb in last_hands)
                    best_iou = max(_iou(obj.bbox, hb) for hb in last_hands)
                    hand_prox = float(np.clip(max(best_iou * 2.0, np.exp(-best_dist / 0.075)), 0.0, 1.0))

                # 2) Object kinetic motion
                motion = 0.0
                if obj.track_id in prev_obj_centers:
                    px, py = prev_obj_centers[obj.track_id]
                    disp = float(np.hypot(obj.bbox.cx - px, obj.bbox.cy - py))
                    motion = float(np.clip(disp * 22.0, 0.0, 1.0))

                # 3) Foreground prominence
                area = obj.bbox.w * obj.bbox.h
                centrality = max(0.0, 1.0 - 0.8 * abs(obj.bbox.cx - 0.5))
                prominence = float(np.clip(area * 10.0, 0.0, 1.0) * centrality)

                # 4) Presenter torso/chest zone overlap
                person_zone = 0.0
                for p in persons:
                    torso = BBox(
                        x1=max(0.0, p.bbox.x1 - 0.05),
                        y1=p.bbox.y1 + 0.18 * p.bbox.h,
                        x2=min(1.0, p.bbox.x2 + 0.05),
                        y2=p.bbox.y1 + 0.80 * p.bbox.h,
                    )
                    if _box_distance(obj.bbox, torso) <= 0.04:
                        person_zone = 1.0
                        break

                if use_mp and last_hands:
                    raw = 0.50 * hand_prox + 0.22 * motion + 0.16 * prominence + 0.12 * person_zone
                else:
                    raw = 0.35 * motion + 0.35 * person_zone + 0.30 * prominence

                if obj.label in BACKGROUND_CLUTTER_CLASSES and hand_prox < 0.35:
                    raw *= 0.15

                raw = float(np.clip(raw, 0.0, 1.0))
                prev_s = ema_scores.get(obj.track_id, raw)
                smoothed = 0.65 * prev_s + 0.35 * raw
                ema_scores[obj.track_id] = smoothed
                obj.hoi_score = round(smoothed, 4)

            prev_obj_centers = curr_centers

        return frames

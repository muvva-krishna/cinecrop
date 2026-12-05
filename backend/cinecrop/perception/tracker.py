"""ByteTrack-inspired Multi-Object Tracker with 8-state Kalman filter and IoU + HSV appearance."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from cinecrop.perception.detector import Detection
from cinecrop.schemas import BBox, TrackedSubject


def _bbox_to_state(b: BBox) -> np.ndarray:
    return np.array([b.cx, b.cy, max(b.w, 1e-4), max(b.h, 1e-4)], dtype=np.float64)


def _state_to_bbox(s: np.ndarray) -> BBox:
    cx, cy, w, h = float(s[0]), float(s[1]), max(float(s[2]), 1e-4), max(float(s[3]), 1e-4)
    x1 = max(0.0, min(1.0, cx - 0.5 * w))
    y1 = max(0.0, min(1.0, cy - 0.5 * h))
    x2 = max(x1 + 1e-4, min(1.0, cx + 0.5 * w))
    y2 = max(y1 + 1e-4, min(1.0, cy + 0.5 * h))
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _iou_matrix(boxes_a: list[BBox], boxes_b: list[BBox]) -> np.ndarray:
    m, n = len(boxes_a), len(boxes_b)
    if m == 0 or n == 0:
        return np.zeros((m, n), dtype=np.float64)

    a = np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes_a], dtype=np.float64)[:, None, :]
    b = np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes_b], dtype=np.float64)[None, :, :]

    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = np.maximum(area_a + area_b - inter, 1e-9)
    return inter / union


def _compute_hsv_hist(frame_bgr: np.ndarray | None, bbox: BBox) -> np.ndarray | None:
    if frame_bgr is None:
        return None
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(bbox.x1 * w)))
    y1 = max(0, min(h - 1, int(bbox.y1 * h)))
    x2 = max(x1 + 1, min(w, int(bbox.x2 * w)))
    y2 = max(y1 + 1, min(h, int(bbox.y2 * h)))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).flatten()
    norm = float(np.linalg.norm(hist))
    if norm > 1e-9:
        hist = hist / norm
    return hist.astype(np.float32)


def _cosine_dist(h1: np.ndarray | None, h2: np.ndarray | None) -> float:
    if h1 is None or h2 is None:
        return 0.5
    sim = float(np.clip(np.dot(h1, h2), 0.0, 1.0))
    return 1.0 - sim


class KalmanBoxFilter:
    """Constant-velocity 8-state Kalman filter [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, bbox: BBox) -> None:
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = _bbox_to_state(bbox)

        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        self.P = np.diag([0.01, 0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1])
        self.Q = np.diag([1e-4, 1e-4, 1e-4, 1e-4, 5e-4, 5e-4, 5e-4, 5e-4])
        self.R = np.diag([1e-3, 1e-3, 2e-3, 2e-3])

    def predict(self) -> BBox:
        self.x = self.F @ self.x
        self.x[2] = max(self.x[2], 1e-4)
        self.x[3] = max(self.x[3], 1e-4)
        self.P = self.F @ self.P @ self.F.T + self.Q
        return _state_to_bbox(self.x)

    def update(self, bbox: BBox) -> BBox:
        z = _bbox_to_state(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        return _state_to_bbox(self.x)

    @property
    def bbox(self) -> BBox:
        return _state_to_bbox(self.x)


@dataclass
class _Track:
    track_id: int
    label: str
    kf: KalmanBoxFilter
    conf: float
    face_bbox: BBox | None = None
    last_face_rel: tuple[float, float, float, float] | None = None
    frames_without_face: int = 0
    hsv_hist: np.ndarray | None = None
    lost_frames: int = 0
    hits: int = 1
    age: int = 1


class ByteTrackMOT:
    """Two-stage high/low-confidence Hungarian MOT with Kalman prediction & HSV appearance."""

    def __init__(
        self,
        high_conf_thresh: float = 0.45,
        low_conf_thresh: float = 0.15,
        max_lost_frames: int = 20,
        iou_weight: float = 0.75,
        appearance_weight: float = 0.25,
        match_cost_thresh: float = 0.80,
        second_stage_cost_thresh: float = 0.70,
        max_face_hold_frames: int = 6,
    ) -> None:
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.max_lost_frames = max_lost_frames
        self.iou_weight = iou_weight
        self.appearance_weight = appearance_weight
        self.match_cost_thresh = match_cost_thresh
        self.second_stage_cost_thresh = second_stage_cost_thresh
        self.max_face_hold_frames = max_face_hold_frames

        self._next_id: int = 1
        self._tracks: list[_Track] = []

    def reset(self) -> None:
        """Clear active/lost tracks at shot boundaries while keeping track IDs globally unique."""
        self._tracks.clear()

    def _build_cost_matrix(
        self,
        tracks: list[_Track],
        dets: list[Detection],
        det_hists: list[np.ndarray | None],
        use_appearance: bool = True,
    ) -> np.ndarray:
        if not tracks or not dets:
            return np.zeros((len(tracks), len(dets)), dtype=np.float64)

        t_boxes = [t.kf.bbox for t in tracks]
        d_boxes = [d.bbox for d in dets]
        ious = _iou_matrix(t_boxes, d_boxes)
        cost = 1.0 - ious

        if use_appearance:
            for ti, tr in enumerate(tracks):
                for di, det in enumerate(dets):
                    if tr.label != det.label:
                        cost[ti, di] = 10.0
                        continue
                    app_dist = _cosine_dist(tr.hsv_hist, det_hists[di])
                    cost[ti, di] = self.iou_weight * (1.0 - ious[ti, di]) + self.appearance_weight * app_dist
        else:
            for ti, tr in enumerate(tracks):
                for di, det in enumerate(dets):
                    if tr.label != det.label:
                        cost[ti, di] = 10.0
        return cost

    def _assign(
        self,
        tracks: list[_Track],
        dets: list[Detection],
        cost_matrix: np.ndarray,
        cost_thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= cost_thresh:
                matches.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [i for i in range(len(dets)) if i not in matched_d]
        return matches, unmatched_t, unmatched_d

    def _update_matched_track(
        self, tr: _Track, det: Detection, det_hist: np.ndarray | None
    ) -> None:
        bbox = tr.kf.update(det.bbox)
        tr.conf = det.conf
        tr.lost_frames = 0
        tr.hits += 1

        if det_hist is not None:
            if tr.hsv_hist is None:
                tr.hsv_hist = det_hist
            else:
                blended = 0.8 * tr.hsv_hist + 0.2 * det_hist
                norm = float(np.linalg.norm(blended))
                tr.hsv_hist = (blended / norm) if norm > 1e-9 else det_hist

        if det.face_bbox is not None:
            tr.face_bbox = det.face_bbox
            tr.frames_without_face = 0
            pw = max(bbox.w, 1e-4)
            ph = max(bbox.h, 1e-4)
            tr.last_face_rel = (
                (det.face_bbox.x1 - bbox.x1) / pw,
                (det.face_bbox.y1 - bbox.y1) / ph,
                det.face_bbox.w / pw,
                det.face_bbox.h / ph,
            )
        else:
            tr.frames_without_face += 1
            if tr.last_face_rel is not None and tr.frames_without_face <= self.max_face_hold_frames:
                rx, ry, rw, rh = tr.last_face_rel
                fx1 = max(0.0, min(1.0, bbox.x1 + rx * bbox.w))
                fy1 = max(0.0, min(1.0, bbox.y1 + ry * bbox.h))
                fx2 = max(fx1 + 1e-4, min(1.0, fx1 + rw * bbox.w))
                fy2 = max(fy1 + 1e-4, min(1.0, fy1 + rh * bbox.h))
                tr.face_bbox = BBox(x1=fx1, y1=fy1, x2=fx2, y2=fy2)
            else:
                tr.face_bbox = None

    def update(
        self, detections: list[Detection], frame_bgr: np.ndarray | None = None
    ) -> list[TrackedSubject]:
        """Advance Kalman filters, run 2-stage ByteTrack Hungarian association, return active tracks."""
        for tr in self._tracks:
            tr.kf.predict()
            tr.age += 1

        high_dets: list[Detection] = []
        low_dets: list[Detection] = []
        for d in detections:
            if d.conf >= self.high_conf_thresh:
                high_dets.append(d)
            elif d.conf >= self.low_conf_thresh:
                low_dets.append(d)

        high_hists = [_compute_hsv_hist(frame_bgr, d.bbox) for d in high_dets]
        low_hists = [_compute_hsv_hist(frame_bgr, d.bbox) for d in low_dets]

        # Stage 1: match all tracks against high-confidence detections
        cost1 = self._build_cost_matrix(
            self._tracks, high_dets, high_hists, use_appearance=(frame_bgr is not None)
        )
        matches1, unmatched_t1, unmatched_d1 = self._assign(
            self._tracks, high_dets, cost1, self.match_cost_thresh
        )
        for ti, di in matches1:
            self._update_matched_track(self._tracks[ti], high_dets[di], high_hists[di])

        # Stage 2: match remaining active/recently-lost tracks against low-confidence detections
        rem_tracks = [self._tracks[i] for i in unmatched_t1]
        cost2 = self._build_cost_matrix(rem_tracks, low_dets, low_hists, use_appearance=False)
        matches2, unmatched_t2, _ = self._assign(
            rem_tracks, low_dets, cost2, self.second_stage_cost_thresh
        )
        for r_idx, di in matches2:
            self._update_matched_track(rem_tracks[r_idx], low_dets[di], low_hists[di])

        # Increment lost counter for unmatched tracks
        for r_idx in unmatched_t2:
            rem_tracks[r_idx].lost_frames += 1

        # Spawn new tracks for unmatched high-confidence detections
        for di in unmatched_d1:
            det = high_dets[di]
            tr = _Track(
                track_id=self._next_id,
                label=det.label,
                kf=KalmanBoxFilter(det.bbox),
                conf=det.conf,
                face_bbox=det.face_bbox,
                hsv_hist=high_hists[di],
            )
            if det.face_bbox is not None:
                pw = max(det.bbox.w, 1e-4)
                ph = max(det.bbox.h, 1e-4)
                tr.last_face_rel = (
                    (det.face_bbox.x1 - det.bbox.x1) / pw,
                    (det.face_bbox.y1 - det.bbox.y1) / ph,
                    det.face_bbox.w / pw,
                    det.face_bbox.h / ph,
                )
            self._next_id += 1
            self._tracks.append(tr)

        # Prune expired tracks
        self._tracks = [t for t in self._tracks if t.lost_frames <= self.max_lost_frames]

        # Return currently matched tracks (lost_frames == 0)
        outputs: list[TrackedSubject] = []
        for tr in self._tracks:
            if tr.lost_frames == 0:
                outputs.append(
                    TrackedSubject(
                        track_id=tr.track_id,
                        label=tr.label,
                        bbox=tr.kf.bbox,
                        face_bbox=tr.face_bbox,
                        conf=round(float(tr.conf), 4),
                    )
                )
        return outputs

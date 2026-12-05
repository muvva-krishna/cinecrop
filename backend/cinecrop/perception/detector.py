"""Dual-stage ONNX detector: YuNet face detection + YOLO11n person/COCO object detection via onnxruntime."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from cinecrop.config import WEIGHTS_DIR
from cinecrop.schemas import BBox

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx"
YOLO11N_ONNX_PATH = WEIGHTS_DIR / "yolo11n.onnx"
YOLOV8N_ONNX_PATH = WEIGHTS_DIR / "yolov8n.onnx"

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


@dataclass
class Detection:
    """Single-frame detection before multi-object tracking."""

    label: str
    bbox: BBox
    face_bbox: BBox | None = None
    conf: float = 1.0


def _clip_bbox(x1: float, y1: float, x2: float, y2: float) -> BBox:
    cx1 = float(max(0.0, min(1.0, x1)))
    cy1 = float(max(0.0, min(1.0, y1)))
    cx2 = float(max(cx1 + 1e-4, min(1.0, x2)))
    cy2 = float(max(cy1 + 1e-4, min(1.0, y2)))
    return BBox(x1=cx1, y1=cy1, x2=cx2, y2=cy2)


def _iou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.w * a.h + b.w * b.h - inter
    return inter / max(union, 1e-9)


def _containment(inner: BBox, outer: BBox) -> float:
    """Fraction of inner box area contained inside outer box."""
    ix1 = max(inner.x1, outer.x1)
    iy1 = max(inner.y1, outer.y1)
    ix2 = min(inner.x2, outer.x2)
    iy2 = min(inner.y2, outer.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(inner.w * inner.h, 1e-9)
    return inter / area


def ensure_yunet_onnx(path: Path = YUNET_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        urllib.request.urlretrieve(YUNET_URL, path)
    return path


def ensure_yolo_onnx(path: Path | None = None) -> Path:
    if path is not None and path.exists():
        return path
    if YOLO11N_ONNX_PATH.exists():
        return YOLO11N_ONNX_PATH
    if YOLOV8N_ONNX_PATH.exists():
        return YOLOV8N_ONNX_PATH

    YOLO11N_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    pt_tmp = YOLO11N_ONNX_PATH.with_suffix(".pt")
    model = YOLO(str(pt_tmp))
    model.export(format="onnx", imgsz=640, opset=17, simplify=False)
    pt_tmp.unlink(missing_ok=True)
    return YOLO11N_ONNX_PATH


class DualStageDetector:
    """CPU ONNX Runtime detector combining YuNet (faces) + YOLO11n (persons & COCO objects)."""

    INPUT_SIZE = 640

    def __init__(
        self,
        yunet_path: Path | None = None,
        yolo_path: Path | None = None,
        face_conf_thresh: float = 0.55,
        person_conf_thresh: float = 0.30,
        object_conf_thresh: float = 0.35,
        nms_iou_thresh: float = 0.45,
        include_coco_objects: bool = True,
    ) -> None:
        self.face_conf_thresh = face_conf_thresh
        self.person_conf_thresh = person_conf_thresh
        self.object_conf_thresh = object_conf_thresh
        self.nms_iou_thresh = nms_iou_thresh
        self.include_coco_objects = include_coco_objects

        yn_path = ensure_yunet_onnx(yunet_path or YUNET_PATH)
        yo_path = ensure_yolo_onnx(yolo_path)

        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 1
        sess_opts.intra_op_num_threads = 4

        self.yunet_sess = ort.InferenceSession(
            str(yn_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.yunet_input = self.yunet_sess.get_inputs()[0].name

        self.yolo_sess = ort.InferenceSession(
            str(yo_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.yolo_input = self.yolo_sess.get_inputs()[0].name

        # Precompute YuNet anchor grids for 640x640 at strides 8, 16, 32
        self._yunet_grids: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for stride in (8, 16, 32):
            g = self.INPUT_SIZE // stride
            gy, gx = np.mgrid[0:g, 0:g]
            self._yunet_grids[stride] = (gx.reshape(-1).astype(np.float32), gy.reshape(-1).astype(np.float32))

    def _prepare_letterbox(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Resize & pad BGR frame into top-left of (640, 640, 3) preserving aspect ratio."""
        h, w = frame_bgr.shape[:2]
        scale = min(self.INPUT_SIZE / w, self.INPUT_SIZE / h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.INPUT_SIZE, self.INPUT_SIZE, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized
        return canvas, scale, w, h

    def detect_faces(self, frame_bgr: np.ndarray) -> list[tuple[BBox, float]]:
        """Run YuNet ONNX via onnxruntime and return list of (normalized face BBox, conf)."""
        canvas, scale, orig_w, orig_h = self._prepare_letterbox(frame_bgr)
        blob = canvas.astype(np.float32).transpose(2, 0, 1)[None, ...]  # (1, 3, 640, 640) BGR

        outputs = self.yunet_sess.run(None, {self.yunet_input: blob})
        out_names = [o.name for o in self.yunet_sess.get_outputs()]
        out_map = dict(zip(out_names, outputs))

        boxes_px: list[list[float]] = []
        scores: list[float] = []

        for stride in (8, 16, 32):
            cls_s = out_map[f"cls_{stride}"][0, :, 0]
            obj_s = out_map[f"obj_{stride}"][0, :, 0]
            bbox_s = out_map[f"bbox_{stride}"][0]

            conf = np.sqrt(np.clip(cls_s * obj_s, 0.0, 1.0))
            mask = conf >= self.face_conf_thresh
            if not np.any(mask):
                continue

            gx, gy = self._yunet_grids[stride]
            gx_m = gx[mask]
            gy_m = gy[mask]
            bb_m = bbox_s[mask]
            cf_m = conf[mask]

            cx = (gx_m + bb_m[:, 0]) * stride
            cy = (gy_m + bb_m[:, 1]) * stride
            bw = np.exp(np.clip(bb_m[:, 2], -10.0, 10.0)) * stride
            bh = np.exp(np.clip(bb_m[:, 3], -10.0, 10.0)) * stride

            x1 = cx - 0.5 * bw
            y1 = cy - 0.5 * bh
            for i in range(len(cf_m)):
                boxes_px.append([float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])])
                scores.append(float(cf_m[i]))

        if not boxes_px:
            return []

        indices = cv2.dnn.NMSBoxes(boxes_px, scores, self.face_conf_thresh, 0.30)
        if len(indices) == 0:
            return []

        faces: list[tuple[BBox, float]] = []
        for idx in np.array(indices).reshape(-1):
            bx, by, bw, bh = boxes_px[int(idx)]
            x1_n = (bx / scale) / orig_w
            y1_n = (by / scale) / orig_h
            x2_n = ((bx + bw) / scale) / orig_w
            y2_n = ((by + bh) / scale) / orig_h
            faces.append((_clip_bbox(x1_n, y1_n, x2_n, y2_n), scores[int(idx)]))
        return faces

    def detect_objects(self, frame_bgr: np.ndarray) -> list[tuple[str, BBox, float]]:
        """Run YOLO11n ONNX via onnxruntime and return list of (label, normalized BBox, conf)."""
        canvas, scale, orig_w, orig_h = self._prepare_letterbox(frame_bgr)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = rgb.transpose(2, 0, 1)[None, ...]  # (1, 3, 640, 640)

        preds = self.yolo_sess.run(None, {self.yolo_input: blob})[0][0]  # (84, 8400)
        preds = preds.T  # (8400, 84)

        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4:]  # (8400, 80)

        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

        min_thresh = min(self.person_conf_thresh, self.object_conf_thresh)
        mask = confs >= min_thresh
        if not np.any(mask):
            return []

        boxes_m = boxes_xywh[mask]
        cls_m = cls_ids[mask]
        confs_m = confs[mask]

        # Filter by class-specific threshold & optional COCO object inclusion
        keep_boxes: list[list[float]] = []
        keep_confs: list[float] = []
        keep_cls: list[int] = []
        for i in range(len(confs_m)):
            cid = int(cls_m[i])
            cf = float(confs_m[i])
            if cid == 0:
                if cf < self.person_conf_thresh:
                    continue
            else:
                if not self.include_coco_objects or cf < self.object_conf_thresh:
                    continue
            cx, cy, bw, bh = boxes_m[i]
            keep_boxes.append([float(cx - 0.5 * bw), float(cy - 0.5 * bh), float(bw), float(bh)])
            keep_confs.append(cf)
            keep_cls.append(cid)

        if not keep_boxes:
            return []

        # Class-offset NMS so different classes don't suppress each other
        offset_boxes = [
            [b[0] + c * 1000.0, b[1] + c * 1000.0, b[2], b[3]]
            for b, c in zip(keep_boxes, keep_cls)
        ]
        indices = cv2.dnn.NMSBoxes(offset_boxes, keep_confs, min_thresh, self.nms_iou_thresh)
        if len(indices) == 0:
            return []

        results: list[tuple[str, BBox, float]] = []
        for idx in np.array(indices).reshape(-1):
            i = int(idx)
            bx, by, bw, bh = keep_boxes[i]
            x1_n = (bx / scale) / orig_w
            y1_n = (by / scale) / orig_h
            x2_n = ((bx + bw) / scale) / orig_w
            y2_n = ((by + bh) / scale) / orig_h
            label = COCO_CLASSES[keep_cls[i]] if keep_cls[i] < len(COCO_CLASSES) else f"class_{keep_cls[i]}"
            results.append((label, _clip_bbox(x1_n, y1_n, x2_n, y2_n), keep_confs[i]))
        return results

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run YuNet + YOLO11n and associate faces to parent person boxes."""
        faces = self.detect_faces(frame_bgr)
        objs = self.detect_objects(frame_bgr)

        persons: list[Detection] = [
            Detection(label="person", bbox=bbox, face_bbox=None, conf=conf)
            for label, bbox, conf in objs
            if label == "person"
        ]
        other_objs: list[Detection] = [
            Detection(label=label, bbox=bbox, face_bbox=None, conf=conf)
            for label, bbox, conf in objs
            if label != "person"
        ]

        # Associate each face with best matching person box
        for face_box, face_conf in faces:
            best_idx = -1
            best_score = 0.0
            for p_idx, person in enumerate(persons):
                contain = _containment(face_box, person.bbox)
                iou_val = _iou(face_box, person.bbox)
                # Prefer high containment and upper-body alignment
                score = contain * 0.8 + iou_val * 0.2
                if contain >= 0.45 and score > best_score:
                    best_score = score
                    best_idx = p_idx

            if best_idx >= 0:
                if persons[best_idx].face_bbox is None:
                    persons[best_idx].face_bbox = face_box
            else:
                # Close-up or occluded body: synthesize person detection from face
                persons.append(
                    Detection(label="person", bbox=face_box, face_bbox=face_box, conf=face_conf)
                )

        return persons + other_objs

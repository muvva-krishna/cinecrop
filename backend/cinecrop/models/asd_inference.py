"""Active Speaker Detection inference: Light-ASD ONNX and Heuristic baseline scorer."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort
from python_speech_features import mfcc

from cinecrop.config import WEIGHTS_DIR
from cinecrop.models.export_light_asd import ensure_light_asd_onnx
from cinecrop.schemas import BBox, FramePerception


def extract_mfcc(audio_16k: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Extract 13-dim MFCCs at 100 Hz (winlen=25ms, winstep=10ms) matching Light-ASD."""
    if audio_16k.size == 0:
        return np.zeros((0, 13), dtype=np.float32)
    # python_speech_features expects float or int16; scale float [-1, 1] to int16 range for standard energy
    sig = audio_16k.astype(np.float32)
    if np.max(np.abs(sig)) <= 1.5:
        sig = sig * 32768.0
    feats = mfcc(sig, samplerate=sample_rate, numcep=13, winlen=0.025, winstep=0.010, nfft=512)
    return feats.astype(np.float32)


def _crop_face_112(frame_bgr: np.ndarray, face_bbox: BBox | None, person_bbox: BBox) -> np.ndarray:
    """Extract 112x112 grayscale face crop from BGR frame."""
    h, w = frame_bgr.shape[:2]
    if face_bbox is not None:
        box = face_bbox
    else:
        # Fallback to upper 40% of person box when face is briefly occluded
        box = BBox(
            x1=person_bbox.x1 + 0.15 * person_bbox.w,
            y1=person_bbox.y1,
            x2=person_bbox.x2 - 0.15 * person_bbox.w,
            y2=person_bbox.y1 + 0.40 * person_bbox.h,
        )

    # Slight square expansion around face center (matching Light-ASD preprocessing)
    cx = box.cx * w
    cy = box.cy * h
    side = max(box.w * w, box.h * h) * 1.15
    half = max(side * 0.5, 4.0)

    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(w, int(round(cx + half)))
    y2 = min(h, int(round(cy + half)))

    if x2 <= x1 or y2 <= y1:
        return np.zeros((112, 112), dtype=np.float32)

    crop = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.float32)


def _resample_mfcc_window(
    mfcc_all: np.ndarray,
    start_frame: int,
    num_frames: int,
    fps: float,
    timestamps: Sequence[float] | None = None,
) -> np.ndarray:
    """Slice/resample 100 Hz MFCCs to exact 4 * num_frames steps using true frame timestamps when available."""
    target_steps = num_frames * 4
    if mfcc_all.shape[0] == 0 or num_frames <= 0:
        return np.zeros((target_steps, 13), dtype=np.float32)

    if timestamps is not None and len(timestamps) == num_frames:
        dt = 1.0 / max(fps, 1.0)
        idx_parts: list[np.ndarray] = []
        for k, ts in enumerate(timestamps):
            next_ts = timestamps[k + 1] if k + 1 < num_frames else (ts + dt)
            span = max(0.01, min(0.15, next_ts - ts))
            t0 = ts * 100.0
            t1 = (ts + span) * 100.0
            idx_parts.append(np.linspace(t0, max(t0, t1 - 1e-3), 4))
        indices = np.concatenate(idx_parts)
    else:
        t_start_mfcc = (start_frame / max(fps, 1.0)) * 100.0
        t_end_mfcc = ((start_frame + num_frames) / max(fps, 1.0)) * 100.0
        indices = np.linspace(t_start_mfcc, max(t_start_mfcc, t_end_mfcc - 1e-3), target_steps)

    indices = np.clip(np.round(indices).astype(np.int64), 0, mfcc_all.shape[0] - 1)
    return mfcc_all[indices]


class LightASDInferencer:
    """Runs Light-ASD ONNX model via onnxruntime on tracked person/face sequences."""

    def __init__(
        self,
        onnx_path: Path | None = None,
        speaking_threshold: float = 0.50,
        max_window_frames: int = 125,
    ) -> None:
        path = onnx_path or (WEIGHTS_DIR / "light_asd.onnx")
        if not path.exists():
            path = ensure_light_asd_onnx()

        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 1
        sess_opts.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(
            str(path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.speaking_threshold = speaking_threshold
        self.max_window_frames = max_window_frames

    def score_window(self, audio_mfcc: np.ndarray, face_crops: np.ndarray) -> np.ndarray:
        """
        Score a single contiguous window.

        Args:
            audio_mfcc: (T_v * 4, 13) float32 MFCCs.
            face_crops: (T_v, 112, 112) float32 grayscale crops in [0, 255].

        Returns:
            probs: (T_v,) float32 active speaker probabilities in [0, 1].
        """
        t_v = int(face_crops.shape[0])
        if t_v == 0:
            return np.zeros((0,), dtype=np.float32)

        expected_a = t_v * 4
        if audio_mfcc.shape[0] != expected_a:
            idx = np.clip(
                np.round(np.linspace(0, max(0, audio_mfcc.shape[0] - 1), expected_a)).astype(np.int64),
                0,
                max(0, audio_mfcc.shape[0] - 1),
            )
            audio_mfcc = (
                audio_mfcc[idx] if audio_mfcc.shape[0] > 0 else np.zeros((expected_a, 13), dtype=np.float32)
            )

        out = self.sess.run(
            ["asd_probs"],
            {
                "audio_feature": audio_mfcc[None, ...].astype(np.float32),
                "visual_feature": face_crops[None, ...].astype(np.float32),
            },
        )[0][0]
        return np.clip(out.astype(np.float32), 0.0, 1.0)

    def score_video_tracks(
        self,
        frames: list[FramePerception],
        video_frames_bgr: Sequence[np.ndarray],
        audio_16k: np.ndarray | None,
        fps: float,
    ) -> list[FramePerception]:
        """Populate asd_score and is_speaking on all person tracks across frames."""
        if not frames:
            return frames

        if audio_16k is None or audio_16k.size == 0:
            for fp in frames:
                for tr in fp.tracks:
                    tr.asd_score = 0.0
                    tr.is_speaking = False
            return frames

        mfcc_all = extract_mfcc(audio_16k, sample_rate=16000)

        # Group person track occurrences by track_id -> list of (frame_pos_in_list, TrackedSubject)
        track_occ: dict[int, list[tuple[int, object]]] = defaultdict(list)
        for pos, fp in enumerate(frames):
            for tr in fp.tracks:
                if tr.label == "person":
                    track_occ[tr.track_id].append((pos, tr))
                else:
                    tr.asd_score = 0.0
                    tr.is_speaking = False

        for tid, occs in track_occ.items():
            # Split into contiguous runs and bounded chunks
            runs: list[list[tuple[int, object]]] = []
            curr_run: list[tuple[int, object]] = []
            for item in occs:
                if not curr_run or (
                    item[0] == curr_run[-1][0] + 1 and len(curr_run) < self.max_window_frames
                ):
                    curr_run.append(item)
                else:
                    runs.append(curr_run)
                    curr_run = [item]
            if curr_run:
                runs.append(curr_run)

            for run in runs:
                start_f = frames[run[0][0]].frame_idx
                crops = np.stack(
                    [
                        _crop_face_112(video_frames_bgr[pos], tr.face_bbox, tr.bbox)
                        for pos, tr in run
                    ],
                    axis=0,
                )
                win_ts = [float(frames[pos].timestamp_sec) for pos, _ in run]
                audio_win = _resample_mfcc_window(
                    mfcc_all, start_f, len(run), fps, timestamps=win_ts
                )
                probs = self.score_window(audio_win, crops)

                for (pos, tr), prob in zip(run, probs):
                    # Attenuate slightly on pure silence frames
                    score = float(prob)
                    if frames[pos].vad_prob < 0.05 and frames[pos].audio_rms < 0.005:
                        score *= 0.35
                    tr.asd_score = round(score, 4)
                    tr.is_speaking = bool(score >= self.speaking_threshold)

        return frames


class HeuristicASDScorer:
    """Fast baseline ASD scorer combining audio VAD energy, face area/centrality, and motion."""

    def __init__(self, speaking_threshold: float = 0.50) -> None:
        self.speaking_threshold = speaking_threshold

    def score_frames(self, frames: list[FramePerception]) -> list[FramePerception]:
        """Populate asd_score and is_speaking using audio VAD + face prominence + motion."""
        prev_centers: dict[int, tuple[float, float]] = {}

        for fp in frames:
            vad = float(np.clip(max(fp.vad_prob, fp.audio_rms * 8.0), 0.0, 1.0))
            curr_centers: dict[int, tuple[float, float]] = {}

            for tr in fp.tracks:
                if tr.label != "person":
                    tr.asd_score = 0.0
                    tr.is_speaking = False
                    continue

                ref = tr.face_bbox if tr.face_bbox is not None else tr.bbox
                cx, cy = ref.cx, ref.cy
                curr_centers[tr.track_id] = (cx, cy)

                area_score = float(np.clip((ref.w * ref.h) * 18.0, 0.0, 1.0))
                centrality = float(np.clip(1.0 - 1.5 * abs(cx - 0.5), 0.1, 1.0))

                motion_bonus = 0.0
                if tr.track_id in prev_centers:
                    px, py = prev_centers[tr.track_id]
                    disp = float(np.hypot(cx - px, cy - py))
                    motion_bonus = float(np.clip(disp * 25.0, 0.0, 0.35))

                face_bonus = 0.25 if tr.face_bbox is not None else 0.05
                visual_prominence = float(np.clip(0.45 * area_score + 0.30 * centrality + face_bonus + motion_bonus, 0.0, 1.0))
                score = float(np.clip(vad * (0.35 + 0.65 * visual_prominence), 0.0, 1.0))

                tr.asd_score = round(score, 4)
                tr.is_speaking = bool(score >= self.speaking_threshold and vad >= 0.25)

            prev_centers = curr_centers

        return frames

"""Baseline camera planners: CenterCrop, RawTracker, and KalmanDeadband."""

from __future__ import annotations

import numpy as np

from cinecrop.planners.base import (
    CameraPlanner,
    build_shot_lookup,
    clamp_center_x,
    compute_crop_dims,
    make_crop_rect,
    score_track,
    select_frame_target,
)
from cinecrop.schemas import (
    CameraFrameDecision,
    FramePerception,
    PlannerConfig,
    ShotSegment,
    VideoMeta,
)


class CenterCropPlanner(CameraPlanner):
    """Static center-crop baseline (always frames x = 0.5)."""

    name: str = "center_crop"

    def plan(
        self,
        frames: list[FramePerception],
        shots: list[ShotSegment],
        meta: VideoMeta,
        config: PlannerConfig,
    ) -> list[CameraFrameDecision]:
        crop_w, crop_h = compute_crop_dims(meta.width, meta.height, config.aspect_ratio)
        rect = make_crop_rect(0.5, crop_w, crop_h)
        return [
            CameraFrameDecision(
                frame_idx=fp.frame_idx,
                mode="single",
                crops=[rect],
                center_x=0.5,
                active_track_id=None,
            )
            for fp in frames
        ]


class RawTrackerPlanner(CameraPlanner):
    """Unsmoothed raw target-following baseline (directly tracks highest-priority subject)."""

    name: str = "raw_tracker"

    def plan(
        self,
        frames: list[FramePerception],
        shots: list[ShotSegment],
        meta: VideoMeta,
        config: PlannerConfig,
    ) -> list[CameraFrameDecision]:
        crop_w, crop_h = compute_crop_dims(meta.width, meta.height, config.aspect_ratio)
        decisions: list[CameraFrameDecision] = []
        last_cx = 0.5
        prev_id: int | None = None

        for fp in frames:
            obs = select_frame_target(fp, prev_active_id=prev_id, fallback_cx=last_cx)
            cx = clamp_center_x(obs.center_x, crop_w)
            last_cx = cx
            if obs.track_id is not None:
                prev_id = obs.track_id
            decisions.append(
                CameraFrameDecision(
                    frame_idx=fp.frame_idx,
                    mode="single",
                    crops=[make_crop_rect(cx, crop_w, crop_h)],
                    center_x=round(cx, 5),
                    active_track_id=obs.track_id,
                )
            )
        return decisions


class KalmanDeadbandPlanner(CameraPlanner):
    """Constant-velocity 1D Kalman smoother with hysteresis deadband, speaker dwell, and cut reset."""

    name: str = "kalman_deadband"

    def __init__(
        self,
        deadband_enter: float = 0.065,
        deadband_exit: float = 0.025,
        dwell_sec: float = 0.45,
        process_noise: float = 1e-4,
        meas_noise: float = 4e-3,
    ) -> None:
        self.deadband_enter = deadband_enter
        self.deadband_exit = deadband_exit
        self.dwell_sec = dwell_sec
        self.process_noise = process_noise
        self.meas_noise = meas_noise

    def plan(
        self,
        frames: list[FramePerception],
        shots: list[ShotSegment],
        meta: VideoMeta,
        config: PlannerConfig,
    ) -> list[CameraFrameDecision]:
        if not frames:
            return []

        crop_w, crop_h = compute_crop_dims(meta.width, meta.height, config.aspect_ratio)
        norm_shots = build_shot_lookup(shots, len(frames))
        dwell_frames = max(3, int(round(self.dwell_sec * max(1.0, meta.fps))))

        decisions: list[CameraFrameDecision] = [
            CameraFrameDecision(
                frame_idx=fp.frame_idx,
                mode="single",
                crops=[make_crop_rect(0.5, crop_w, crop_h)],
                center_x=0.5,
                active_track_id=None,
            )
            for fp in frames
        ]

        dt = 1.0
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        H = np.array([[1.0, 0.0]], dtype=np.float64)
        Q = np.array([[0.25 * dt**2, 0.5 * dt], [0.5 * dt, 1.0]], dtype=np.float64) * self.process_noise
        R = np.array([[self.meas_noise]], dtype=np.float64)

        for sh in norm_shots:
            s_idx, e_idx = sh.start_frame, sh.end_frame
            if s_idx >= e_idx:
                continue

            # Hard reset at shot cut
            first_obs = select_frame_target(frames[s_idx], prev_active_id=None, fallback_cx=0.5)
            x_state = np.array([[clamp_center_x(first_obs.center_x, crop_w)], [0.0]], dtype=np.float64)
            P = np.eye(2, dtype=np.float64) * 0.05
            active_id: int | None = first_obs.track_id
            candidate_id: int | None = None
            candidate_count = 0
            tracking_active = False

            for idx in range(s_idx, e_idx):
                fp = frames[idx]
                obs = self._select_with_dwell(
                    fp=fp,
                    active_id=active_id,
                    candidate_id=candidate_id,
                    candidate_count=candidate_count,
                    dwell_frames=dwell_frames,
                    fallback_cx=float(x_state[0, 0]),
                )
                active_id, candidate_id, candidate_count, target_cx = obs

                # Predict
                x_state = F @ x_state
                P = F @ P @ F.T + Q

                err = abs(target_cx - float(x_state[0, 0]))
                if not tracking_active and err >= self.deadband_enter:
                    tracking_active = True
                elif tracking_active and err <= self.deadband_exit:
                    tracking_active = False

                if tracking_active:
                    z = np.array([[target_cx]], dtype=np.float64)
                    y = z - H @ x_state
                    S = H @ P @ H.T + R
                    K = P @ H.T @ np.linalg.inv(S)
                    x_state = x_state + K @ y
                    P = (np.eye(2) - K @ H) @ P
                else:
                    # Decay velocity inside deadband for crisp static holds
                    x_state[1, 0] *= 0.6

                cx = clamp_center_x(float(x_state[0, 0]), crop_w)
                x_state[0, 0] = cx
                decisions[idx] = CameraFrameDecision(
                    frame_idx=fp.frame_idx,
                    mode="single",
                    crops=[make_crop_rect(cx, crop_w, crop_h)],
                    center_x=round(cx, 5),
                    active_track_id=active_id,
                )

        return decisions

    @staticmethod
    def _select_with_dwell(
        fp: FramePerception,
        active_id: int | None,
        candidate_id: int | None,
        candidate_count: int,
        dwell_frames: int,
        fallback_cx: float,
    ) -> tuple[int | None, int | None, int, float]:
        if not fp.tracks:
            obs = select_frame_target(fp, prev_active_id=None, fallback_cx=fallback_cx)
            return active_id, None, 0, obs.center_x

        best = max(fp.tracks, key=lambda t: score_track(t, active_id))
        active_track = next((t for t in fp.tracks if t.track_id == active_id), None)

        if active_track is None:
            # Active track disappeared: switch immediately
            anchor = best.face_bbox if best.face_bbox is not None else best.bbox
            return best.track_id, None, 0, float(anchor.cx)

        if best.track_id == active_id:
            anchor = active_track.face_bbox if active_track.face_bbox is not None else active_track.bbox
            return active_id, None, 0, float(anchor.cx)

        # New candidate wants to take over: require dwell_frames consecutive frames
        if candidate_id == best.track_id:
            candidate_count += 1
        else:
            candidate_id = best.track_id
            candidate_count = 1

        if candidate_count >= dwell_frames:
            anchor = best.face_bbox if best.face_bbox is not None else best.bbox
            return best.track_id, None, 0, float(anchor.cx)

        anchor = active_track.face_bbox if active_track.face_bbox is not None else active_track.bbox
        return active_id, candidate_id, candidate_count, float(anchor.cx)

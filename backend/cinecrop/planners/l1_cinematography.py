"""Sparse Convex L1 Optimal Cinematography Planner with Soft Box Inclusion & Split-Screen."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from cinecrop.planners.base import (
    CameraPlanner,
    TargetObservation,
    build_shot_lookup,
    clamp_center_x,
    compute_crop_dims,
    make_crop_rect,
    select_frame_target,
)
from cinecrop.planners.director import (
    STATE_HOI_JOINT,
    compute_conversation_dynamics,
    solve_director_states,
)
from cinecrop.schemas import (
    BBox,
    CameraFrameDecision,
    CropRect,
    FramePerception,
    PlannerConfig,
    ShotSegment,
    TrackedSubject,
    VideoMeta,
)


class L1OptimalCinematographyPlanner(CameraPlanner):
    """
    Convex L1 optimal virtual camera planner per shot via sparse HiGHS LP.

    Minimizes:
        sum_t w_t * |x_t - p_t|
      + M_inc * sum_t (xi_{t,L} + xi_{t,R})
      + lambda_1 * sum_t |x_{t+1} - x_t|
      + lambda_2 * sum_t |x_{t+2} - 2 x_{t+1} + x_t|
      + lambda_3 * sum_t |x_{t+3} - 3 x_{t+2} + 3 x_{t+1} - x_t|

    subject to:
      w_c/2 <= x_t <= 1 - w_c/2
      x_t - w_c/2 <= b_{t,left} + xi_{t,L}
      x_t + w_c/2 >= b_{t,right} - xi_{t,R}
      xi_{t,L}, xi_{t,R} >= 0
    """

    name: str = "l1_optimal"

    def __init__(
        self,
        w_track: float = 1.0,
        m_inclusion: float = 500.0,
        lambda_vel: float = 4.5,
        lambda_acc: float = 18.0,
        lambda_jerk: float = 48.0,
        split_enter_frames: int = 6,
        split_exit_frames: int = 10,
    ) -> None:
        self.w_track = w_track
        self.m_inclusion = m_inclusion
        self.lambda_vel = lambda_vel
        self.lambda_acc = lambda_acc
        self.lambda_jerk = lambda_jerk
        self.split_enter_frames = split_enter_frames
        self.split_exit_frames = split_exit_frames

    def solve_shot_lp(
        self,
        targets: np.ndarray,
        box_lefts: np.ndarray,
        box_rights: np.ndarray,
        has_subject: np.ndarray,
        crop_w: float,
    ) -> np.ndarray:
        """Solve the sparse L1 cinematography LP for a single shot of length N."""
        n = int(len(targets))
        if n == 0:
            return np.empty(0, dtype=np.float64)

        half_w = 0.5 * float(crop_w)
        x_min = min(0.5, half_w)
        x_max = max(0.5, 1.0 - half_w)

        if n == 1:
            return np.array([clamp_center_x(float(targets[0]), crop_w)], dtype=np.float64)

        # Split-equality variable layout for fast dual-simplex HiGHS solving:
        # x:    0 .. n-1                  (n)
        # e+:   n .. 2n-1                 (n)
        # e-:   2n .. 3n-1                (n)
        # xiL:  3n .. 4n-1                (n)
        # xiR:  4n .. 5n-1                (n)
        # v+, v-: (n-1) each
        # a+, a-: (n-2) each
        # j+, j-: (n-3) each
        n_v = max(0, n - 1)
        n_a = max(0, n - 2)
        n_j = max(0, n - 3)

        off_x = 0
        off_ep = n
        off_em = 2 * n
        off_xi_l = 3 * n
        off_xi_r = 4 * n
        off_vp = 5 * n
        off_vm = off_vp + n_v
        off_ap = off_vm + n_v
        off_am = off_ap + n_a
        off_jp = off_am + n_a
        off_jm = off_jp + n_j
        n_vars = off_jm + n_j

        # Objective vector c
        c = np.zeros(n_vars, dtype=np.float64)
        track_weights = np.where(has_subject, self.w_track, 0.15 * self.w_track)
        inc_weights = np.where(has_subject, self.m_inclusion, 0.0)
        c[off_ep : off_ep + n] = track_weights
        c[off_em : off_em + n] = track_weights
        c[off_xi_l : off_xi_l + n] = inc_weights
        c[off_xi_r : off_xi_r + n] = inc_weights
        if n_v > 0:
            c[off_vp : off_vp + n_v] = self.lambda_vel
            c[off_vm : off_vm + n_v] = self.lambda_vel
        if n_a > 0:
            c[off_ap : off_ap + n_a] = self.lambda_acc
            c[off_am : off_am + n_a] = self.lambda_acc
        if n_j > 0:
            c[off_jp : off_jp + n_j] = self.lambda_jerk
            c[off_jm : off_jm + n_j] = self.lambda_jerk

        # Vectorized COO triplet assembly for A_eq * z = b_eq
        eq_rows: list[np.ndarray] = []
        eq_cols: list[np.ndarray] = []
        eq_vals: list[np.ndarray] = []
        eq_rhs: list[np.ndarray] = []
        eq_cursor = 0

        def add_eq(
            r_local: np.ndarray,
            c_local: np.ndarray,
            v_local: np.ndarray,
            rhs: np.ndarray,
        ) -> None:
            nonlocal eq_cursor
            eq_rows.append(r_local + eq_cursor)
            eq_cols.append(c_local)
            eq_vals.append(v_local)
            eq_rhs.append(rhs)
            eq_cursor += int(len(rhs))

        idx = np.arange(n, dtype=np.int32)

        # 1) Tracking split: x_t - e+_t + e-_t = p_t
        add_eq(
            np.concatenate([idx, idx, idx]),
            np.concatenate([off_x + idx, off_ep + idx, off_em + idx]),
            np.concatenate([np.ones(n), -np.ones(n), np.ones(n)]),
            targets,
        )

        # 2) Velocity split: x_{t+1} - x_t - v+_t + v-_t = 0
        if n_v > 0:
            iv = np.arange(n_v, dtype=np.int32)
            add_eq(
                np.concatenate([iv, iv, iv, iv]),
                np.concatenate([off_x + iv + 1, off_x + iv, off_vp + iv, off_vm + iv]),
                np.concatenate([np.ones(n_v), -np.ones(n_v), -np.ones(n_v), np.ones(n_v)]),
                np.zeros(n_v, dtype=np.float64),
            )

        # 3) Acceleration split: x_{t+2} - 2 x_{t+1} + x_t - a+_t + a-_t = 0
        if n_a > 0:
            ia = np.arange(n_a, dtype=np.int32)
            add_eq(
                np.concatenate([ia, ia, ia, ia, ia]),
                np.concatenate(
                    [off_x + ia + 2, off_x + ia + 1, off_x + ia, off_ap + ia, off_am + ia]
                ),
                np.concatenate(
                    [
                        np.ones(n_a),
                        -2.0 * np.ones(n_a),
                        np.ones(n_a),
                        -np.ones(n_a),
                        np.ones(n_a),
                    ]
                ),
                np.zeros(n_a, dtype=np.float64),
            )

        # 4) Jerk split: x_{t+3} - 3 x_{t+2} + 3 x_{t+1} - x_t - j+_t + j-_t = 0
        if n_j > 0:
            ij = np.arange(n_j, dtype=np.int32)
            add_eq(
                np.concatenate([ij, ij, ij, ij, ij, ij]),
                np.concatenate(
                    [
                        off_x + ij + 3,
                        off_x + ij + 2,
                        off_x + ij + 1,
                        off_x + ij,
                        off_jp + ij,
                        off_jm + ij,
                    ]
                ),
                np.concatenate(
                    [
                        np.ones(n_j),
                        -3.0 * np.ones(n_j),
                        3.0 * np.ones(n_j),
                        -np.ones(n_j),
                        -np.ones(n_j),
                        np.ones(n_j),
                    ]
                ),
                np.zeros(n_j, dtype=np.float64),
            )

        A_eq = sparse.csc_matrix(
            (np.concatenate(eq_vals), (np.concatenate(eq_rows), np.concatenate(eq_cols))),
            shape=(eq_cursor, n_vars),
        )
        b_eq = np.concatenate(eq_rhs)

        # Soft bounding-box inclusion inequalities A_ub * z <= b_ub:
        #    x_t - xi_{t,L} <= b_{t,left} + w_c/2
        #   -x_t - xi_{t,R} <= -b_{t,right} + w_c/2
        r_ub = np.concatenate([idx, idx, n + idx, n + idx])
        c_ub = np.concatenate([off_x + idx, off_xi_l + idx, off_x + idx, off_xi_r + idx])
        v_ub = np.concatenate([np.ones(n), -np.ones(n), -np.ones(n), -np.ones(n)])
        A_ub = sparse.csc_matrix((v_ub, (r_ub, c_ub)), shape=(2 * n, n_vars))
        b_ub = np.concatenate([box_lefts + half_w, -box_rights + half_w])

        bounds = [(x_min, x_max)] * n + [(0.0, None)] * (n_vars - n)

        res = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs-ds",
            options={"presolve": False},
        )
        if res.success and res.x is not None:
            sol = np.clip(res.x[:n], x_min, x_max)
            return sol.astype(np.float64)

        return np.clip(targets, x_min, x_max).astype(np.float64)

    def solve_1d_box_lp(
        self,
        targets: np.ndarray,
        box_lows: np.ndarray,
        box_highs: np.ndarray,
        has_subject: np.ndarray,
        half_dims: np.ndarray,
    ) -> np.ndarray:
        """Solve 1D L1 cinematography LP with time-varying half_dims[t] (for zoomed pan/tilt)."""
        n = int(len(targets))
        if n == 0:
            return np.empty(0, dtype=np.float64)
        half_dims = np.clip(half_dims, 1e-4, 0.5)
        x_mins = np.minimum(0.5, half_dims)
        x_maxs = np.maximum(0.5, 1.0 - half_dims)
        if n == 1:
            return np.clip(targets, x_mins, x_maxs).astype(np.float64)

        n_v = max(0, n - 1)
        n_a = max(0, n - 2)
        n_j = max(0, n - 3)
        off_x = 0
        off_ep = n
        off_em = 2 * n
        off_xi_l = 3 * n
        off_xi_r = 4 * n
        off_vp = 5 * n
        off_vm = off_vp + n_v
        off_ap = off_vm + n_v
        off_am = off_ap + n_a
        off_jp = off_am + n_a
        off_jm = off_jp + n_j
        n_vars = off_jm + n_j

        c = np.zeros(n_vars, dtype=np.float64)
        track_weights = np.where(has_subject, self.w_track, 0.15 * self.w_track)
        inc_weights = np.where(has_subject, self.m_inclusion, 0.0)
        c[off_ep : off_ep + n] = track_weights
        c[off_em : off_em + n] = track_weights
        c[off_xi_l : off_xi_l + n] = inc_weights
        c[off_xi_r : off_xi_r + n] = inc_weights
        if n_v > 0:
            c[off_vp : off_vp + n_v] = self.lambda_vel
            c[off_vm : off_vm + n_v] = self.lambda_vel
        if n_a > 0:
            c[off_ap : off_ap + n_a] = self.lambda_acc
            c[off_am : off_am + n_a] = self.lambda_acc
        if n_j > 0:
            c[off_jp : off_jp + n_j] = self.lambda_jerk
            c[off_jm : off_jm + n_j] = self.lambda_jerk

        eq_rows: list[np.ndarray] = []
        eq_cols: list[np.ndarray] = []
        eq_vals: list[np.ndarray] = []
        eq_rhs: list[np.ndarray] = []
        eq_cursor = 0

        def add_eq(r_l: np.ndarray, c_l: np.ndarray, v_l: np.ndarray, rhs: np.ndarray) -> None:
            nonlocal eq_cursor
            eq_rows.append(r_l + eq_cursor)
            eq_cols.append(c_l)
            eq_vals.append(v_l)
            eq_rhs.append(rhs)
            eq_cursor += int(len(rhs))

        idx = np.arange(n, dtype=np.int32)
        add_eq(
            np.concatenate([idx, idx, idx]),
            np.concatenate([off_x + idx, off_ep + idx, off_em + idx]),
            np.concatenate([np.ones(n), -np.ones(n), np.ones(n)]),
            targets,
        )
        if n_v > 0:
            iv = np.arange(n_v, dtype=np.int32)
            add_eq(
                np.concatenate([iv, iv, iv, iv]),
                np.concatenate([off_x + iv + 1, off_x + iv, off_vp + iv, off_vm + iv]),
                np.concatenate([np.ones(n_v), -np.ones(n_v), -np.ones(n_v), np.ones(n_v)]),
                np.zeros(n_v, dtype=np.float64),
            )
        if n_a > 0:
            ia = np.arange(n_a, dtype=np.int32)
            add_eq(
                np.concatenate([ia, ia, ia, ia, ia]),
                np.concatenate([off_x + ia + 2, off_x + ia + 1, off_x + ia, off_ap + ia, off_am + ia]),
                np.concatenate([np.ones(n_a), -2.0 * np.ones(n_a), np.ones(n_a), -np.ones(n_a), np.ones(n_a)]),
                np.zeros(n_a, dtype=np.float64),
            )
        if n_j > 0:
            ij = np.arange(n_j, dtype=np.int32)
            add_eq(
                np.concatenate([ij, ij, ij, ij, ij, ij]),
                np.concatenate([off_x + ij + 3, off_x + ij + 2, off_x + ij + 1, off_x + ij, off_jp + ij, off_jm + ij]),
                np.concatenate([np.ones(n_j), -3.0 * np.ones(n_j), 3.0 * np.ones(n_j), -np.ones(n_j), -np.ones(n_j), np.ones(n_j)]),
                np.zeros(n_j, dtype=np.float64),
            )

        A_eq = sparse.csc_matrix(
            (np.concatenate(eq_vals), (np.concatenate(eq_rows), np.concatenate(eq_cols))),
            shape=(eq_cursor, n_vars),
        )
        b_eq = np.concatenate(eq_rhs)

        r_ub = np.concatenate([idx, idx, n + idx, n + idx])
        c_ub = np.concatenate([off_x + idx, off_xi_l + idx, off_x + idx, off_xi_r + idx])
        v_ub = np.concatenate([np.ones(n), -np.ones(n), -np.ones(n), -np.ones(n)])
        A_ub = sparse.csc_matrix((v_ub, (r_ub, c_ub)), shape=(2 * n, n_vars))
        b_ub = np.concatenate([box_lows + half_dims, -box_highs + half_dims])

        bounds = [(float(x_mins[i]), float(x_maxs[i])) for i in range(n)] + [(0.0, None)] * (n_vars - n)
        res = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs-ds",
            options={"presolve": False},
        )
        if res.success and res.x is not None:
            return np.clip(res.x[:n], x_mins, x_maxs).astype(np.float64)
        return np.clip(targets, x_mins, x_maxs).astype(np.float64)

    def solve_zoom_lp(
        self,
        target_scales: np.ndarray,
        max_safe_scales: np.ndarray,
        max_zoom: float,
    ) -> np.ndarray:
        """Solve smooth L1 scale trajectory in [1.0, min(max_zoom, max_safe_scales)]."""
        n = int(len(target_scales))
        if n <= 1:
            return np.clip(target_scales, 1.0, max_zoom).astype(np.float64)

        upper = np.clip(np.minimum(max_zoom, max_safe_scales), 1.0, max_zoom)
        targets = np.clip(target_scales, 1.0, upper)

        n_v = n - 1
        n_a = max(0, n - 2)
        off_s = 0
        off_ep = n
        off_em = 2 * n
        off_vp = 3 * n
        off_vm = off_vp + n_v
        off_ap = off_vm + n_v
        off_am = off_ap + n_a
        n_vars = off_am + n_a

        c = np.zeros(n_vars, dtype=np.float64)
        c[off_ep : off_ep + n] = 1.0
        c[off_em : off_em + n] = 1.0
        c[off_vp : off_vp + n_v] = 14.0
        c[off_vm : off_vm + n_v] = 14.0
        if n_a > 0:
            c[off_ap : off_ap + n_a] = 40.0
            c[off_am : off_am + n_a] = 40.0

        eq_rows: list[np.ndarray] = []
        eq_cols: list[np.ndarray] = []
        eq_vals: list[np.ndarray] = []
        eq_rhs: list[np.ndarray] = []
        eq_cursor = 0

        def add_eq(r_l: np.ndarray, c_l: np.ndarray, v_l: np.ndarray, rhs: np.ndarray) -> None:
            nonlocal eq_cursor
            eq_rows.append(r_l + eq_cursor)
            eq_cols.append(c_l)
            eq_vals.append(v_l)
            eq_rhs.append(rhs)
            eq_cursor += int(len(rhs))

        idx = np.arange(n, dtype=np.int32)
        add_eq(
            np.concatenate([idx, idx, idx]),
            np.concatenate([off_s + idx, off_ep + idx, off_em + idx]),
            np.concatenate([np.ones(n), -np.ones(n), np.ones(n)]),
            targets,
        )
        iv = np.arange(n_v, dtype=np.int32)
        add_eq(
            np.concatenate([iv, iv, iv, iv]),
            np.concatenate([off_s + iv + 1, off_s + iv, off_vp + iv, off_vm + iv]),
            np.concatenate([np.ones(n_v), -np.ones(n_v), -np.ones(n_v), np.ones(n_v)]),
            np.zeros(n_v, dtype=np.float64),
        )
        if n_a > 0:
            ia = np.arange(n_a, dtype=np.int32)
            add_eq(
                np.concatenate([ia, ia, ia, ia, ia]),
                np.concatenate([off_s + ia + 2, off_s + ia + 1, off_s + ia, off_ap + ia, off_am + ia]),
                np.concatenate([np.ones(n_a), -2.0 * np.ones(n_a), np.ones(n_a), -np.ones(n_a), np.ones(n_a)]),
                np.zeros(n_a, dtype=np.float64),
            )

        A_eq = sparse.csc_matrix(
            (np.concatenate(eq_vals), (np.concatenate(eq_rows), np.concatenate(eq_cols))),
            shape=(eq_cursor, n_vars),
        )
        b_eq = np.concatenate(eq_rhs)
        bounds = [(1.0, float(upper[i])) for i in range(n)] + [(0.0, None)] * (n_vars - n)

        res = linprog(
            c=c,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs-ds",
            options={"presolve": False},
        )
        if res.success and res.x is not None:
            return np.clip(res.x[:n], 1.0, upper).astype(np.float64)
        return targets.astype(np.float64)

    def _detect_split_pair(
        self,
        fp: FramePerception,
        crop_w: float,
    ) -> tuple[TrackedSubject, TrackedSubject] | None:
        """Check if frame has 2 separated speakers exceeding single crop width."""
        persons = [t for t in fp.tracks if t.label == "person"]
        if len(persons) < 2:
            return None

        # Sort by ASD score + face presence to pick top 2 conversation participants
        ranked = sorted(
            persons,
            key=lambda t: (t.asd_score + (0.25 if t.is_speaking else 0.0) + (0.15 if t.face_bbox else 0.0)),
            reverse=True,
        )
        p1, p2 = ranked[0], ranked[1]
        b1 = p1.face_bbox if p1.face_bbox is not None else p1.bbox
        b2 = p2.face_bbox if p2.face_bbox is not None else p2.bbox

        # Order left-to-right so top/bottom panels remain spatially consistent
        if b1.cx > b2.cx:
            p1, p2 = p2, p1
            b1, b2 = b2, b1

        span = max(b1.x2, b2.x2) - min(b1.x1, b2.x1)
        center_sep = abs(b2.cx - b1.cx)
        if span <= crop_w * 0.95 and center_sep <= crop_w * 0.72:
            return None

        # Require at least one active speaker or meaningful ASD activity on both
        both_engaged = (p1.asd_score >= 0.20 and p2.asd_score >= 0.20) or (
            (p1.is_speaking or p2.is_speaking) and (p1.face_bbox is not None and p2.face_bbox is not None)
        )
        if not both_engaged:
            return None

        return p1, p2

    def _compute_split_mask(
        self,
        shot_frames: list[FramePerception],
        crop_w: float,
    ) -> tuple[list[bool], list[tuple[TrackedSubject, TrackedSubject] | None]]:
        """Apply dwell hysteresis to split-screen detection within a shot."""
        n = len(shot_frames)
        raw_pairs = [self._detect_split_pair(fp, crop_w) for fp in shot_frames]

        # Also check shot-level alternating speech: if two separated speakers alternate
        # speaking across the shot, allow split mode when both are visible
        mask = [False] * n
        active = False
        on_streak = 0
        off_streak = 0

        for i in range(n):
            is_cand = raw_pairs[i] is not None
            if not active:
                on_streak = on_streak + 1 if is_cand else 0
                if on_streak >= self.split_enter_frames:
                    active = True
                    off_streak = 0
                    # Backfill the enter streak so transition is clean
                    for k in range(max(0, i - self.split_enter_frames + 1), i + 1):
                        mask[k] = True
            else:
                if is_cand:
                    off_streak = 0
                    mask[i] = True
                else:
                    off_streak += 1
                    if off_streak >= self.split_exit_frames:
                        active = False
                        on_streak = 0
                    else:
                        mask[i] = True

        return mask, raw_pairs

    def _compute_punch_in_scales(
        self,
        shot_frames: list[FramePerception],
        dir_decs: list,
        max_safe_scales: np.ndarray,
        fps: float,
        max_zoom: float,
    ) -> np.ndarray:
        """Compute clean stepped punch-in zoom holds for creator_punch_in mode."""
        n = len(shot_frames)
        scales = np.ones(n, dtype=np.float64)
        min_hold = max(8, int(round(1.0 * max(fps, 1.0))))
        curr_scale = 1.0
        hold_count = 0

        for i, fp in enumerate(shot_frames):
            dd = dir_decs[i]
            desired = 1.0
            if dd.mode == "single":
                tid = dd.primary_track_id
                trk = next((t for t in fp.tracks if t.track_id == tid), None) if tid is not None else None
                if trk is not None:
                    if trk.expression_score >= 0.45 or "Reaction" in dd.reason:
                        desired = min(max_zoom, 1.28)
                    elif fp.vad_prob >= 0.72 and fp.audio_rms >= 0.03:
                        desired = min(max_zoom, 1.18)
            desired = min(desired, float(max_safe_scales[i]))

            if hold_count >= min_hold and abs(desired - curr_scale) >= 0.08:
                curr_scale = desired
                hold_count = 0
            else:
                hold_count += 1
                curr_scale = min(curr_scale, float(max_safe_scales[i]))
            scales[i] = max(1.0, curr_scale)

        return scales

    def plan(
        self,
        frames: list[FramePerception],
        shots: list[ShotSegment],
        meta: VideoMeta,
        config: PlannerConfig,
    ) -> list[CameraFrameDecision]:
        if not frames:
            return []

        compute_conversation_dynamics(frames, meta.fps, config)

        crop_w, crop_h = compute_crop_dims(meta.width, meta.height, config.aspect_ratio)
        split_w, split_h = compute_crop_dims(
            meta.width, meta.height, config.aspect_ratio, split_panel=True
        )
        norm_shots = build_shot_lookup(shots, len(frames))

        decisions: list[CameraFrameDecision] = [
            CameraFrameDecision(
                frame_idx=fp.frame_idx,
                mode="single",
                crops=[make_crop_rect(0.5, crop_w, crop_h)],
                center_x=0.5,
                center_y=0.5,
                zoom_scale=1.0,
                active_track_id=None,
            )
            for fp in frames
        ]

        for sh in norm_shots:
            s_idx, e_idx = sh.start_frame, sh.end_frame
            shot_frames = frames[s_idx:e_idx]
            n = len(shot_frames)
            if n == 0:
                continue

            dir_decs = solve_director_states(shot_frames, meta.fps, crop_w, config)

            # Build per-frame target boxes guided by the Smart Director's chosen track(s)
            targets_x = np.full(n, 0.5, dtype=np.float64)
            targets_y = np.full(n, 0.5, dtype=np.float64)
            box_lefts = np.full(n, 0.45, dtype=np.float64)
            box_rights = np.full(n, 0.55, dtype=np.float64)
            box_tops = np.full(n, 0.35, dtype=np.float64)
            box_bottoms = np.full(n, 0.65, dtype=np.float64)
            has_subject = np.zeros(n, dtype=bool)
            desired_scales = np.ones(n, dtype=np.float64)
            max_safe_scales = np.full(n, config.max_zoom, dtype=np.float64)

            prev_id: int | None = None
            last_cx = 0.5
            for i, fp in enumerate(shot_frames):
                dd = dir_decs[i]
                t_prim = (
                    next((t for t in fp.tracks if t.track_id == dd.primary_track_id), None)
                    if dd.primary_track_id is not None
                    else None
                )
                t_sec = (
                    next((t for t in fp.tracks if t.track_id == dd.secondary_track_id), None)
                    if dd.secondary_track_id is not None
                    else None
                )

                if dd.state == STATE_HOI_JOINT and t_prim is not None and t_sec is not None:
                    b1 = t_prim.face_bbox if t_prim.face_bbox is not None else t_prim.bbox
                    b2 = t_sec.bbox
                    ux1 = min(b1.x1, b2.x1)
                    uy1 = min(b1.y1, b2.y1)
                    ux2 = max(b1.x2, b2.x2)
                    uy2 = max(b1.y2, b2.y2)
                    pad_x = 0.06 * (ux2 - ux1)
                    pad_y = 0.06 * (uy2 - uy1)
                    box_lefts[i] = max(0.0, ux1 - pad_x)
                    box_rights[i] = min(1.0, ux2 + pad_x)
                    box_tops[i] = max(0.0, uy1 - pad_y)
                    box_bottoms[i] = min(1.0, uy2 + pad_y)
                    targets_x[i] = 0.5 * (box_lefts[i] + box_rights[i])
                    targets_y[i] = 0.5 * (box_tops[i] + box_bottoms[i])
                    has_subject[i] = True
                elif t_prim is not None:
                    anchor = t_prim.face_bbox if t_prim.face_bbox is not None else t_prim.bbox
                    pad_x = 0.14 * anchor.w if t_prim.face_bbox is not None else 0.06 * anchor.w
                    pad_y = 0.18 * anchor.h if t_prim.face_bbox is not None else 0.08 * anchor.h
                    box_lefts[i] = max(0.0, anchor.x1 - pad_x)
                    box_rights[i] = min(1.0, anchor.x2 + pad_x)
                    box_tops[i] = max(0.0, anchor.y1 - pad_y)
                    box_bottoms[i] = min(1.0, anchor.y2 + pad_y)
                    targets_x[i] = float(anchor.cx)
                    # Slight headroom bias so face sits in upper-middle third when zoomed
                    targets_y[i] = float(np.clip(anchor.cy + 0.08, 0.2, 0.8))
                    has_subject[i] = True
                    prev_id = t_prim.track_id
                    last_cx = float(anchor.cx)
                else:
                    obs = select_frame_target(fp, prev_active_id=prev_id, fallback_cx=last_cx)
                    targets_x[i] = obs.center_x
                    targets_y[i] = obs.center_y
                    box_lefts[i] = obs.box_left
                    box_rights[i] = obs.box_right
                    has_subject[i] = obs.has_subject
                    if obs.track_id is not None:
                        prev_id = obs.track_id
                    last_cx = obs.center_x

                bw = max(1e-3, box_rights[i] - box_lefts[i])
                bh = max(1e-3, box_bottoms[i] - box_tops[i])
                safe_w = (crop_w * 0.90) / bw
                safe_h = (crop_h * 0.88) / bh
                max_safe_scales[i] = max(1.0, min(config.max_zoom, safe_w, safe_h))

                if has_subject[i] and dd.mode == "single":
                    # Subtle push-in on active speech / expression / product focus
                    intensity = 0.0
                    if t_prim is not None:
                        intensity = max(
                            0.55 * t_prim.asd_score + 0.25 * fp.vad_prob,
                            0.75 * t_prim.expression_score,
                            0.70 * t_prim.hoi_score,
                        )
                    desired_scales[i] = 1.0 + (config.max_zoom - 1.0) * float(np.clip(intensity, 0.0, 1.0))

            # Solve Zoom trajectory
            if config.zoom_style == "off" or config.max_zoom <= 1.01:
                scales = np.ones(n, dtype=np.float64)
            elif config.zoom_style == "creator_punch_in":
                scales = self._compute_punch_in_scales(
                    shot_frames, dir_decs, max_safe_scales, meta.fps, config.max_zoom
                )
            else:
                scales = self.solve_zoom_lp(desired_scales, max_safe_scales, config.max_zoom)

            # Solve smooth 2D center trajectory constrained to zoomed crop dimensions
            if config.zoom_style == "off" or config.max_zoom <= 1.01:
                solved_x = self.solve_shot_lp(
                    targets=targets_x,
                    box_lefts=box_lefts,
                    box_rights=box_rights,
                    has_subject=has_subject,
                    crop_w=crop_w,
                )
                solved_y = np.full(n, 0.5, dtype=np.float64)
            else:
                half_ws = 0.5 * (crop_w / scales)
                half_hs = 0.5 * (crop_h / scales)
                solved_x = self.solve_1d_box_lp(
                    targets=targets_x,
                    box_lows=box_lefts,
                    box_highs=box_rights,
                    has_subject=has_subject,
                    half_dims=half_ws,
                )
                solved_y = self.solve_1d_box_lp(
                    targets=targets_y,
                    box_lows=box_tops,
                    box_highs=box_bottoms,
                    has_subject=has_subject,
                    half_dims=half_hs,
                )

            # Smooth top/bottom panel centers for any split-screen frames
            top_cx_arr = np.full(n, 0.25, dtype=np.float64)
            bot_cx_arr = np.full(n, 0.75, dtype=np.float64)
            if any(d.mode == "split" for d in dir_decs):
                last_top, last_bot = 0.25, 0.75
                for i, fp in enumerate(shot_frames):
                    dd = dir_decs[i]
                    if dd.mode == "split":
                        t1 = next((t for t in fp.tracks if t.track_id == dd.primary_track_id), None)
                        t2 = next((t for t in fp.tracks if t.track_id == dd.secondary_track_id), None)
                        if t1 is not None:
                            b1 = t1.face_bbox if t1.face_bbox is not None else t1.bbox
                            last_top = float(b1.cx)
                        if t2 is not None:
                            b2 = t2.face_bbox if t2.face_bbox is not None else t2.bbox
                            last_bot = float(b2.cx)
                    top_cx_arr[i] = last_top
                    bot_cx_arr[i] = last_bot
                for i in range(1, n):
                    top_cx_arr[i] = 0.85 * top_cx_arr[i - 1] + 0.15 * top_cx_arr[i]
                    bot_cx_arr[i] = 0.85 * bot_cx_arr[i - 1] + 0.15 * bot_cx_arr[i]

            for i, fp in enumerate(shot_frames):
                global_idx = s_idx + i
                dd = dir_decs[i]
                cx = float(solved_x[i])
                cy = float(solved_y[i])
                sc = float(scales[i])

                if dd.mode == "wide_blur":
                    decisions[global_idx] = CameraFrameDecision(
                        frame_idx=fp.frame_idx,
                        mode="wide_blur",
                        crops=[CropRect(x1=0.0, y1=0.0, x2=1.0, y2=1.0)],
                        center_x=0.5,
                        center_y=0.5,
                        zoom_scale=1.0,
                        active_track_id=dd.primary_track_id,
                        director_reason=dd.reason,
                        panel_track_ids=[],
                        panel_active_flags=[],
                    )
                elif dd.mode == "split":
                    top_rect = make_crop_rect(float(top_cx_arr[i]), split_w, split_h)
                    bot_rect = make_crop_rect(float(bot_cx_arr[i]), split_w, split_h)
                    decisions[global_idx] = CameraFrameDecision(
                        frame_idx=fp.frame_idx,
                        mode="split",
                        crops=[top_rect, bot_rect],
                        center_x=round(cx, 5),
                        center_y=0.5,
                        zoom_scale=1.0,
                        active_track_id=dd.primary_track_id,
                        director_reason=dd.reason,
                        panel_track_ids=[dd.primary_track_id, dd.secondary_track_id],
                        panel_active_flags=dd.panel_active_flags,
                    )
                else:
                    eff_w = crop_w / sc
                    eff_h = crop_h / sc
                    decisions[global_idx] = CameraFrameDecision(
                        frame_idx=fp.frame_idx,
                        mode="single",
                        crops=[make_crop_rect(cx, eff_w, eff_h, center_y=cy)],
                        center_x=round(cx, 5),
                        center_y=round(cy, 5),
                        zoom_scale=round(sc, 3),
                        active_track_id=dd.primary_track_id,
                        director_reason=dd.reason,
                        panel_track_ids=[dd.primary_track_id],
                        panel_active_flags=dd.panel_active_flags,
                    )

        return decisions

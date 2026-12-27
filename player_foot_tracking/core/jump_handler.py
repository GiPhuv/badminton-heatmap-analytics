"""Jump/airborne distortion suppression, 2D Kalman filtering, and offline smoothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from ..config import (
    HISTORY_BUFFER_LEN,
    JUMP_DAMPING_FACTOR,
    JUMP_LAND_RATIO_TOL,
    JUMP_MAX_AIR_TIME_S,
    JUMP_UP_THRESH_RATIO,
    JUMP_VERTICAL_SPEED_CM_S,
    KALMAN_MEASUREMENT_NOISE,
    KALMAN_PROCESS_NOISE_POS,
    KALMAN_PROCESS_NOISE_VEL,
    OCCLUDED_MAX_PREDICT_S,
)


class KalmanFilter2D:
    """Constant-velocity 2D Kalman Filter on the flat court plane (cm).

    State vector: ``[x, y, vx, vy]^T``
    Measurement vector: ``[x, y]^T``
    """

    def __init__(
        self,
        process_noise_pos: float = KALMAN_PROCESS_NOISE_POS,
        process_noise_vel: float = KALMAN_PROCESS_NOISE_VEL,
        measurement_noise: float = KALMAN_MEASUREMENT_NOISE,
    ) -> None:
        self.q_pos = process_noise_pos
        self.q_vel = process_noise_vel
        self.r_meas = measurement_noise

        self.x: Optional[np.ndarray] = None  # (4, 1)
        self.P: np.ndarray = np.eye(4, dtype=np.float64) * 100.0
        self.H: np.ndarray = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64
        )
        self.R: np.ndarray = np.eye(2, dtype=np.float64) * (measurement_noise ** 2)

    @property
    def is_initialized(self) -> bool:
        return self.x is not None

    def initialize(self, xy: Tuple[float, float]) -> None:
        self.x = np.array([[xy[0]], [xy[1]], [0.0], [0.0]], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 400.0, 400.0]).astype(np.float64)

    def predict(self, dt: float, damping: float = 1.0) -> Tuple[float, float]:
        if self.x is None:
            raise RuntimeError("KalmanFilter2D must be initialized before predict().")
        dt = max(1e-3, float(dt))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, damping, 0.0],
                [0.0, 0.0, 0.0, damping],
            ],
            dtype=np.float64,
        )
        Q = np.diag(
            [
                self.q_pos * dt,
                self.q_pos * dt,
                self.q_vel * dt,
                self.q_vel * dt,
            ]
        ).astype(np.float64)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0, 0]), float(self.x[1, 0])

    def update(self, xy: Tuple[float, float]) -> Tuple[float, float]:
        if self.x is None:
            self.initialize(xy)
            return float(xy[0]), float(xy[1])
        z = np.array([[xy[0]], [xy[1]]], dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return float(self.x[0, 0]), float(self.x[1, 0])

    def position(self) -> Tuple[float, float]:
        if self.x is None:
            raise RuntimeError("KalmanFilter2D is not initialized.")
        return float(self.x[0, 0]), float(self.x[1, 0])


@dataclass
class KinematicsObs:
    frame_idx: int
    timestamp: float
    foot_y_img: float
    bbox_h: float
    court_xy: Tuple[float, float]
    foot_conf: float


class PlayerKinematicsTracker:
    """3-layer airborne jump suppressor & 2D Kalman tracker for one player.

    Instantiate one tracker for ``"top"`` and one for ``"bottom"``.
    """

    def __init__(
        self,
        jump_up_thresh_ratio: float = JUMP_UP_THRESH_RATIO,
        jump_vertical_speed_cm_s: float = JUMP_VERTICAL_SPEED_CM_S,
        max_air_time_s: float = JUMP_MAX_AIR_TIME_S,
        land_ratio_tol: float = JUMP_LAND_RATIO_TOL,
        damping_factor: float = JUMP_DAMPING_FACTOR,
        occluded_max_predict_s: float = OCCLUDED_MAX_PREDICT_S,
        history_len: int = HISTORY_BUFFER_LEN,
    ) -> None:
        self.jump_up_thresh_ratio = jump_up_thresh_ratio
        self.jump_vertical_speed_cm_s = jump_vertical_speed_cm_s
        self.max_air_time_s = max_air_time_s
        self.land_ratio_tol = land_ratio_tol
        self.damping_factor = damping_factor
        self.occluded_max_predict_s = occluded_max_predict_s

        self.kf = KalmanFilter2D()
        self.history: Deque[KinematicsObs] = deque(maxlen=history_len)

        self.is_jumping: bool = False
        self.takeoff_point: Optional[Tuple[float, float, int]] = None  # (x_cm, y_cm, frame_idx)
        self.takeoff_time: Optional[float] = None
        self.takeoff_foot_y_img: Optional[float] = None
        self.takeoff_bbox_h: Optional[float] = None
        self.prev_air_foot_y_img: Optional[float] = None
        self._air_flat_frames: int = 0

        self.last_timestamp: Optional[float] = None
        self.occluded_since: Optional[float] = None

    def _baseline_foot_y(self) -> Optional[float]:
        if not self.history:
            return None
        recent = [obs.foot_y_img for obs in list(self.history)[-5:] if obs.foot_conf >= 0.45]
        if not recent:
            return None
        return float(np.median(recent))

    def update(
        self,
        frame_idx: int,
        timestamp: float,
        foot_y_img: float,
        bbox_h: float,
        court_xy_raw: Tuple[float, float],
        foot_conf: float,
        is_occluded: bool,
    ) -> Dict[str, object]:
        """Process one frame observation and return filtered court coordinate + flags."""
        dt = (
            max(1e-3, timestamp - self.last_timestamp)
            if self.last_timestamp is not None
            else 0.1
        )
        self.last_timestamp = timestamp

        # First valid observation initializes Kalman directly
        if not self.kf.is_initialized:
            self.kf.initialize(court_xy_raw)
            self.history.append(
                KinematicsObs(frame_idx, timestamp, foot_y_img, bbox_h, court_xy_raw, foot_conf)
            )
            return {
                "court_xy_filtered": court_xy_raw,
                "is_jumping": False,
                "is_occluded": is_occluded,
            }

        # Case A: Both feet occluded -> Kalman coasting (capped at max_predict_s)
        if is_occluded:
            if self.occluded_since is None:
                self.occluded_since = timestamp
            if (timestamp - self.occluded_since) <= self.occluded_max_predict_s:
                pred_xy = self.kf.predict(dt, damping=0.85)
            else:
                pred_xy = self.kf.position()
            return {
                "court_xy_filtered": pred_xy,
                "is_jumping": self.is_jumping,
                "is_occluded": True,
            }
        self.occluded_since = None

        # Predict step
        last_obs = self.history[-1] if self.history else None

        # Case B: Currently airborne -> check landing conditions
        if self.is_jumping:
            assert (
                self.takeoff_time is not None
                and self.takeoff_foot_y_img is not None
                and self.takeoff_bbox_h is not None
            )
            air_time = timestamp - self.takeoff_time
            descending = (
                self.prev_air_foot_y_img is not None
                and foot_y_img >= self.prev_air_foot_y_img
            )
            near_ground = foot_y_img >= (
                self.takeoff_foot_y_img - self.land_ratio_tol * self.takeoff_bbox_h
            )
            # Horizontal escape guard: if player ran > 85 cm laterally, they are running, not jumping
            lateral_escape = (
                self.takeoff_point is not None
                and abs(court_xy_raw[0] - self.takeoff_point[0]) > 85.0
            )
            # Hover guard: only trigger if player has moved > 55 cm laterally/forward AND
            # stayed flat for >= 5 frames after 0.45s (never exit at the apex of a high jump!)
            if self.prev_air_foot_y_img is not None and abs(foot_y_img - self.prev_air_foot_y_img) < 2.0:
                self._air_flat_frames += 1
            else:
                self._air_flat_frames = 0
            hover_escape = (
                air_time > 0.45
                and self._air_flat_frames >= 5
                and self.takeoff_point is not None
                and abs(court_xy_raw[0] - self.takeoff_point[0]) > 55.0
            )

            landed = (
                (air_time >= self.max_air_time_s)
                or (descending and near_ground)
                or lateral_escape
                or hover_escape
            )

            if landed:
                self.is_jumping = False
                self.takeoff_point = None
                self.takeoff_time = None
                self.takeoff_foot_y_img = None
                self.takeoff_bbox_h = None
                self.prev_air_foot_y_img = None
                self._air_flat_frames = 0
                # Re-sync filter cleanly on verified landing point
                self.kf.initialize(court_xy_raw)
                filtered_xy = court_xy_raw
                self.history.append(
                    KinematicsObs(frame_idx, timestamp, foot_y_img, bbox_h, court_xy_raw, foot_conf)
                )
                return {
                    "court_xy_filtered": filtered_xy,
                    "is_jumping": False,
                    "is_occluded": False,
                }
            else:
                # Stay airborne: FREEZE measurement update, run damped prediction only
                self.prev_air_foot_y_img = foot_y_img
                filtered_xy = self.kf.predict(dt, damping=self.damping_factor)
                return {
                    "court_xy_filtered": filtered_xy,
                    "is_jumping": True,
                    "is_occluded": False,
                }

        # Case C: Currently grounded -> check Airborne Gate triggers
        # Require BOTH clear upward foot impulse vs recent baseline AND unphysical apparent court speed
        # so normal running / 1-frame jitter at 30 FPS NEVER false-triggers!
        trigger_takeoff = False
        if foot_conf >= 0.45 and last_obs is not None and bbox_h > 0:
            base_y = self._baseline_foot_y()
            ref_y = base_y if base_y is not None else last_obs.foot_y_img
            dy_img_up_base = ref_y - foot_y_img        # Upward lift vs median ground baseline
            dy_img_up_step = last_obs.foot_y_img - foot_y_img  # Active upward impulse this frame
            img_jump_triggered = (
                dy_img_up_base > (self.jump_up_thresh_ratio * bbox_h)
                and dy_img_up_step > (0.02 * bbox_h)
            )

            # Apparent vertical court speed moving away from camera (decreasing y_cm)
            # Must exceed max human forward sprint (~600 cm/s) AND not be mostly sideways running
            apparent_vy = (last_obs.court_xy[1] - court_xy_raw[1]) / dt
            apparent_vx = abs(court_xy_raw[0] - last_obs.court_xy[0]) / dt
            speed_jump_triggered = (
                apparent_vy > min(600.0, self.jump_vertical_speed_cm_s)
                and apparent_vy > 1.5 * apparent_vx
            )

            if img_jump_triggered and speed_jump_triggered:
                trigger_takeoff = True

        if trigger_takeoff:
            self.is_jumping = True
            takeoff_xy = self.kf.position()
            self.takeoff_point = (takeoff_xy[0], takeoff_xy[1], frame_idx)
            self.takeoff_time = timestamp
            self.takeoff_foot_y_img = (
                self._baseline_foot_y()
                if self._baseline_foot_y() is not None
                else (last_obs.foot_y_img if last_obs is not None else foot_y_img)
            )
            self.takeoff_bbox_h = bbox_h
            self.prev_air_foot_y_img = foot_y_img
            self._air_flat_frames = 0

            # Freeze Homography update on the takeoff frame too
            filtered_xy = self.kf.predict(dt, damping=self.damping_factor)
            return {
                "court_xy_filtered": filtered_xy,
                "is_jumping": True,
                "is_occluded": False,
            }

        # Normal grounded update
        self.kf.predict(dt, damping=1.0)
        filtered_xy = self.kf.update(court_xy_raw)
        self.history.append(
            KinematicsObs(frame_idx, timestamp, foot_y_img, bbox_h, court_xy_raw, foot_conf)
        )
        return {
            "court_xy_filtered": filtered_xy,
            "is_jumping": False,
            "is_occluded": False,
        }


def refine_airborne_segments(
    history: List[Dict],
    player_keys: Tuple[str, ...] = ("top", "bottom"),
) -> List[Dict]:
    """Offline post-processing: linearly interpolate ground coordinates during jumps.

    For every contiguous segment where ``players[key]["is_jumping"] == True``
    between grounded frame ``P_takeoff`` and grounded frame ``P_landing``, replace
    ``court_xy_filtered`` with the straight-line ground interpolation from
    ``P_takeoff`` to ``P_landing``. Returns a new list without mutating input.
    """
    import copy

    refined = copy.deepcopy(history)
    n = len(refined)
    if n == 0:
        return refined

    for key in player_keys:
        i = 0
        while i < n:
            pdata = refined[i].get("players", {}).get(key)
            if pdata is None or not pdata.get("is_jumping", False):
                i += 1
                continue

            # Found start of an airborne segment [start, end]
            start = i
            while i < n:
                cur = refined[i].get("players", {}).get(key)
                if cur is not None and cur.get("is_jumping", False):
                    i += 1
                else:
                    break
            end = i - 1

            # Locate P_takeoff (frame right before start) and P_landing (frame right after end)
            takeoff_idx = start - 1
            landing_idx = end + 1

            p_takeoff: Optional[Tuple[float, float]] = None
            p_landing: Optional[Tuple[float, float]] = None

            if takeoff_idx >= 0:
                td = refined[takeoff_idx].get("players", {}).get(key)
                if td is not None:
                    p_takeoff = tuple(td["court_xy_filtered"])
            if landing_idx < n:
                ld = refined[landing_idx].get("players", {}).get(key)
                if ld is not None:
                    p_landing = tuple(ld["court_xy_filtered"])

            if p_takeoff is not None and p_landing is not None:
                total_steps = float(landing_idx - takeoff_idx)
                for j in range(start, end + 1):
                    t = (j - takeoff_idx) / total_steps
                    ix = p_takeoff[0] + t * (p_landing[0] - p_takeoff[0])
                    iy = p_takeoff[1] + t * (p_landing[1] - p_takeoff[1])
                    refined[j]["players"][key]["court_xy_filtered"] = (float(ix), float(iy))
            elif p_takeoff is not None:
                for j in range(start, end + 1):
                    refined[j]["players"][key]["court_xy_filtered"] = p_takeoff
            elif p_landing is not None:
                for j in range(start, end + 1):
                    refined[j]["players"][key]["court_xy_filtered"] = p_landing

    return refined

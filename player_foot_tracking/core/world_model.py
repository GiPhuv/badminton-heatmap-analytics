"""World models for predicting player motion during occlusion / lost track.

Provides:
- ``BaseWorldModel``: minimal protocol for pluggable world models.
- ``PhysicsBWFWorldModel``: rule-based physics baseline (damped velocity + BWF base pull).
- ``TinyTrajectoryMLP`` & ``TinyMLPWorldModel``: lightweight (~5k params, ~25 KB)
  self-supervised neural world model trained 100% from scratch on real court
  trajectories ``(x, y, vx, vy)`` to imagine multi-step motion during occlusions.
- ``refine_occluded_segments``: offline bridge smoothing occluded segments between
  last-seen and re-acquired points before 10-min Heatmap generation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Protocol, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


@dataclass
class PlayerState:
    """2D court-plane kinematic state (units: cm and cm/s)."""

    x: float
    y: float
    vx: float
    vy: float
    missed_steps: int = 0
    time_missing_s: float = 0.0


class BaseWorldModel(Protocol):
    """Contract for any pluggable world model."""

    def predict_next(
        self,
        state: PlayerState,
        dt: float,
        court_w: float = 610.0,
        court_h: float = 670.0,
    ) -> PlayerState:
        ...


class PhysicsBWFWorldModel:
    """Physics-based badminton player motion predictor for short occlusions."""

    def __init__(
        self,
        base_xy: Tuple[float, float] = (305.0, 335.0),
        vel_damping: float = 0.45,
        max_speed_cm_s: float = 380.0,
        recovery_delay_s: float = 0.30,
        recovery_gain: float = 1.0,
        margin_cm: float = 20.0,
    ) -> None:
        self.base_xy = base_xy
        self.vel_damping = vel_damping
        self.max_speed_cm_s = max_speed_cm_s
        self.recovery_delay_s = recovery_delay_s
        self.recovery_gain = recovery_gain
        self.margin_cm = margin_cm

    def observe(self, state: PlayerState) -> None:
        """No-op hook for compatibility with history-aware world models."""
        return None

    def reset(self) -> None:
        return None

    def predict_next(
        self,
        state: PlayerState,
        dt: float,
        court_w: float = 610.0,
        court_h: float = 670.0,
    ) -> PlayerState:
        dt = max(1e-3, float(dt))
        time_missing = state.time_missing_s + dt

        vx = state.vx * (self.vel_damping ** (dt * 10.0))
        vy = state.vy * (self.vel_damping ** (dt * 10.0))

        if time_missing >= self.recovery_delay_s:
            dx = self.base_xy[0] - state.x
            dy = self.base_xy[1] - state.y
            vx += self.recovery_gain * dx * dt
            vy += self.recovery_gain * dy * dt

        spd = float(np.hypot(vx, vy))
        if spd > self.max_speed_cm_s:
            scale = self.max_speed_cm_s / spd
            vx *= scale
            vy *= scale

        nx = float(np.clip(state.x + vx * dt, -self.margin_cm, court_w + self.margin_cm))
        ny = float(np.clip(state.y + vy * dt, -self.margin_cm, court_h + self.margin_cm))

        return PlayerState(
            x=nx,
            y=ny,
            vx=float(vx),
            vy=float(vy),
            missed_steps=state.missed_steps + 1,
            time_missing_s=time_missing,
        )


class TinyTrajectoryMLP(nn.Module):
    """Lightweight (~5k params) MLP predicting next court displacement ``(dx, dy)``."""

    def __init__(self, hist_len: int = 5, hidden_dim: int = 64) -> None:
        super().__init__()
        self.hist_len = hist_len
        in_dim = hist_len * 4 + 1  # [x, y, vx, vy] * hist_len + dt
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyMLPWorldModel:
    """Self-supervised learned world model with automatic physics fallback.

    Maintains a rolling buffer of the last ``hist_len`` observed states. During
    occlusion, rolls out autoregressively using ``TinyTrajectoryMLP`` while
    enforcing physical speed caps and BWF court boundaries.
    """

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        hist_len: int = 5,
        hidden_dim: int = 64,
        max_speed_cm_s: float = 700.0,
        margin_cm: float = 20.0,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.hist_len = hist_len
        self.max_speed_cm_s = max_speed_cm_s
        self.margin_cm = margin_cm
        self.fallback = PhysicsBWFWorldModel(max_speed_cm_s=max_speed_cm_s, margin_cm=margin_cm)

        if weights_path is not None:
            ckpt = torch.load(str(weights_path), map_location=self.device)
            self.hist_len = int(ckpt.get("hist_len", hist_len)) if isinstance(ckpt, dict) else hist_len
            hidden_dim = int(ckpt.get("hidden_dim", hidden_dim)) if isinstance(ckpt, dict) else hidden_dim
            self.model = TinyTrajectoryMLP(hist_len=self.hist_len, hidden_dim=hidden_dim).to(self.device)
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            self.model.load_state_dict(state)
        else:
            self.model = TinyTrajectoryMLP(hist_len=self.hist_len, hidden_dim=hidden_dim).to(self.device)

        self.model.eval()
        self._buf: Deque[Tuple[float, float, float, float]] = deque(maxlen=self.hist_len)

    def reset(self) -> None:
        self._buf.clear()

    def observe(self, state: PlayerState) -> None:
        self._buf.append((state.x, state.y, state.vx, state.vy))

    @staticmethod
    def encode_window(
        window: List[Tuple[float, float, float, float]],
        dt: float,
        court_w: float = 610.0,
        court_h: float = 670.0,
    ) -> np.ndarray:
        feats = []
        for x, y, vx, vy in window:
            feats.extend([x / court_w, y / court_h, vx / 500.0, vy / 500.0])
        feats.append(min(1.0, max(0.01, dt)))
        return np.asarray(feats, dtype=np.float32)

    @torch.inference_mode()
    def predict_next(
        self,
        state: PlayerState,
        dt: float,
        court_w: float = 610.0,
        court_h: float = 670.0,
    ) -> PlayerState:
        dt = max(1e-3, float(dt))
        if len(self._buf) < self.hist_len:
            nxt = self.fallback.predict_next(state, dt=dt, court_w=court_w, court_h=court_h)
            self._buf.append((nxt.x, nxt.y, nxt.vx, nxt.vy))
            return nxt

        feat = self.encode_window(list(self._buf), dt=dt, court_w=court_w, court_h=court_h)
        inp = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        delta = self.model(inp)[0].cpu().numpy()
        dx_cm = float(delta[0]) * 100.0
        dy_cm = float(delta[1]) * 100.0

        # Physical speed cap
        max_step = self.max_speed_cm_s * dt
        step = float(np.hypot(dx_cm, dy_cm))
        if step > max_step and step > 1e-6:
            scale = max_step / step
            dx_cm *= scale
            dy_cm *= scale

        nx = float(np.clip(state.x + dx_cm, -self.margin_cm, court_w + self.margin_cm))
        ny = float(np.clip(state.y + dy_cm, -self.margin_cm, court_h + self.margin_cm))
        vx = (nx - state.x) / dt
        vy = (ny - state.y) / dt

        nxt = PlayerState(
            x=nx,
            y=ny,
            vx=float(vx),
            vy=float(vy),
            missed_steps=state.missed_steps + 1,
            time_missing_s=state.time_missing_s + dt,
        )
        self._buf.append((nxt.x, nxt.y, nxt.vx, nxt.vy))
        return nxt


class VisualKinematicWorldModel:
    """Hybrid Visual-Kinematic World Model (100% OpenCV Optical Flow + Kinematic fallback).

    - **Layer 1 (Visual Short-Term Tracker):** Uses pyramidal Lucas-Kanade Optical Flow
      with forward-backward consistency check on keypoints inside the player's body/feet
      region. When the detector drops a frame (motion blur, extreme lunge, partial net
      occlusion), Optical Flow tracks exact braking & direction changes pixel-by-pixel.
    - **Layer 2 (Kinematic World Model):** When visual points are completely lost
      (full 100% occlusion), seamlessly falls back to ``PhysicsBWFWorldModel`` (or
      ``TinyMLPWorldModel``) with BWF court bounds and base-recovery dynamics.
    """

    def __init__(
        self,
        kinematic_model: Optional[BaseWorldModel] = None,
        max_speed_cm_s: float = 650.0,
        margin_cm: float = 20.0,
        min_flow_points: int = 4,
        fb_err_thresh_px: float = 2.2,
    ) -> None:
        self.kinematic: BaseWorldModel = kinematic_model or PhysicsBWFWorldModel(
            max_speed_cm_s=380.0, margin_cm=margin_cm
        )
        self.max_speed_cm_s = max_speed_cm_s
        self.margin_cm = margin_cm
        self.min_flow_points = min_flow_points
        self.fb_err_thresh_px = fb_err_thresh_px

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._last_bbox: Optional[Tuple[float, float, float, float]] = None
        self._last_foot_img: Optional[Tuple[float, float]] = None
        self.last_mode: str = "kinematic"

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None
        self._last_bbox = None
        self._last_foot_img = None
        self.last_mode = "kinematic"
        if hasattr(self.kinematic, "reset"):
            self.kinematic.reset()

    def observe(self, state: PlayerState) -> None:
        if hasattr(self.kinematic, "observe"):
            self.kinematic.observe(state)

    @staticmethod
    def _seed_keypoints(
        gray: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]],
        foot_img: Optional[Tuple[float, float]],
    ) -> Optional[np.ndarray]:
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            bw = max(4.0, x2 - x1)
            bh = max(4.0, y2 - y1)
            # Focus on torso + legs + shoes (inset 12% horizontally to avoid court background)
            rx1 = max(0, int(round(x1 + 0.12 * bw)))
            rx2 = min(w, int(round(x2 - 0.12 * bw)))
            ry1 = max(0, int(round(y1 + 0.18 * bh)))
            ry2 = min(h, int(round(y2)))
            if rx2 > rx1 + 4 and ry2 > ry1 + 4:
                mask[ry1:ry2, rx1:rx2] = 255
        elif foot_img is not None:
            fx, fy = int(round(foot_img[0])), int(round(foot_img[1]))
            rx1, rx2 = max(0, fx - 35), min(w, fx + 35)
            ry1, ry2 = max(0, fy - 90), min(h, fy + 10)
            if rx2 > rx1 + 4 and ry2 > ry1 + 4:
                mask[ry1:ry2, rx1:rx2] = 255
        else:
            return None

        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=40,
            qualityLevel=0.04,
            minDistance=4,
            mask=mask,
            blockSize=5,
        )
        return pts

    def observe_frame(
        self,
        frame_bgr: np.ndarray,
        state: PlayerState,
        bbox: Optional[Tuple[float, float, float, float]],
        foot_img: Optional[Tuple[float, float]],
    ) -> None:
        """Record visual appearance & keypoints on every detected frame."""
        self.observe(state)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self._prev_gray = gray
        self._last_bbox = bbox
        self._last_foot_img = foot_img
        self._prev_pts = self._seed_keypoints(gray, bbox, foot_img)

    def predict_next(
        self,
        state: PlayerState,
        dt: float,
        court_w: float = 610.0,
        court_h: float = 670.0,
    ) -> PlayerState:
        """Pure kinematic fallback when no image frame is provided."""
        self.last_mode = "kinematic"
        return self.kinematic.predict_next(state, dt=dt, court_w=court_w, court_h=court_h)

    def predict_next_visual(
        self,
        frame_bgr: np.ndarray,
        state: PlayerState,
        dt: float,
        H_img_to_2d_cm: np.ndarray,
        court_w: float = 610.0,
        court_h: float = 670.0,
    ) -> Tuple[PlayerState, Optional[Tuple[float, float]], Optional[Tuple[float, float, float, float]]]:
        """Track player visually with Optical Flow; fall back to kinematic model if fully occluded."""
        dt = max(1e-3, float(dt))
        cur_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if (
            self._prev_gray is not None
            and self._prev_pts is not None
            and len(self._prev_pts) >= self.min_flow_points
            and self._last_foot_img is not None
        ):
            lk_params = dict(
                winSize=(17, 17),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            nxt_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, cur_gray, self._prev_pts, None, **lk_params
            )
            if nxt_pts is not None and st_fwd is not None:
                bwd_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                    cur_gray, self._prev_gray, nxt_pts, None, **lk_params
                )
                if bwd_pts is not None and st_bwd is not None:
                    fb_err = np.linalg.norm(
                        self._prev_pts.reshape(-1, 2) - bwd_pts.reshape(-1, 2), axis=1
                    )
                    ok = (
                        (st_fwd.reshape(-1) == 1)
                        & (st_bwd.reshape(-1) == 1)
                        & (fb_err < self.fb_err_thresh_px)
                    )
                    if int(np.sum(ok)) >= self.min_flow_points:
                        p_old = self._prev_pts.reshape(-1, 2)[ok]
                        p_new = nxt_pts.reshape(-1, 2)[ok]
                        disp = p_new - p_old
                        # Robust median displacement (ignores background/outlier points)
                        dx_img = float(np.median(disp[:, 0]))
                        dy_img = float(np.median(disp[:, 1]))

                        # Reject unphysical frame-to-frame image jumps
                        if float(np.hypot(dx_img, dy_img)) <= 45.0:
                            new_foot = (
                                self._last_foot_img[0] + dx_img,
                                self._last_foot_img[1] + dy_img,
                            )
                            new_bbox = (
                                (
                                    self._last_bbox[0] + dx_img,
                                    self._last_bbox[1] + dy_img,
                                    self._last_bbox[2] + dx_img,
                                    self._last_bbox[3] + dy_img,
                                )
                                if self._last_bbox is not None
                                else None
                            )
                            # Project updated foot point through Homography
                            vec = np.array([new_foot[0], new_foot[1], 1.0], dtype=np.float64)
                            proj = H_img_to_2d_cm @ vec
                            if abs(proj[2]) > 1e-9:
                                cx = float(proj[0] / proj[2])
                                cy = float(proj[1] / proj[2])
                                step_cm = float(np.hypot(cx - state.x, cy - state.y))
                                max_step = self.max_speed_cm_s * dt + 25.0
                                if step_cm <= max_step:
                                    nx = float(np.clip(cx, -self.margin_cm, court_w + self.margin_cm))
                                    ny = float(np.clip(cy, -self.margin_cm, court_h + self.margin_cm))
                                    vx = (nx - state.x) / dt
                                    vy = (ny - state.y) / dt
                                    nxt_state = PlayerState(
                                        x=nx,
                                        y=ny,
                                        vx=float(vx),
                                        vy=float(vy),
                                        missed_steps=state.missed_steps + 1,
                                        time_missing_s=state.time_missing_s + dt,
                                    )
                                    self._prev_gray = cur_gray
                                    self._last_foot_img = new_foot
                                    self._last_bbox = new_bbox
                                    if int(np.sum(ok)) < 12:
                                        self._prev_pts = self._seed_keypoints(
                                            cur_gray, new_bbox, new_foot
                                        )
                                    else:
                                        self._prev_pts = p_new.reshape(-1, 1, 2).astype(np.float32)
                                    self.last_mode = "visual_flow"
                                    self.observe(nxt_state)
                                    return nxt_state, new_foot, new_bbox

        # Fallback: full occlusion -> Kinematic World Model
        self._prev_gray = cur_gray
        self.last_mode = "kinematic"
        nxt_state = self.kinematic.predict_next(state, dt=dt, court_w=court_w, court_h=court_h)
        return nxt_state, None, None


def refine_occluded_segments(history: List[Dict]) -> List[Dict]:
    """Offline Occlusion Bridge: velocity-preserving Cubic Hermite Spline across gaps.

    - If an occluded segment was tracked visually by Optical Flow (``source == "world_model_visual"``),
      distributes only the small residual boundary error linearly so real mid-gap turns/braking
      captured by Optical Flow are preserved!
    - Otherwise (pure blind kinematic occlusion), bridges ``p0 -> p1`` using a Cubic Hermite
      Spline with real entrance/exit velocities ``(m0, m1)`` clamped against overshoot.
    """
    import copy

    refined = copy.deepcopy(history)
    n = len(refined)
    i = 0
    while i < n:
        if not refined[i].get("is_occluded", False):
            i += 1
            continue
        start = i
        while i < n and refined[i].get("is_occluded", False):
            i += 1
        end = i - 1

        prev_idx = start - 1
        next_idx = end + 1
        p0 = refined[prev_idx].get("court_xy") if prev_idx >= 0 else None
        p1 = refined[next_idx].get("court_xy") if next_idx < n else None

        if p0 is not None and p1 is not None:
            span = float(next_idx - prev_idx)
            all_visual = all(
                refined[j].get("source") == "world_model_visual"
                and refined[j].get("court_xy") is not None
                for j in range(start, end + 1)
            )
            if all_visual:
                # Preserve Optical Flow curve while seamlessly closing any small endpoint drift
                p_end_est = refined[end]["court_xy"]
                err_x = p1[0] - p_end_est[0]
                err_y = p1[1] - p_end_est[1]
                for j in range(start, end + 1):
                    w = (j - prev_idx) / span
                    cx, cy = refined[j]["court_xy"]
                    refined[j]["court_xy"] = (float(cx + w * err_x), float(cy + w * err_y))
            else:
                # Estimate entrance tangent m0 and exit tangent m1 (scaled over segment span)
                p0_arr = np.asarray(p0, dtype=np.float64)
                p1_arr = np.asarray(p1, dtype=np.float64)
                chord = p1_arr - p0_arr
                chord_len = float(np.linalg.norm(chord))

                if prev_idx >= 2 and refined[prev_idx - 2].get("court_xy") is not None:
                    v0 = (p0_arr - np.asarray(refined[prev_idx - 2]["court_xy"], dtype=np.float64)) / 2.0
                    m0 = v0 * span
                else:
                    m0 = chord.copy()

                if next_idx + 2 < n and refined[next_idx + 2].get("court_xy") is not None:
                    v1 = (np.asarray(refined[next_idx + 2]["court_xy"], dtype=np.float64) - p1_arr) / 2.0
                    m1 = v1 * span
                else:
                    m1 = chord.copy()

                # Clamp tangents to prevent spline loops / overshoot
                max_tan = max(25.0, 1.5 * chord_len)
                for vec in (m0, m1):
                    mag = float(np.linalg.norm(vec))
                    if mag > max_tan and mag > 1e-6:
                        vec *= max_tan / mag

                for j in range(start, end + 1):
                    t = (j - prev_idx) / span
                    t2 = t * t
                    t3 = t2 * t
                    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
                    h10 = t3 - 2.0 * t2 + t
                    h01 = -2.0 * t3 + 3.0 * t2
                    h11 = t3 - t2
                    pt = h00 * p0_arr + h10 * m0 + h01 * p1_arr + h11 * m1
                    refined[j]["court_xy"] = (float(pt[0]), float(pt[1]))
        elif p0 is not None:
            for j in range(start, end + 1):
                refined[j]["court_xy"] = p0
    return refined

"""Single-half-court (near player) Adapter/Wrapper tracker with ROI Polygon,
post-Homography BWF filtering, Kalman Filter 2D, and pluggable world_model.

Designed specifically to plug straight into:
- Input:  ANY 3A detector (BBox / Mask / foot keypoints) via ``adapters.py``
          + Homography ``H (3x3)`` from ``court calibration.py`` (``homography.json``)
- Output: ``(t, x_cm, y_cm)`` CSV/JSON directly consumed by ``heatmap-engine.py``
          (half-court BWF coords: x in [0, 610] cm, y in [0, 670] cm).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .adapters import Detection, DetectorAdapter, normalize_detections
from .jump_handler import KalmanFilter2D, PlayerKinematicsTracker
from .world_model import (
    BaseWorldModel,
    PhysicsBWFWorldModel,
    PlayerState,
    VisualKinematicWorldModel,
    refine_occluded_segments,
)


HALF_COURT_W_CM: float = 610.0
HALF_COURT_H_CM: float = 670.0


def apply_homography_pt(H: np.ndarray, pt_xy: Tuple[float, float]) -> Tuple[float, float]:
    vec = np.array([pt_xy[0], pt_xy[1], 1.0], dtype=np.float64)
    proj = H @ vec
    if abs(proj[2]) < 1e-9:
        return (float("nan"), float("nan"))
    return (float(proj[0] / proj[2]), float(proj[1] / proj[2]))


def derive_roi_polygon_from_H(
    H_img_to_2d_cm: np.ndarray,
    court_w: float = HALF_COURT_W_CM,
    court_h: float = HALF_COURT_H_CM,
    pad_cm: float = 45.0,
    y_top_cm: float = -15.0,
) -> np.ndarray:
    """Compute image-space 4-corner ROI polygon by projecting half-court corners via H^-1."""
    H_inv = np.linalg.inv(H_img_to_2d_cm)
    world_corners = np.array(
        [
            [-pad_cm, y_top_cm],
            [court_w + pad_cm, y_top_cm],
            [court_w + pad_cm, court_h + pad_cm],
            [-pad_cm, court_h + pad_cm],
        ],
        dtype=np.float64,
    ).reshape(-1, 1, 2)
    img_poly = cv2.perspectiveTransform(world_corners, H_inv).reshape(-1, 2)
    return img_poly.astype(np.float32)


def load_homography_matrix(path: str | Path) -> np.ndarray:
    """Load H (3x3) from ``court calibration.py`` JSON or numpy ``.npy`` file."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        H = np.load(str(p)).astype(np.float64)
    else:
        obj = json.loads(p.read_text(encoding="utf-8"))
        H = np.asarray(
            obj.get("H_img_to_2d_cm") or obj.get("H") or obj.get("homography") or obj,
            dtype=np.float64,
        )
    if H.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homography matrix in {path}, got {H.shape}")
    return H


class SingleHalfCourtTracker:
    """Universal tracker for 1 near-camera player on a 610x670 cm BWF half-court.

    Pipeline per frame:
    1. Run ``detector.predict(frame_bgr)`` -> ``normalize_detections`` (BBox / Mask / foot).
    2. Image-space **ROI Polygon** gate (``cv2.pointPolygonTest``) — drops spectators,
       umpire, and far-side opponent immediately.
    3. **Homography** projection -> post-Homography BWF bounds filter
       (``x in [x_min, x_max], y in [y_min, y_max]``).
    4. Track association + **Velocity Gating** (max ``850 cm/s``).
    5. Online **Kalman Filter 2D** update when detected; when lost / occluded,
       delegate state rollout to pluggable **`world_model.predict_next()`**!
    """

    def __init__(
        self,
        detector: DetectorAdapter,
        H_img_to_2d_cm: np.ndarray,
        roi_polygon: Optional[Sequence[Tuple[float, float]] | np.ndarray] = None,
        world_model: Optional[BaseWorldModel] = None,
        court_w: float = HALF_COURT_W_CM,
        court_h: float = HALF_COURT_H_CM,
        roi_x_margin_cm: float = 40.0,
        roi_y_top_cm: float = 0.0,
        roi_y_bot_margin_cm: float = 50.0,
        max_speed_cm_s: float = 850.0,
        max_occlusion_s: float = 1.5,
        kalman_meas_noise_cm: float = 14.0,
        enable_airborne_gate: bool = True,
    ) -> None:
        self.detector = detector
        self.H = np.asarray(H_img_to_2d_cm, dtype=np.float64)
        self.court_w = court_w
        self.court_h = court_h

        self.roi_polygon: np.ndarray = (
            np.asarray(roi_polygon, dtype=np.float32).reshape(-1, 2)
            if roi_polygon is not None
            else derive_roi_polygon_from_H(
                self.H, court_w, court_h, pad_cm=max(45.0, roi_x_margin_cm), y_top_cm=min(-15.0, roi_y_top_cm)
            )
        )
        self.x_min = -roi_x_margin_cm
        self.x_max = court_w + roi_x_margin_cm
        self.y_min = roi_y_top_cm
        self.y_max = court_h + roi_y_bot_margin_cm
        self.max_speed_cm_s = max_speed_cm_s
        self.max_occlusion_s = max_occlusion_s
        self.enable_airborne_gate = enable_airborne_gate

        self.world_model: BaseWorldModel = world_model or VisualKinematicWorldModel(
            kinematic_model=PhysicsBWFWorldModel(base_xy=(court_w * 0.5, court_h * 0.5))
        )
        self.kf = KalmanFilter2D(
            process_noise_pos=35.0,
            process_noise_vel=1800.0,
            measurement_noise=min(kalman_meas_noise_cm, 6.5),
        )
        self.kinematics = PlayerKinematicsTracker(jump_up_thresh_ratio=0.12)

        self.state: Optional[PlayerState] = None
        self.last_timestamp: Optional[float] = None
        self.missed_frames: int = 0
        self.time_missing_s: float = 0.0

    def reset_state(self) -> None:
        """Reset tracking state cleanly (e.g. after a NO_COURT replay/cutaway)."""
        self.state = None
        self.last_timestamp = None
        self.missed_frames = 0
        self.time_missing_s = 0.0
        self.kf.x = None
        self.kinematics.kf.x = None
        self.kinematics.is_jumping = False
        self.kinematics.history.clear()
        if hasattr(self.world_model, "reset"):
            self.world_model.reset()

    def update_homography(
        self,
        H_img_to_2d_cm: np.ndarray,
        recompute_roi: bool = True,
    ) -> None:
        self.H = np.asarray(H_img_to_2d_cm, dtype=np.float64)
        if recompute_roi:
            self.roi_polygon = derive_roi_polygon_from_H(self.H, self.court_w, self.court_h)

    def _inside_roi_polygon(self, pt_xy: Tuple[float, float]) -> bool:
        res = cv2.pointPolygonTest(
            self.roi_polygon.reshape(-1, 1, 2),
            (float(pt_xy[0]), float(pt_xy[1])),
            False,
        )
        return res >= 0

    def _inside_court_bounds(self, court_xy: Tuple[float, float]) -> bool:
        x, y = court_xy
        return (
            np.isfinite(x)
            and np.isfinite(y)
            and self.x_min <= x <= self.x_max
            and self.y_min <= y <= self.y_max
        )

    def _select_candidate(
        self,
        dets: List[Detection],
        dt: float,
    ) -> Optional[Tuple[Detection, Tuple[float, float]]]:
        valid: List[Tuple[Detection, Tuple[float, float]]] = []
        for det in dets:
            # Filter 1: Image-space ROI Polygon
            if not self._inside_roi_polygon(det.foot_point):
                continue
            # Filter 2: Post-Homography BWF half-court bounds
            # Allow slight 15 cm net-line continuity slack if player is already tracked near net
            court_xy = apply_homography_pt(self.H, det.foot_point)
            in_bounds = self._inside_court_bounds(court_xy)
            if (
                not in_bounds
                and self.state is not None
                and self.missed_frames < 3
                and self.state.y < 90.0
                and np.isfinite(court_xy[0])
                and np.isfinite(court_xy[1])
                and self.x_min <= court_xy[0] <= self.x_max
                and (self.y_min - 18.0) <= court_xy[1] <= self.y_max
                and float(np.hypot(court_xy[0] - self.state.x, court_xy[1] - self.state.y)) < 60.0
            ):
                in_bounds = True
            if not in_bounds:
                continue
            valid.append((det, court_xy))

        if not valid:
            return None

        # Choose single best near-player candidate using proximity + score + depth
        # Add 120 cm slack for Kalman lag + fast badminton lunges at 30 FPS
        # (opponent is already excluded by ROI Polygon + Homography bounds)
        airborne_slack = (
            180.0 if (self.enable_airborne_gate and self.kinematics.is_jumping) else 0.0
        )
        max_jump_cm = (
            120.0
            + airborne_slack
            + self.max_speed_cm_s * max(1e-3, dt) * (self.missed_frames + 1)
        )
        best: Optional[Tuple[Detection, Tuple[float, float]]] = None
        best_cost = float("inf")
        # Re-acquire cleanly if missed >= 5 frames (prevents world_model death spiral!)
        use_prev = (
            self.state is not None
            and self.missed_frames < 5
            and self.time_missing_s <= self.max_occlusion_s
        )

        for det, (cx, cy) in valid:
            d_prev = (
                float(np.hypot(cx - self.state.x, cy - self.state.y))
                if use_prev and self.state is not None
                else 0.0
            )
            # Filter 3: Physical velocity gating
            if use_prev and d_prev > max_jump_cm:
                continue
            # Strongly prefer closer to prev state & deeper in near half-court (never jump to opponent!)
            cost = (1.0 * d_prev if use_prev else 0.0) - 1.0 * cy - 20.0 * det.score
            if cost < best_cost:
                best_cost = cost
                best = (det, (cx, cy))
        return best

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp: float,
    ) -> Dict:
        dt = (
            max(1e-3, timestamp - self.last_timestamp)
            if self.last_timestamp is not None
            else 0.1
        )
        self.last_timestamp = timestamp

        raw = self.detector.predict(frame_bgr)
        dets = normalize_detections(raw, frame_bgr.shape[:2])
        chosen = self._select_candidate(dets, dt)

        # Case 1: Valid near-player detection -> Airborne Gate + Kalman update
        if chosen is not None:
            det, raw_xy = chosen
            is_jumping = False
            bbox_h = (
                float(max(1.0, det.bbox[3] - det.bbox[1]))
                if det.bbox is not None
                else 180.0
            )
            if self.enable_airborne_gate:
                k_res = self.kinematics.update(
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    foot_y_img=det.foot_point[1],
                    bbox_h=bbox_h,
                    court_xy_raw=raw_xy,
                    foot_conf=det.score,
                    is_occluded=False,
                )
                fx, fy = k_res["court_xy_filtered"]
                is_jumping = bool(k_res["is_jumping"])
                if self.kinematics.kf.x is not None:
                    vx = float(self.kinematics.kf.x[2, 0])
                    vy = float(self.kinematics.kf.x[3, 0])
                else:
                    vx, vy = 0.0, 0.0
                # Keep self.kf synced as well
                if not self.kf.is_initialized:
                    self.kf.initialize((fx, fy))
                elif self.kf.x is not None:
                    self.kf.x[0, 0], self.kf.x[1, 0], self.kf.x[2, 0], self.kf.x[3, 0] = fx, fy, vx, vy
            else:
                if not self.kf.is_initialized or self.time_missing_s > self.max_occlusion_s:
                    self.kf.initialize(raw_xy)
                    fx, fy = raw_xy
                    vx, vy = 0.0, 0.0
                else:
                    self.kf.predict(dt, damping=1.0)
                    fx, fy = self.kf.update(raw_xy)
                    assert self.kf.x is not None
                    vx, vy = float(self.kf.x[2, 0]), float(self.kf.x[3, 0])

            # Clamp output strictly inside tracking ROI
            fx = float(np.clip(fx, self.x_min, self.x_max))
            fy = float(np.clip(fy, self.y_min, self.y_max))
            self.missed_frames = 0
            self.time_missing_s = 0.0
            self.state = PlayerState(x=fx, y=fy, vx=vx, vy=vy, missed_steps=0, time_missing_s=0.0)
            if hasattr(self.world_model, "observe_frame"):
                self.world_model.observe_frame(frame_bgr, self.state, det.bbox, det.foot_point)
            elif hasattr(self.world_model, "observe"):
                self.world_model.observe(self.state)

            return {
                "frame_idx": int(frame_idx),
                "timestamp": float(timestamp),
                "bbox": det.bbox,
                "foot_img": det.foot_point,
                "score": float(det.score),
                "source": det.source,
                "court_xy_raw": raw_xy,
                "court_xy": (fx, fy),
                "is_jumping": is_jumping,
                "is_occluded": False,
                "is_predicted_by_world_model": False,
            }

        # Case 2: Lost detection / occlusion -> Visual-Kinematic world_model rolls out state!
        self.missed_frames += 1
        self.time_missing_s += dt
        if self.state is None:
            return {
                "frame_idx": int(frame_idx),
                "timestamp": float(timestamp),
                "bbox": None,
                "foot_img": None,
                "score": 0.0,
                "source": "none",
                "court_xy_raw": None,
                "court_xy": None,
                "is_jumping": False,
                "is_occluded": True,
                "is_predicted_by_world_model": False,
            }

        vis_foot: Optional[Tuple[float, float]] = None
        vis_bbox: Optional[Tuple[float, float, float, float]] = None
        wm_source = "world_model"
        if hasattr(self.world_model, "predict_next_visual"):
            next_state, vis_foot, vis_bbox = self.world_model.predict_next_visual(
                frame_bgr,
                self.state,
                dt=dt,
                H_img_to_2d_cm=self.H,
                court_w=self.court_w,
                court_h=self.court_h,
            )
            if getattr(self.world_model, "last_mode", "") == "visual_flow":
                wm_source = "world_model_visual"
        else:
            next_state = self.world_model.predict_next(
                self.state, dt=dt, court_w=self.court_w, court_h=self.court_h
            )

        self.state = next_state
        # Keep Kalman filter & kinematics synchronized with the world model's imagined state
        for kf_obj in (self.kf, self.kinematics.kf):
            if kf_obj.is_initialized and kf_obj.x is not None:
                kf_obj.x[0, 0] = next_state.x
                kf_obj.x[1, 0] = next_state.y
                kf_obj.x[2, 0] = next_state.vx
                kf_obj.x[3, 0] = next_state.vy

        return {
            "frame_idx": int(frame_idx),
            "timestamp": float(timestamp),
            "bbox": vis_bbox,
            "foot_img": vis_foot,
            "score": 0.0,
            "source": wm_source,
            "court_xy_raw": None,
            "court_xy": (next_state.x, next_state.y),
            "is_jumping": False,
            "is_occluded": True,
            "is_predicted_by_world_model": True,
        }


def refine_single_half_history(history: List[Dict]) -> List[Dict]:
    """Offline post-processing: linearly interpolate ``court_xy`` across airborne segments."""
    import copy

    refined = copy.deepcopy(history)
    n = len(refined)
    i = 0
    while i < n:
        if not refined[i].get("is_jumping", False):
            i += 1
            continue
        start = i
        while i < n and refined[i].get("is_jumping", False):
            i += 1
        end = i - 1

        t_idx = start - 1
        l_idx = end + 1
        p_takeoff = refined[t_idx]["court_xy"] if (t_idx >= 0 and refined[t_idx].get("court_xy") is not None) else None
        p_landing = refined[l_idx]["court_xy"] if (l_idx < n and refined[l_idx].get("court_xy") is not None) else None

        if p_takeoff is not None and p_landing is not None:
            span = float(l_idx - t_idx)
            for j in range(start, end + 1):
                frac = (j - t_idx) / span
                ix = p_takeoff[0] + frac * (p_landing[0] - p_takeoff[0])
                iy = p_takeoff[1] + frac * (p_landing[1] - p_takeoff[1])
                refined[j]["court_xy"] = (float(ix), float(iy))
        elif p_takeoff is not None:
            for j in range(start, end + 1):
                refined[j]["court_xy"] = p_takeoff
        elif p_landing is not None:
            for j in range(start, end + 1):
                refined[j]["court_xy"] = p_landing
    return refined


def smooth_trajectory_zero_phase(
    history: List[Dict],
    window: int = 7,
    polyorder: int = 2,
) -> List[Dict]:
    """Zero-phase Savitzky-Golay smoothing on ``court_xy`` (zero lag + silky smooth motion)."""
    import copy
    from scipy.signal import savgol_filter

    smoothed = copy.deepcopy(history)
    valid_idx = [i for i, r in enumerate(smoothed) if r.get("court_xy") is not None]
    if len(valid_idx) < window:
        return smoothed

    # Split into contiguous valid runs
    runs: List[List[int]] = []
    for idx in valid_idx:
        if not runs or idx > runs[-1][-1] + 1:
            runs.append([idx])
        else:
            runs[-1].append(idx)

    for run in runs:
        if len(run) < window:
            continue
        xs = np.array([smoothed[i]["court_xy"][0] for i in run], dtype=np.float64)
        ys = np.array([smoothed[i]["court_xy"][1] for i in run], dtype=np.float64)
        xs_s = savgol_filter(xs, window_length=window, polyorder=polyorder)
        ys_s = savgol_filter(ys, window_length=window, polyorder=polyorder)
        for k, idx in enumerate(run):
            smoothed[idx]["court_xy"] = (float(xs_s[k]), float(ys_s[k]))
    return smoothed


def detect_and_freeze_parabolic_jumps(
    history: List[Dict],
    min_lift_ratio: float = 0.11,
    min_dur_s: float = 0.15,
    max_dur_s: float = 0.95,
    min_rise_px_s: float = 75.0,
    max_ground_disp_cm: float = 220.0,
) -> List[Dict]:
    """Offline Chord-Referenced Parabolic Airborne Gate: detects BOTH standing jumps
    (up to 0.95s high jump smashes) AND diagonal jumps by measuring a sharp upward foot
    bulge above the straight takeoff->landing chord, then linearly interpolates floor
    coordinates from takeoff to landing (never exits mid-air at the jump apex!).
    """
    import copy

    out = copy.deepcopy(history)
    n = len(out)
    a = 0
    while a < n - 4:
        ra = out[a]
        fa = ra.get("foot_img")
        ba = ra.get("bbox")
        pa = ra.get("court_xy")
        if fa is None or ba is None or pa is None or ra.get("is_occluded", False):
            a += 1
            continue

        ya = float(fa[1])
        bh_a = max(40.0, float(ba[3] - ba[1]))
        ta = float(ra["timestamp"])

        # Collect contiguous valid lookahead frames up to max_dur_s (up to 34 frames @ 30 FPS)
        ys_win: List[float] = [ya]
        y1_win: List[float] = [float(ba[1])]
        bh_win: List[float] = [bh_a]
        valid_b_list: List[int] = [a]
        for b in range(a + 1, min(n, a + 34)):
            rb = out[b]
            fb = rb.get("foot_img")
            bb = rb.get("bbox")
            pb = rb.get("court_xy")
            if fb is None or bb is None or pb is None or rb.get("is_occluded", False):
                break
            if float(rb["timestamp"]) - ta > max_dur_s:
                break
            ys_win.append(float(fb[1]))
            y1_win.append(float(bb[1]))
            bh_win.append(max(40.0, float(bb[3] - bb[1])))
            valid_b_list.append(b)

        best_b = None
        best_bulge = 0.0
        for idx_b in range(4, len(valid_b_list)):
            b = valid_b_list[idx_b]
            dur = float(out[b]["timestamp"]) - ta
            if dur < min_dur_s:
                continue
            yb = ys_win[idx_b]
            span = float(idx_b)

            # Find max upward bulge above straight chord connecting (a, ya) -> (b, yb)
            max_bulge = -1e9
            peak_rel = 0
            for k in range(1, idx_b):
                chord_y = ya + (k / span) * (yb - ya)
                bulge = chord_y - ys_win[k]
                if bulge > max_bulge:
                    max_bulge = bulge
                    peak_rel = k

            y_peak = ys_win[peak_rel]
            t_rise = max(1e-3, float(out[valid_b_list[peak_rel]]["timestamp"]) - ta)
            t_fall = max(1e-3, float(out[b]["timestamp"]) - float(out[valid_b_list[peak_rel]]["timestamp"]))
            rise_rate = max_bulge / t_rise
            fall_rate = max_bulge / t_fall

            # Perspective-height & whole-body lift guard:
            # Running forward toward the net shrinks bbox_h; a TRUE jump lifts BOTH head (y1)
            # and feet together while keeping bbox_h >= 92% of takeoff height!
            chord_y1 = y1_win[0] + (peak_rel / span) * (y1_win[idx_b] - y1_win[0])
            head_bulge = chord_y1 - y1_win[peak_rel]
            bh_peak = bh_win[peak_rel]
            whole_body_lifted = (
                head_bulge >= 0.70 * max_bulge
                and bh_peak >= 0.92 * bh_a
            )

            # Must have genuinely descended back down to the floor (never stop mid-air!)
            still_falling = (idx_b + 1 < len(ys_win) and ys_win[idx_b + 1] > yb + 2.0)
            if (
                not still_falling
                and whole_body_lifted
                and peak_rel >= 2
                and peak_rel <= idx_b - 2
                and max_bulge >= min_lift_ratio * bh_a
                and (yb - y_peak) >= 0.70 * max_bulge
                and rise_rate >= min_rise_px_s
                and fall_rate >= min_rise_px_s * 0.65
            ):
                pb = out[b]["court_xy"]
                disp_cm = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
                if disp_cm <= max_ground_disp_cm and max_bulge > best_bulge:
                    best_bulge = max_bulge
                    best_b = b

        if best_b is not None:
            pb = out[best_b]["court_xy"]
            span = float(best_b - a)
            for j in range(a + 1, best_b):
                frac = (j - a) / span
                out[j]["is_jumping"] = True
                out[j]["court_xy"] = (
                    float(pa[0] + frac * (pb[0] - pa[0])),
                    float(pa[1] + frac * (pb[1] - pa[1])),
                )
            a = best_b
        else:
            a += 1
    return out


def refine_full_history(history: List[Dict]) -> List[Dict]:
    """Run offline Parabolic+Online Airborne Gate, Occlusion Bridge, and zero-phase Savitzky-Golay smoothing."""
    # Run parabolic detector FIRST on full arcs so any early online apex-exit cannot distort the landing!
    air_parabolic = detect_and_freeze_parabolic_jumps(history)
    air_online = refine_single_half_history(air_parabolic)
    bridged = refine_occluded_segments(air_online)
    return smooth_trajectory_zero_phase(bridged, window=7, polyorder=2)


def export_heatmap_csv(history: List[Dict], csv_path: str | Path) -> int:
    """Export clean ``(t, x_cm, y_cm)`` CSV directly consumable by ``heatmap-engine.py``."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t", "x_cm", "y_cm", "is_occluded"])
        for rec in history:
            xy = rec.get("court_xy")
            if xy is None:
                continue
            x_cm = float(np.clip(xy[0], 0.0, HALF_COURT_W_CM))
            y_cm = float(np.clip(xy[1], 0.0, HALF_COURT_H_CM))
            wr.writerow([f"{rec['timestamp']:.3f}", f"{x_cm:.2f}", f"{y_cm:.2f}", int(bool(rec.get("is_occluded", False)))])
            count += 1
    return count

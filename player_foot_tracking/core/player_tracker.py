"""4-layer player selection funnel & end-to-end player/foot tracker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import (
    BOT_CENTER,
    COST_W_DIST_CENTER,
    COST_W_DIST_PREV,
    COST_W_MASK_SCORE,
    COURT_H,
    COURT_W,
    INTERRUPTION_CONSEC_FRAMES,
    INTERRUPTION_INNER_X_MAX,
    INTERRUPTION_INNER_X_MIN,
    INTERRUPTION_INNER_Y_MAX,
    INTERRUPTION_INNER_Y_MIN,
    INTERRUPTION_MIN_PEOPLE,
    MAX_PLAYER_SPEED_CM_S,
    NET_Y,
    NET_ZONE_X_MAX,
    NET_ZONE_X_MIN,
    NET_ZONE_Y_MAX,
    NET_ZONE_Y_MIN,
    RESET_PREV_AFTER_MISSED_FRAMES,
    ROI_X_MAX,
    ROI_X_MIN,
    ROI_Y_MAX,
    ROI_Y_MIN,
    TOP_CENTER,
    TrackingConfig,
)
from .feet_estimator import FeetEstimator
from .jump_handler import PlayerKinematicsTracker, refine_airborne_segments
from .player_detector import PlayerCandidate, PlayerDetector


def apply_homography(H: np.ndarray, pt_xy: Tuple[float, float]) -> Tuple[float, float]:
    """Project a single image point ``(x, y)`` onto court coordinates via ``H (3x3)``."""
    vec = np.array([pt_xy[0], pt_xy[1], 1.0], dtype=np.float64)
    proj = H @ vec
    w = proj[2]
    if abs(w) < 1e-9:
        return (float("nan"), float("nan"))
    return (float(proj[0] / w), float(proj[1] / w))


def make_mock_homography(
    img_w: int = 1280,
    img_h: int = 720,
    court_w: float = float(COURT_W),
    court_h: float = float(COURT_H),
) -> np.ndarray:
    """Create a realistic trapezoidal broadcast-camera mock Homography matrix."""
    import cv2

    # Source trapezoid in 16:9 TV broadcast view (0:TL, 1:TR, 2:BR, 3:BL)
    src = np.array(
        [
            [img_w * 0.30, img_h * 0.25],
            [img_w * 0.70, img_h * 0.25],
            [img_w * 0.88, img_h * 0.90],
            [img_w * 0.12, img_h * 0.90],
        ],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [0.0, 0.0],
            [court_w, 0.0],
            [court_w, court_h],
            [0.0, court_h],
        ],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src, dst)
    return H


def _in_roi(
    cx: float,
    cy: float,
    roi_bounds: Tuple[float, float, float, float] = (ROI_X_MIN, ROI_X_MAX, ROI_Y_MIN, ROI_Y_MAX),
    net_zone_bounds: Tuple[float, float, float, float] = (
        NET_ZONE_Y_MIN,
        NET_ZONE_Y_MAX,
        NET_ZONE_X_MIN,
        NET_ZONE_X_MAX,
    ),
) -> bool:
    x_min, x_max, y_min, y_max = roi_bounds
    if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
        return False
    ny_min, ny_max, nx_min, nx_max = net_zone_bounds
    if ny_min <= cy <= ny_max:
        return nx_min <= cx <= nx_max
    return True


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def select_two_players(
    candidates: List[PlayerCandidate],
    H: np.ndarray,
    prev_positions: Optional[Dict[str, Optional[Tuple[float, float]]]] = None,
    missed_frames: Optional[Dict[str, int]] = None,
    dt: float = 0.1,
    consec_interrupted_count: int = 0,
    config: Optional[TrackingConfig] = None,
) -> Tuple[Dict[str, Optional[PlayerCandidate]], bool, int]:
    """4-layer funnel to pick exactly one ``top`` and one ``bottom`` singles player.

    Returns ``(selected_dict, is_court_interrupted, updated_consec_interrupted_count)``.
    """
    cfg = config or TrackingConfig()
    prev_pos = prev_positions or {"top": None, "bottom": None}
    missed = missed_frames or {"top": 0, "bottom": 0}

    # Layer 1: Temporary ground projection + ROI & tightened net-zone gate
    in_roi: List[Tuple[PlayerCandidate, Tuple[float, float]]] = []
    inner_court_count = 0
    for cand in candidates:
        cx, cy = apply_homography(H, cand.foot_mid_img)
        if not np.isfinite(cx) or not np.isfinite(cy):
            continue
        if (
            INTERRUPTION_INNER_X_MIN <= cx <= INTERRUPTION_INNER_X_MAX
            and INTERRUPTION_INNER_Y_MIN <= cy <= INTERRUPTION_INNER_Y_MAX
        ):
            inner_court_count += 1
        if _in_roi(cx, cy, cfg.roi_bounds, cfg.net_zone_bounds):
            in_roi.append((cand, (cx, cy)))

    # Layer 2: Court interruption detection (>= 3 large people deep inside court)
    if inner_court_count >= INTERRUPTION_MIN_PEOPLE:
        consec_interrupted_count += 1
    else:
        consec_interrupted_count = 0
    is_court_interrupted = consec_interrupted_count >= INTERRUPTION_CONSEC_FRAMES

    # Layer 3 & 4: Split into top / bottom halves, apply velocity gating & cost function
    halves: Dict[str, List[Tuple[PlayerCandidate, Tuple[float, float]]]] = {
        "top": [],
        "bottom": [],
    }
    for cand, pt in in_roi:
        if pt[1] < cfg.net_y:
            halves["top"].append((cand, pt))
        else:
            halves["bottom"].append((cand, pt))

    half_centers = {"top": cfg.top_center, "bottom": cfg.bot_center}
    selected: Dict[str, Optional[PlayerCandidate]] = {"top": None, "bottom": None}

    for side in ("top", "bottom"):
        pool = halves[side]
        if not pool:
            continue

        prev_xy = prev_pos.get(side)
        m_frames = missed.get(side, 0)
        use_prev = prev_xy is not None and m_frames <= RESET_PREV_AFTER_MISSED_FRAMES
        max_jump_cm = cfg.max_player_speed_cm_s * max(1e-3, dt) * (m_frames + 1)

        best_cand: Optional[PlayerCandidate] = None
        best_cost = float("inf")

        for cand, pt in pool:
            d_prev = _dist(pt, prev_xy) if use_prev else 0.0
            # Layer 4: Physical Velocity Gating
            if use_prev and d_prev > max_jump_cm:
                continue
            d_center = _dist(pt, half_centers[side])
            cost = (
                (COST_W_DIST_PREV * d_prev if use_prev else 0.0)
                + COST_W_DIST_CENTER * d_center
                - COST_W_MASK_SCORE * cand.score
            )
            if cost < best_cost:
                best_cost = cost
                best_cand = cand

        selected[side] = best_cand

    return selected, is_court_interrupted, consec_interrupted_count


class PlayerFootTracker:
    """Orchestrates player_detector -> 4-layer funnel -> feet_estimator -> jump_handler."""

    def __init__(
        self,
        player_detector: Optional[PlayerDetector] = None,
        feet_estimator: Optional[FeetEstimator] = None,
        config: Optional[TrackingConfig] = None,
    ) -> None:
        self.cfg = config or TrackingConfig()
        self.player_detector = player_detector or PlayerDetector(config=self.cfg)
        self.feet_estimator = feet_estimator or FeetEstimator(config=self.cfg)
        self.kinematics: Dict[str, PlayerKinematicsTracker] = {
            "top": PlayerKinematicsTracker(
                jump_up_thresh_ratio=self.cfg.jump_up_thresh_ratio,
                jump_vertical_speed_cm_s=self.cfg.jump_vertical_speed_cm_s,
                max_air_time_s=self.cfg.jump_max_air_time_s,
                damping_factor=self.cfg.jump_damping_factor,
                occluded_max_predict_s=self.cfg.occluded_max_predict_s,
            ),
            "bottom": PlayerKinematicsTracker(
                jump_up_thresh_ratio=self.cfg.jump_up_thresh_ratio,
                jump_vertical_speed_cm_s=self.cfg.jump_vertical_speed_cm_s,
                max_air_time_s=self.cfg.jump_max_air_time_s,
                damping_factor=self.cfg.jump_damping_factor,
                occluded_max_predict_s=self.cfg.occluded_max_predict_s,
            ),
        }

        self.prev_positions: Dict[str, Optional[Tuple[float, float]]] = {
            "top": None,
            "bottom": None,
        }
        self.missed_frames: Dict[str, int] = {"top": 0, "bottom": 0}
        self.consec_interrupted: int = 0
        self.last_timestamp: Optional[float] = None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        H: np.ndarray,
        frame_idx: int,
        timestamp: float,
    ) -> Dict:
        """Process one sampled HD frame and return output dictionary per contract."""
        dt = (
            max(1e-3, timestamp - self.last_timestamp)
            if self.last_timestamp is not None
            else (1.0 / self.cfg.sample_fps)
        )
        self.last_timestamp = timestamp

        # 1. Detect candidate player bboxes
        candidates, _ = self.player_detector.detect(frame_bgr)

        # 2. 4-layer funnel selection
        selected, is_interrupted, self.consec_interrupted = select_two_players(
            candidates=candidates,
            H=H,
            prev_positions=self.prev_positions,
            missed_frames=self.missed_frames,
            dt=dt,
            consec_interrupted_count=self.consec_interrupted,
            config=self.cfg,
        )

        # 3. Batched HD crop + 2-foot keypoint estimation
        bboxes = {
            "top": selected["top"].bbox if selected["top"] is not None else None,
            "bottom": selected["bottom"].bbox if selected["bottom"] is not None else None,
        }
        feet_out = self.feet_estimator.estimate_batch(frame_bgr, bboxes)

        # 4. Homography + Jump Handler / Kalman 2D per player
        players_out: Dict[str, Optional[Dict]] = {"top": None, "bottom": None}
        for side in ("top", "bottom"):
            cand = selected[side]
            fout = feet_out[side]
            if cand is None or fout is None:
                self.missed_frames[side] += 1
                continue

            self.missed_frames[side] = 0
            fx, fy = fout["mid"]
            court_xy_raw = apply_homography(H, (fx, fy))
            foot_conf = max(fout["left"][2], fout["right"][2])
            bbox_h = float(max(1, cand.bbox[3] - cand.bbox[1]))

            k_res = self.kinematics[side].update(
                frame_idx=frame_idx,
                timestamp=timestamp,
                foot_y_img=fy,
                bbox_h=bbox_h,
                court_xy_raw=court_xy_raw,
                foot_conf=foot_conf,
                is_occluded=bool(fout["is_occluded"]),
            )
            self.prev_positions[side] = k_res["court_xy_filtered"]

            players_out[side] = {
                "bbox": cand.bbox,
                "feet_img": {
                    "left": fout["left"],
                    "right": fout["right"],
                    "mid": fout["mid"],
                },
                "court_xy_raw": court_xy_raw,
                "court_xy_filtered": k_res["court_xy_filtered"],
                "is_jumping": bool(k_res["is_jumping"]),
                "is_occluded": bool(k_res["is_occluded"]),
            }

        return {
            "frame_idx": int(frame_idx),
            "timestamp": float(timestamp),
            "is_court_interrupted": bool(is_interrupted),
            "players": players_out,
        }


def export_refined_trajectory(
    history: List[Dict],
    output_json_path: str | Path,
) -> List[Dict]:
    """Run offline airborne interpolation and export clean trajectory records to JSON."""
    refined = refine_airborne_segments(history)
    records: List[Dict] = []
    for item in refined:
        if item.get("is_court_interrupted", False):
            continue
        frame_idx = int(item["frame_idx"])
        timestamp = float(item["timestamp"])
        for player_id in ("top", "bottom"):
            pdata = item.get("players", {}).get(player_id)
            if pdata is None:
                continue
            x_cm, y_cm = pdata["court_xy_filtered"]
            records.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp": timestamp,
                    "player_id": player_id,
                    "x_cm": round(float(x_cm), 2),
                    "y_cm": round(float(y_cm), 2),
                    "is_jumping": bool(pdata.get("is_jumping", False)),
                    "is_occluded": bool(pdata.get("is_occluded", False)),
                }
            )

    out_path = Path(output_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    return records

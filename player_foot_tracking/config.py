"""Centralized configuration and shared BWF court constants.

Single source of truth for court geometry, model dimensions, thresholds,
and training hyperparameters. All modules MUST import constants from here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple


# ---------------------------------------------------------------------------
# 1. BWF Standard Court Coordinate System (1 cm = 1 px)
# ---------------------------------------------------------------------------
COURT_W: int = 610          # 6.1 m outer doubles width
COURT_H: int = 1340         # 13.4 m outer doubles length
NET_Y: float = 670.0        # Center net line dividing top/bottom halves
TOP_CENTER: Tuple[float, float] = (305.0, 335.0)
BOT_CENTER: Tuple[float, float] = (305.0, 1005.0)

# Fixed keypoint orderings
CORNER_ORDER = ("top_left", "top_right", "bottom_right", "bottom_left")
FOOT_ORDER = ("left", "right")


# ---------------------------------------------------------------------------
# 2. Player Detection Model (player_net) Configuration
# ---------------------------------------------------------------------------
PLAYER_INPUT_W: int = 384   # Divisible by 32
PLAYER_INPUT_H: int = 224   # Divisible by 32 (16:9 aspect ratio)
PLAYER_BASE_CH: int = 16
PLAYER_INPUT_MODE: Literal["5ch", "9ch", "3ch_single"] = "5ch"
PLAYER_MODE_TO_CHANNELS = {
    "5ch": 5,         # RGB(t) + |gray(t) - gray(t-dt)| + |gray(t+dt) - gray(t)|
    "9ch": 9,         # RGB(t-dt) + RGB(t) + RGB(t+dt)
    "3ch_single": 3,  # RGB(t) only (ablation baseline)
}
PLAYER_TEMPORAL_DROPOUT_P: float = 0.2
PLAYER_MASK_THRESH: float = 0.70
PLAYER_MORPH_OPEN_KERNEL: Tuple[int, int] = (3, 3)   # Cut thin bridges between overlapping players
PLAYER_MORPH_KERNEL: Tuple[int, int] = (3, 7)        # Tighter vertical closing (w, h) to avoid merging
PLAYER_MIN_CONTOUR_AREA_PX: float = 120.0            # On 384x224 mask
PLAYER_MIN_ASPECT_H_OVER_W: float = 0.65             # Allow diving / lunging poses
PLAYER_MAX_ASPECT_H_OVER_W: float = 5.5
PLAYER_USE_BOTTOM_BAND_FOOT: bool = True             # Anchor foot x/y on bottom 20% of mask
PLAYER_BOTTOM_BAND_RATIO: float = 0.20
PLAYER_MERGE_GUARD_RATIO: float = 1.32               # Freeze Kalman when bbox height spikes > 1.32x median


# ---------------------------------------------------------------------------
# 3. 4-Layer Player Selection Funnel Configuration
# ---------------------------------------------------------------------------
# Layer 1: Court ROI bounds (cm)
ROI_X_MIN: float = -60.0
ROI_X_MAX: float = 670.0
ROI_Y_MIN: float = -80.0
ROI_Y_MAX: float = 1420.0

# Tighter horizontal bounds around the net to exclude umpire & service judge
NET_ZONE_Y_MIN: float = 570.0
NET_ZONE_Y_MAX: float = 770.0
NET_ZONE_X_MIN: float = -15.0
NET_ZONE_X_MAX: float = 625.0

# Layer 2: Court interruption detection (moppers / ball kids)
INTERRUPTION_MIN_PEOPLE: int = 3
INTERRUPTION_CONSEC_FRAMES: int = 3
INTERRUPTION_INNER_X_MIN: float = 0.0
INTERRUPTION_INNER_X_MAX: float = float(COURT_W)
INTERRUPTION_INNER_Y_MIN: float = 0.0
INTERRUPTION_INNER_Y_MAX: float = float(COURT_H)

# Layer 3: Cost weights for selecting top / bottom player
COST_W_DIST_PREV: float = 1.0
COST_W_DIST_CENTER: float = 0.15
COST_W_MASK_SCORE: float = 50.0
RESET_PREV_AFTER_MISSED_FRAMES: int = 10

# Layer 4: Physical velocity gating (cm/s)
MAX_PLAYER_SPEED_CM_S: float = 850.0


# ---------------------------------------------------------------------------
# 4. Foot Keypoint Estimation Model (feet_net) Configuration
# ---------------------------------------------------------------------------
FEET_INPUT_H: int = 128     # Tall crop (Height x Width)
FEET_INPUT_W: int = 64
FEET_BASE_CH: int = 16      # Lightweight: ~0.5-1.5M params
FEET_CROP_PAD_RATIO: float = 0.08  # 5-10% padding around bbox
FEET_HEATMAP_SIGMA: float = 3.0    # Gaussian sigma (px) on 128x64
FEET_CONF_THRESH: float = 0.45
FEET_SUBPIXEL_WIN: int = 5         # 5x5 Center-of-Mass window
FEET_POS_WEIGHT: float = 10.0      # Weighted MSE foreground weight
FEET_POS_THRESH: float = 0.1       # Threshold on GT heatmap to apply pos_weight


# ---------------------------------------------------------------------------
# 5. Jump Handler & Kalman 2D Configuration
# ---------------------------------------------------------------------------
JUMP_UP_THRESH_RATIO: float = 0.06       # dy_img / bbox_h threshold for takeoff
JUMP_VERTICAL_SPEED_CM_S: float = 850.0  # Unphysical apparent court y speed (cm/s)
JUMP_MAX_AIR_TIME_S: float = 0.85        # Safety cap on airborne duration (seconds)
JUMP_LAND_RATIO_TOL: float = 0.035       # Near baseline tolerance for landing
JUMP_DAMPING_FACTOR: float = 0.5         # Velocity damping while airborne
OCCLUDED_MAX_PREDICT_S: float = 1.0      # Max Kalman coasting time when occluded
HISTORY_BUFFER_LEN: int = 15             # Sliding buffer inside Airborne Gate

# Kalman 2D process / measurement noise (tuned for agile 30 FPS badminton + feet_mini_unet_v2)
KALMAN_PROCESS_NOISE_POS: float = 35.0
KALMAN_PROCESS_NOISE_VEL: float = 1800.0
KALMAN_MEASUREMENT_NOISE: float = 6.5


# ---------------------------------------------------------------------------
# 6. Training & Inference Defaults
# ---------------------------------------------------------------------------
DEFAULT_SAMPLE_FPS: float = 10.0
DEFAULT_EPOCHS: int = 120
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_LR: float = 1e-3
DEFAULT_WEIGHT_DECAY: float = 1e-4
DEFAULT_USE_AMP: bool = True

# ImageNet-free simple normalization to [0, 1] -> [-1, 1] (zero external priors)
IMG_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
IMG_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)


@dataclass
class TrackingConfig:
    """Runtime configuration bundle passed into pipeline modules."""

    court_w: int = COURT_W
    court_h: int = COURT_H
    net_y: float = NET_Y
    top_center: Tuple[float, float] = TOP_CENTER
    bot_center: Tuple[float, float] = BOT_CENTER

    player_input_w: int = PLAYER_INPUT_W
    player_input_h: int = PLAYER_INPUT_H
    player_base_ch: int = PLAYER_BASE_CH
    player_input_mode: Literal["5ch", "9ch", "3ch_single"] = PLAYER_INPUT_MODE
    player_mask_thresh: float = PLAYER_MASK_THRESH
    player_morph_open_kernel: Tuple[int, int] | None = PLAYER_MORPH_OPEN_KERNEL
    player_morph_kernel: Tuple[int, int] = PLAYER_MORPH_KERNEL
    player_min_contour_area: float = PLAYER_MIN_CONTOUR_AREA_PX
    player_min_aspect: float = PLAYER_MIN_ASPECT_H_OVER_W
    player_max_aspect: float = PLAYER_MAX_ASPECT_H_OVER_W
    player_use_bottom_band_foot: bool = PLAYER_USE_BOTTOM_BAND_FOOT
    player_bottom_band_ratio: float = PLAYER_BOTTOM_BAND_RATIO
    player_merge_guard_ratio: float = PLAYER_MERGE_GUARD_RATIO

    feet_input_h: int = FEET_INPUT_H
    feet_input_w: int = FEET_INPUT_W
    feet_base_ch: int = FEET_BASE_CH
    feet_crop_pad_ratio: float = FEET_CROP_PAD_RATIO
    feet_conf_thresh: float = FEET_CONF_THRESH
    feet_subpixel_win: int = FEET_SUBPIXEL_WIN

    sample_fps: float = DEFAULT_SAMPLE_FPS
    use_amp: bool = DEFAULT_USE_AMP
    max_player_speed_cm_s: float = MAX_PLAYER_SPEED_CM_S
    jump_up_thresh_ratio: float = JUMP_UP_THRESH_RATIO
    jump_vertical_speed_cm_s: float = JUMP_VERTICAL_SPEED_CM_S
    jump_max_air_time_s: float = JUMP_MAX_AIR_TIME_S
    jump_damping_factor: float = JUMP_DAMPING_FACTOR
    occluded_max_predict_s: float = OCCLUDED_MAX_PREDICT_S

    roi_bounds: Tuple[float, float, float, float] = field(
        default=(ROI_X_MIN, ROI_X_MAX, ROI_Y_MIN, ROI_Y_MAX)
    )
    net_zone_bounds: Tuple[float, float, float, float] = field(
        default=(NET_ZONE_Y_MIN, NET_ZONE_Y_MAX, NET_ZONE_X_MIN, NET_ZONE_X_MAX)
    )

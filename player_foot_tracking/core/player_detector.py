"""Multi-frame player segmentation and candidate BBox extraction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Literal, Optional, Tuple

import cv2
import numpy as np
import torch

from ..config import (
    PLAYER_BASE_CH,
    PLAYER_BOTTOM_BAND_RATIO,
    PLAYER_INPUT_H,
    PLAYER_INPUT_MODE,
    PLAYER_INPUT_W,
    PLAYER_MASK_THRESH,
    PLAYER_MIN_ASPECT_H_OVER_W,
    PLAYER_MIN_CONTOUR_AREA_PX,
    PLAYER_MAX_ASPECT_H_OVER_W,
    PLAYER_MORPH_KERNEL,
    PLAYER_MORPH_OPEN_KERNEL,
    PLAYER_USE_BOTTOM_BAND_FOOT,
    TrackingConfig,
)
from ..models import build_player_net
from ..training.dataset_player import build_player_input_tensor


@dataclass
class PlayerCandidate:
    """Single detected human candidate projected in original HD image coordinates."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in original HD frame
    score: float                     # Mean foreground mask probability inside contour
    area_px: float                   # Contour area in 384x224 mask coordinates
    foot_mid_img: Tuple[float, float]  # Bottom-center of bbox in HD coordinates


def mask_to_candidates(
    prob_mask: np.ndarray,
    orig_hw: Tuple[int, int],
    mask_thresh: float = PLAYER_MASK_THRESH,
    morph_open_kernel: Optional[Tuple[int, int]] = PLAYER_MORPH_OPEN_KERNEL,
    morph_kernel: Tuple[int, int] = PLAYER_MORPH_KERNEL,
    min_contour_area: float = PLAYER_MIN_CONTOUR_AREA_PX,
    min_aspect: float = PLAYER_MIN_ASPECT_H_OVER_W,
    max_aspect: float = PLAYER_MAX_ASPECT_H_OVER_W,
    use_bottom_band_foot: bool = PLAYER_USE_BOTTOM_BAND_FOOT,
    bottom_band_ratio: float = PLAYER_BOTTOM_BAND_RATIO,
) -> List[PlayerCandidate]:
    """Convert probability mask (H_net, W_net) to HD bounding-box candidates.

    Applies M4_combined post-processing by default:
    1. Higher threshold (0.70) to shrink bloated masks
    2. Morphological Opening ``(3, 3)`` to cut thin bridges between overlapping players
    3. Tighter vertical Closing ``(3, 7)`` to reconnect torso & legs without merging
    4. Bottom-band (20%) foot centroid to isolate the near-camera player's feet
    """
    orig_h, orig_w = orig_hw
    net_h, net_w = prob_mask.shape[:2]

    binary = (prob_mask > mask_thresh).astype(np.uint8) * 255
    if morph_open_kernel is not None:
        ko = cv2.getStructuringElement(cv2.MORPH_RECT, morph_open_kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, ko)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_kernel)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sx = orig_w / float(net_w)
    sy = orig_h / float(net_h)

    candidates: List[PlayerCandidate] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_contour_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w <= 0 or h <= 0:
            continue
        aspect = h / float(w)
        if aspect < min_aspect or aspect > max_aspect:
            continue

        # Compute mean mask confidence inside the contour ROI
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        shifted = cnt - np.array([[[x, y]]], dtype=cnt.dtype)
        cv2.drawContours(roi_mask, [shifted], -1, 1, thickness=-1)
        roi_probs = prob_mask[y : y + h, x : x + w]
        pixels = roi_probs[roi_mask > 0]
        score = float(pixels.mean()) if pixels.size > 0 else float(roi_probs.mean())

        # Scale bbox back to original HD resolution
        x1 = int(np.clip(round(x * sx), 0, orig_w - 1))
        y1 = int(np.clip(round(y * sy), 0, orig_h - 1))
        x2 = int(np.clip(round((x + w) * sx), x1 + 1, orig_w))
        y2 = int(np.clip(round((y + h) * sy), y1 + 1, orig_h))

        # Anchor foot on the bottom 20% band of foreground pixels (safer when players overlap)
        if use_bottom_band_foot:
            band_h = max(2, int(round(h * bottom_band_ratio)))
            band = closed[y + h - band_h : y + h, x : x + w]
            ys_b, xs_b = np.nonzero(band)
            if xs_b.size > 0:
                fx = (x + float(np.median(xs_b))) * sx
                fy = (y + (h - band_h) + float(np.percentile(ys_b, 85))) * sy
                foot_mid = (float(np.clip(fx, x1, x2)), float(np.clip(fy, y1, y2)))
            else:
                foot_mid = ((x1 + x2) * 0.5, float(y2))
        else:
            foot_mid = ((x1 + x2) * 0.5, float(y2))

        candidates.append(
            PlayerCandidate(
                bbox=(x1, y1, x2, y2),
                score=score,
                area_px=area,
                foot_mid_img=foot_mid,
            )
        )
    return candidates


class PlayerDetector:
    """Ring-buffer 3-frame detector wrapping ``player_net`` (TinyUNet)."""

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        weights_path: Optional[str] = None,
        device: Optional[str | torch.device] = None,
        config: Optional[TrackingConfig] = None,
    ) -> None:
        self.cfg = config or TrackingConfig()
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if model is None:
            self.model = build_player_net(
                input_mode=self.cfg.player_input_mode,
                base_ch=self.cfg.player_base_ch,
            )
        else:
            self.model = model

        if weights_path is not None:
            ckpt = torch.load(weights_path, map_location=self.device)
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            self.model.load_state_dict(state)

        self.model.to(self.device).eval()
        self._buffer: Deque[np.ndarray] = deque(maxlen=3)
        self._orig_hw: Optional[Tuple[int, int]] = None

    def reset(self) -> None:
        """Clear the 3-frame ring buffer (e.g. on scene cut)."""
        self._buffer.clear()
        self._orig_hw = None

    def push_frame(self, frame_bgr: np.ndarray) -> None:
        """Add a sampled BGR HD frame into the sliding 3-frame ring buffer."""
        self._orig_hw = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb, (self.cfg.player_input_w, self.cfg.player_input_h), interpolation=cv2.INTER_AREA
        )
        self._buffer.append(resized)

    def _get_triplet(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(self._buffer) == 0:
            raise RuntimeError("PlayerDetector buffer is empty. Call push_frame() first.")
        # Single-frame mode MUST always use the latest frame (no 1-frame lag!)
        if self.cfg.player_input_mode == "3ch_single":
            f = self._buffer[-1]
            return f, f, f
        if len(self._buffer) == 1:
            f = self._buffer[0]
            return f, f, f
        if len(self._buffer) == 2:
            return self._buffer[0], self._buffer[1], self._buffer[1]
        return self._buffer[0], self._buffer[1], self._buffer[2]

    @torch.no_grad()
    def predict_mask(self, triplet_rgb: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None) -> np.ndarray:
        """Run ``player_net`` and return probability mask ``(H_net, W_net)`` in [0, 1]."""
        prev_rgb, curr_rgb, next_rgb = triplet_rgb if triplet_rgb is not None else self._get_triplet()
        x_np = build_player_input_tensor(
            prev_rgb, curr_rgb, next_rgb, input_mode=self.cfg.player_input_mode
        )
        x = torch.from_numpy(x_np).unsqueeze(0).to(self.device)
        with torch.amp.autocast(
            device_type=self.device.type,
            enabled=self.cfg.use_amp and self.device.type == "cuda",
        ):
            logits = self.model(x)
        prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        return prob

    def detect(
        self, frame_bgr: Optional[np.ndarray] = None
    ) -> Tuple[List[PlayerCandidate], np.ndarray]:
        """Push optional frame, run mask inference, and return ``(candidates, prob_mask)``."""
        if frame_bgr is not None:
            self.push_frame(frame_bgr)
        assert self._orig_hw is not None, "Call push_frame() or pass frame_bgr."

        prob_mask = self.predict_mask()
        candidates = mask_to_candidates(
            prob_mask=prob_mask,
            orig_hw=self._orig_hw,
            mask_thresh=self.cfg.player_mask_thresh,
            morph_open_kernel=self.cfg.player_morph_open_kernel,
            morph_kernel=self.cfg.player_morph_kernel,
            min_contour_area=self.cfg.player_min_contour_area,
            min_aspect=self.cfg.player_min_aspect,
            max_aspect=self.cfg.player_max_aspect,
            use_bottom_band_foot=self.cfg.player_use_bottom_band_foot,
            bottom_band_ratio=self.cfg.player_bottom_band_ratio,
        )
        return candidates, prob_mask

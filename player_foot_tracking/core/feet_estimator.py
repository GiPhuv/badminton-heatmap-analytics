"""HD player crop + Letterbox + Mini U-Net 2-foot sub-pixel estimator."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from ..config import (
    FEET_BASE_CH,
    FEET_CONF_THRESH,
    FEET_CROP_PAD_RATIO,
    FEET_INPUT_H,
    FEET_INPUT_W,
    FEET_SUBPIXEL_WIN,
    IMG_MEAN,
    IMG_STD,
    TrackingConfig,
)
from ..models import build_feet_net


def letterbox_resize(
    img: np.ndarray,
    target_h: int = FEET_INPUT_H,
    target_w: int = FEET_INPUT_W,
    pad_value: int = 0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Resize ``img`` preserving aspect ratio with symmetric black padding.

    Returns ``(canvas, meta)`` where ``meta`` holds exact float transformation
    parameters required by :func:`inverse_letterbox`.
    """
    orig_h, orig_w = img.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Invalid image dimensions: {(orig_h, orig_w)}")

    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = cv2.resize(
        img,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    pad_left = pad_w * 0.5
    pad_top = pad_h * 0.5

    # Exact integer slice indices for placing the resized image on the canvas
    left_i = int(np.floor(pad_left))
    top_i = int(np.floor(pad_top))

    if img.ndim == 3:
        canvas = np.full((target_h, target_w, img.shape[2]), pad_value, dtype=img.dtype)
    else:
        canvas = np.full((target_h, target_w), pad_value, dtype=img.dtype)
    canvas[top_i : top_i + new_h, left_i : left_i + new_w] = resized

    # Use actual placed offsets and exact scale_x/scale_y so inverse is lossless (<1e-4 px)
    meta = {
        "scale": float(scale),
        "scale_x": new_w / float(orig_w),
        "scale_y": new_h / float(orig_h),
        "pad_left": float(left_i),
        "pad_top": float(top_i),
        "orig_w": float(orig_w),
        "orig_h": float(orig_h),
        "new_w": float(new_w),
        "new_h": float(new_h),
    }
    return canvas, meta


def inverse_letterbox(
    lx: float,
    ly: float,
    meta: Dict[str, float],
    offset_xy: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[float, float]:
    """Map letterboxed pixel ``(lx, ly)`` back to original crop / HD frame coords."""
    sx = meta.get("scale_x", meta["scale"])
    sy = meta.get("scale_y", meta["scale"])
    ox = (lx - meta["pad_left"]) / sx + offset_xy[0]
    oy = (ly - meta["pad_top"]) / sy + offset_xy[1]
    return float(ox), float(oy)


def extract_subpixel_peak(
    heatmap: np.ndarray,
    window: int = FEET_SUBPIXEL_WIN,
) -> Tuple[float, float, float]:
    """Extract sub-pixel ``(x, y, conf)`` using 5x5 Center-of-Mass around the peak."""
    h, w = heatmap.shape[:2]
    flat_idx = int(np.argmax(heatmap))
    py, px = divmod(flat_idx, w)
    conf = float(heatmap[py, px])

    half = window // 2
    x0 = max(0, px - half)
    x1 = min(w, px + half + 1)
    y0 = max(0, py - half)
    y1 = min(h, py + half + 1)

    patch = np.clip(heatmap[y0:y1, x0:x1], 0.0, None).astype(np.float64)
    total = float(patch.sum())
    if total <= 1e-12:
        return float(px), float(py), conf

    yy, xx = np.mgrid[y0:y1, x0:x1]
    fx = float((patch * xx).sum() / total)
    fy = float((patch * yy).sum() / total)
    return fx, fy, conf


def _crop_with_padding(
    frame_rgb: np.ndarray,
    bbox: Tuple[int, int, int, int],
    pad_ratio: float,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    img_h, img_w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    px = int(round(bw * pad_ratio))
    py = int(round(bh * pad_ratio))

    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(img_w, x2 + px)
    cy2 = min(img_h, y2 + py)
    return frame_rgb[cy1:cy2, cx1:cx2], (cx1, cy1)


def _normalize_crop_chw(rgb_u8: np.ndarray) -> np.ndarray:
    x = rgb_u8.astype(np.float32) / 255.0
    mean = np.array(IMG_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMG_STD, dtype=np.float32).reshape(1, 1, 3)
    return np.transpose((x - mean) / std, (2, 0, 1))


def resolve_ground_foot_point(
    left: Tuple[float, float, float],
    right: Tuple[float, float, float],
    bbox: Tuple[int, int, int, int],
    conf_thresh: float = FEET_CONF_THRESH,
) -> Tuple[Tuple[float, float], bool]:
    """Compute representative ground contact point ``(fx, fy)`` and ``is_occluded`` flag."""
    l_ok = left[2] >= conf_thresh
    r_ok = right[2] >= conf_thresh

    if l_ok and r_ok:
        return ((left[0] + right[0]) * 0.5, (left[1] + right[1]) * 0.5), False
    if l_ok:
        return (left[0], left[1]), False
    if r_ok:
        return (right[0], right[1]), False

    # Both feet occluded (e.g. behind net): fallback to bbox bottom center
    x1, _, x2, y2 = bbox
    return ((x1 + x2) * 0.5, float(y2)), True


class FeetEstimator:
    """Batched 2-foot keypoint estimator cropping directly from original HD frames."""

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
            self.model = build_feet_net(base_ch=self.cfg.feet_base_ch)
        else:
            self.model = model

        if weights_path is not None:
            ckpt = torch.load(weights_path, map_location=self.device)
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            self.model.load_state_dict(state)

        self.model.to(self.device).eval()

    @torch.no_grad()
    def estimate_batch(
        self,
        frame_bgr: np.ndarray,
        bboxes: Dict[str, Optional[Tuple[int, int, int, int]]],
    ) -> Dict[str, Optional[Dict]]:
        """Crop all valid bboxes from HD frame, run ``feet_net`` in one batch, map back.

        Returns a dict keyed by ``bboxes`` keys (e.g. ``"top"``, ``"bottom"``), each
        containing ``{"left": (x, y, c), "right": (x, y, c), "mid": (fx, fy), "is_occluded": bool}``
        or ``None`` if the player bbox was missing.
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        keys: List[str] = []
        tensors: List[np.ndarray] = []
        metas: List[Tuple[Dict[str, float], Tuple[int, int], Tuple[int, int, int, int]]] = []

        results: Dict[str, Optional[Dict]] = {k: None for k in bboxes}
        for key, bbox in bboxes.items():
            if bbox is None:
                continue
            crop, offset = _crop_with_padding(frame_rgb, bbox, self.cfg.feet_crop_pad_ratio)
            canvas, meta = letterbox_resize(
                crop, target_h=self.cfg.feet_input_h, target_w=self.cfg.feet_input_w
            )
            keys.append(key)
            tensors.append(_normalize_crop_chw(canvas))
            metas.append((meta, offset, bbox))

        if not keys:
            return results

        batch = torch.from_numpy(np.stack(tensors, axis=0)).to(self.device)
        with torch.amp.autocast(
            device_type=self.device.type,
            enabled=self.cfg.use_amp and self.device.type == "cuda",
        ):
            logits = self.model(batch)
        probs = torch.sigmoid(logits.float()).cpu().numpy()  # (N, 2, 128, 64)

        for i, key in enumerate(keys):
            meta, offset, bbox = metas[i]
            lx, ly, l_conf = extract_subpixel_peak(
                probs[i, 0], window=self.cfg.feet_subpixel_win
            )
            rx, ry, r_conf = extract_subpixel_peak(
                probs[i, 1], window=self.cfg.feet_subpixel_win
            )
            ox_l, oy_l = inverse_letterbox(lx, ly, meta, offset_xy=offset)
            ox_r, oy_r = inverse_letterbox(rx, ry, meta, offset_xy=offset)

            left_hd = (ox_l, oy_l, l_conf)
            right_hd = (ox_r, oy_r, r_conf)
            mid_hd, is_occluded = resolve_ground_foot_point(
                left_hd, right_hd, bbox, conf_thresh=self.cfg.feet_conf_thresh
            )

            results[key] = {
                "left": left_hd,
                "right": right_hd,
                "mid": mid_hd,
                "is_occluded": is_occluded,
            }
        return results

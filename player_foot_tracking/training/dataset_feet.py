"""Dataset for 2-foot keypoint heatmap estimation with Letterbox & L/R flip swap."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import (
    FEET_HEATMAP_SIGMA,
    FEET_INPUT_H,
    FEET_INPUT_W,
    IMG_MEAN,
    IMG_STD,
)
from ..core.feet_estimator import letterbox_resize


def generate_gaussian_heatmap(
    height: int,
    width: int,
    cx: float,
    cy: float,
    sigma: float = FEET_HEATMAP_SIGMA,
) -> np.ndarray:
    """Create a 2D Gaussian heatmap peaking at 1.0 at ``(cx, cy)``."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
    return np.exp(-dist_sq / (2.0 * sigma * sigma)).astype(np.float32)


def _normalize_crop(rgb_u8: np.ndarray) -> np.ndarray:
    x = rgb_u8.astype(np.float32) / 255.0
    mean = np.array(IMG_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMG_STD, dtype=np.float32).reshape(1, 1, 3)
    x = (x - mean) / std
    return np.transpose(x, (2, 0, 1)).astype(np.float32)


class FeetHeatmapDataset(Dataset):
    """Loads cropped player images and normalized [0, 1] left/right foot labels.

    Manifest JSON format (list of objects)::

        [
          {
            "image": "crops/0001.jpg",
            "left_foot": [0.35, 0.90],    // or null if occluded
            "right_foot": [0.62, 0.92]    // or null if occluded
          },
          ...
        ]

    On horizontal flip, **Channel 0 (left_foot) and Channel 1 (right_foot) are
    explicitly swapped** and coordinates transform as ``x -> 1.0 - x``.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: Optional[str | Path] = None,
        target_h: int = FEET_INPUT_H,
        target_w: int = FEET_INPUT_W,
        sigma: float = FEET_HEATMAP_SIGMA,
        augment: bool = True,
        cache_in_ram: bool = False,
        gray_prob: float = 0.3,
    ) -> None:
        self.gray_prob = gray_prob
        self.manifest_path = Path(manifest_path)
        self.root_dir = Path(root_dir) if root_dir is not None else self.manifest_path.parent
        self.target_h = target_h
        self.target_w = target_w
        self.sigma = sigma
        self.augment = augment
        self.cache_in_ram = cache_in_ram

        with self.manifest_path.open("r", encoding="utf-8") as f:
            self.samples: List[Dict] = json.load(f)

        self._cache: Dict[int, np.ndarray] = {}
        if self.cache_in_ram:
            for idx in range(len(self.samples)):
                self._cache[idx] = self._read_rgb(self.samples[idx]["image"])

    def __len__(self) -> int:
        return len(self.samples)

    def _read_rgb(self, rel_path: str) -> np.ndarray:
        path = self.root_dir / rel_path
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read crop image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.samples[idx]
        rgb = self._cache[idx].copy() if idx in self._cache else self._read_rgb(item["image"])
        orig_h, orig_w = rgb.shape[:2]

        left_pt = item.get("left_foot")
        right_pt = item.get("right_foot")

        # Horizontal flip BEFORE letterbox (or symmetrically after):
        # MUST swap Left <-> Right labels and mirror normalized x -> 1.0 - x.
        if self.augment and random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            new_left = [1.0 - right_pt[0], right_pt[1]] if right_pt is not None else None
            new_right = [1.0 - left_pt[0], left_pt[1]] if left_pt is not None else None
            left_pt, right_pt = new_left, new_right

        # Random grayscale (Roboflow pose data is gray; real video is color -> learn both)
        if self.augment and random.random() < self.gray_prob:
            g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            rgb = np.stack([g, g, g], axis=-1)

        # Brightness / contrast jitter
        if self.augment and random.random() < 0.7:
            alpha = random.uniform(0.8, 1.2)
            beta = random.uniform(-18.0, 18.0)
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        canvas, meta = letterbox_resize(rgb, target_h=self.target_h, target_w=self.target_w)
        scale = meta["scale"]
        pad_left = meta["pad_left"]
        pad_top = meta["pad_top"]

        heatmaps = np.zeros((2, self.target_h, self.target_w), dtype=np.float32)
        for ch, pt in enumerate((left_pt, right_pt)):
            if pt is None:
                continue
            # Convert normalized crop [0, 1] -> original crop px -> letterboxed px
            lx = pt[0] * orig_w * scale + pad_left
            ly = pt[1] * orig_h * scale + pad_top
            heatmaps[ch] = generate_gaussian_heatmap(
                self.target_h, self.target_w, lx, ly, sigma=self.sigma
            )

        x_tensor = torch.from_numpy(_normalize_crop(canvas))
        y_tensor = torch.from_numpy(heatmaps)
        return x_tensor, y_tensor

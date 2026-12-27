"""Dataset for 3-frame player segmentation with Sync Augmentation & Temporal Dropout."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import (
    IMG_MEAN,
    IMG_STD,
    PLAYER_INPUT_H,
    PLAYER_INPUT_MODE,
    PLAYER_INPUT_W,
    PLAYER_TEMPORAL_DROPOUT_P,
)


def _normalize_rgb(img_rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (H, W, 3) to normalized float32 CHW."""
    x = img_rgb_u8.astype(np.float32) / 255.0
    mean = np.array(IMG_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMG_STD, dtype=np.float32).reshape(1, 1, 3)
    x = (x - mean) / std
    return np.transpose(x, (2, 0, 1))


def build_player_input_tensor(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    next_rgb: np.ndarray,
    input_mode: Literal["5ch", "9ch", "3ch_single"] = PLAYER_INPUT_MODE,
) -> np.ndarray:
    """Assemble multi-frame input tensor (C, H, W) from uint8 RGB frames.

    - ``5ch`` (default): ``RGB(t) + |gray(t) - gray(t-dt)| + |gray(t+dt) - gray(t)|``
    - ``9ch``: ``RGB(t-dt) + RGB(t) + RGB(t+dt)``
    - ``3ch_single``: ``RGB(t)`` only (for ablation study)
    """
    curr_n = _normalize_rgb(curr_rgb)
    if input_mode == "3ch_single":
        return curr_n.astype(np.float32)
    if input_mode == "9ch":
        prev_n = _normalize_rgb(prev_rgb)
        next_n = _normalize_rgb(next_rgb)
        return np.concatenate([prev_n, curr_n, next_n], axis=0).astype(np.float32)
    if input_mode == "5ch":
        g_prev = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        g_curr = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        g_next = cv2.cvtColor(next_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        diff_prev = np.abs(g_curr - g_prev)[None, :, :]
        diff_next = np.abs(g_next - g_curr)[None, :, :]
        return np.concatenate([curr_n, diff_prev, diff_next], axis=0).astype(np.float32)
    raise ValueError(f"Unknown input_mode={input_mode!r}")


class PlayerTripletDataset(Dataset):
    """Loads ``(frame_prev, frame_curr, frame_next, mask_curr)`` samples.

    Manifest JSON format (list of objects)::

        [
          {
            "prev": "frames/0001.jpg",
            "curr": "frames/0002.jpg",
            "next": "frames/0003.jpg",
            "mask": "masks/0002.png"
          },
          ...
        ]

    Paths inside the manifest are resolved relative to ``root_dir``.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        root_dir: Optional[str | Path] = None,
        input_w: int = PLAYER_INPUT_W,
        input_h: int = PLAYER_INPUT_H,
        input_mode: Literal["5ch", "9ch", "3ch_single"] = PLAYER_INPUT_MODE,
        augment: bool = True,
        temporal_dropout_p: float = PLAYER_TEMPORAL_DROPOUT_P,
        cache_in_ram: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root_dir = Path(root_dir) if root_dir is not None else self.manifest_path.parent
        self.input_w = input_w
        self.input_h = input_h
        self.input_mode = input_mode
        self.augment = augment
        self.temporal_dropout_p = temporal_dropout_p
        self.cache_in_ram = cache_in_ram

        with self.manifest_path.open("r", encoding="utf-8") as f:
            self.samples: List[Dict[str, str]] = json.load(f)

        self._cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        if self.cache_in_ram:
            for idx in range(len(self.samples)):
                self._cache[idx] = self._load_raw(idx)

    def __len__(self) -> int:
        return len(self.samples)

    def _read_rgb_resized(self, rel_path: str) -> np.ndarray:
        path = self.root_dir / rel_path
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return cv2.resize(rgb, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)

    def _read_mask_resized(self, rel_path: str) -> np.ndarray:
        path = self.root_dir / rel_path
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot read mask: {path}")
        mask = cv2.resize(mask, (self.input_w, self.input_h), interpolation=cv2.INTER_NEAREST)
        return (mask > 127).astype(np.float32)

    def _load_raw(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        item = self.samples[idx]
        prev_rgb = self._read_rgb_resized(item["prev"])
        curr_rgb = self._read_rgb_resized(item["curr"])
        next_rgb = self._read_rgb_resized(item["next"])
        mask = self._read_mask_resized(item["mask"])
        return prev_rgb, curr_rgb, next_rgb, mask

    def _apply_sync_aug(
        self,
        prev_rgb: np.ndarray,
        curr_rgb: np.ndarray,
        next_rgb: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # 1. Synchronized Horizontal Flip
        if random.random() < 0.5:
            prev_rgb = np.ascontiguousarray(prev_rgb[:, ::-1, :])
            curr_rgb = np.ascontiguousarray(curr_rgb[:, ::-1, :])
            next_rgb = np.ascontiguousarray(next_rgb[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])

        # 2. Synchronized Mild Rotation (±5 deg)
        if random.random() < 0.5:
            angle = random.uniform(-5.0, 5.0)
            center = (self.input_w * 0.5, self.input_h * 0.5)
            mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            prev_rgb = cv2.warpAffine(
                prev_rgb, mat, (self.input_w, self.input_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            curr_rgb = cv2.warpAffine(
                curr_rgb, mat, (self.input_w, self.input_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            next_rgb = cv2.warpAffine(
                next_rgb, mat, (self.input_w, self.input_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            mask = cv2.warpAffine(
                mask, mat, (self.input_w, self.input_h), flags=cv2.INTER_NEAREST, borderValue=0.0
            )

        # 3. Synchronized Brightness / Contrast Jitter
        if random.random() < 0.7:
            alpha = random.uniform(0.8, 1.2)
            beta = random.uniform(-20.0, 20.0)
            prev_rgb = np.clip(prev_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            curr_rgb = np.clip(curr_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            next_rgb = np.clip(next_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return prev_rgb, curr_rgb, next_rgb, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx in self._cache:
            prev_rgb, curr_rgb, next_rgb, mask = (arr.copy() for arr in self._cache[idx])
        else:
            prev_rgb, curr_rgb, next_rgb, mask = self._load_raw(idx)

        if self.augment:
            prev_rgb, curr_rgb, next_rgb, mask = self._apply_sync_aug(
                prev_rgb, curr_rgb, next_rgb, mask
            )
            # Temporal Dropout: force network to detect stationary players (e.g. serving)
            if self.temporal_dropout_p > 0.0 and random.random() < self.temporal_dropout_p:
                prev_rgb = curr_rgb
                next_rgb = curr_rgb

        x_np = build_player_input_tensor(prev_rgb, curr_rgb, next_rgb, input_mode=self.input_mode)
        x_tensor = torch.from_numpy(x_np)
        y_tensor = torch.from_numpy(mask[None, :, :].astype(np.float32))
        return x_tensor, y_tensor

"""Universal Adapter / Wrapper layer accepting ANY 3A detector output.

Normalizes heterogeneous detector outputs — BBox, binary/prob Mask, or direct
foot keypoints — into a single clean ``Detection`` dataclass:
    Detection(bbox=(x1,y1,x2,y2), foot_point=(fx,fy), score=0.95, source="bbox")

Ready-to-use adapters included:
- ``MobileNetSSDAdapter`` (team's chosen primary model, 67 FPS / 71.7% mAP@0.5 / 13.4 cm)
- ``FCOSAdapter``         (FCOS ResNet50-FPN, weights_backbone=None)
- ``TinyUNetAdapter``     (100% from-scratch TinyUNet segmentation + M4_combined)
- ``CallableAdapter``     (wraps any custom function returning dicts / masks / points)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import cv2
import numpy as np
import torch
from torchvision.models.detection import fcos_resnet50_fpn, ssdlite320_mobilenet_v3_large
from torchvision.transforms import functional as TF

from ..config import TrackingConfig
from .player_detector import PlayerDetector, mask_to_candidates


@dataclass
class Detection:
    """Unified detection format consumed by SingleHalfCourtTracker."""

    bbox: Optional[Tuple[float, float, float, float]]  # (x1, y1, x2, y2) in px, or None if foot-only
    foot_point: Tuple[float, float]                    # (fx, fy) in px
    score: float = 1.0
    source: str = "bbox"                               # "bbox" | "mask" | "foot"


class DetectorAdapter(Protocol):
    """Any detector adapter only needs ``predict(frame_bgr) -> List[Detection | dict]``."""

    def predict(self, frame_bgr: np.ndarray) -> List[Any]:
        ...


def normalize_detections(
    raw_outputs: List[Any],
    orig_hw: Tuple[int, int],
) -> List[Detection]:
    """Convert raw BBox / Mask / foot-point outputs from ANY 3A model into ``List[Detection]``.

    Accepted dict keys per item:
    - ``foot_point`` / ``foot``: ``(fx, fy)`` directly (highest priority!)
    - ``bbox``: ``[x1, y1, x2, y2]`` (fallback foot = bottom-center ``((x1+x2)/2, y2)``)
    - ``mask``: 2D numpy probability/binary mask (converted via ``mask_to_candidates``)
    - ``score`` / ``conf``: confidence float in ``[0, 1]``
    """
    out: List[Detection] = []
    for item in raw_outputs:
        if isinstance(item, Detection):
            out.append(item)
            continue
        if not isinstance(item, dict):
            continue

        score = float(item.get("score", item.get("conf", 1.0)))

        # Case 1: Segmentation mask output
        if "mask" in item and item["mask"] is not None:
            mask_arr = np.asarray(item["mask"], dtype=np.float32)
            for c in mask_to_candidates(mask_arr, orig_hw):
                out.append(
                    Detection(
                        bbox=tuple(float(v) for v in c.bbox),
                        foot_point=(float(c.foot_mid_img[0]), float(c.foot_mid_img[1])),
                        score=float(c.score),
                        source="mask",
                    )
                )
            continue

        bbox_raw = item.get("bbox")
        bbox = tuple(float(v) for v in bbox_raw[:4]) if bbox_raw is not None else None

        # Case 2: Explicit foot keypoint output
        foot_raw = item.get("foot_point", item.get("foot"))
        if foot_raw is not None:
            fx, fy = float(foot_raw[0]), float(foot_raw[1])
            src = "foot" if bbox is None else "bbox+foot"
            out.append(Detection(bbox=bbox, foot_point=(fx, fy), score=score, source=src))
            continue

        # Case 3: BBox-only output -> bottom-center anchor
        if bbox is not None:
            x1, _, x2, y2 = bbox
            out.append(Detection(bbox=bbox, foot_point=((x1 + x2) * 0.5, y2), score=score, source="bbox"))

    return out


class CallableAdapter:
    """Wrap any plain Python function ``fn(frame_bgr) -> list`` as a DetectorAdapter."""

    def __init__(self, fn: Callable[[np.ndarray], List[Any]]) -> None:
        self._fn = fn

    def predict(self, frame_bgr: np.ndarray) -> List[Detection]:
        return normalize_detections(self._fn(frame_bgr), frame_bgr.shape[:2])


class MobileNetSSDAdapter:
    """Primary team detector: SSDLite320-MobileNetV3-Large loaded from ``.pth``."""

    def __init__(
        self,
        weights_path: str | Path,
        score_thresh: float = 0.40,
        player_class_id: int = 2,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.score_thresh = score_thresh
        self.player_class_id = player_class_id

        sd = torch.load(str(weights_path), map_location="cpu")
        # Infer num_classes directly from classification head (6 anchors * num_classes)
        cls_key = "head.classification_head.module_list.0.1.weight"
        num_classes = (sd[cls_key].shape[0] // 6) if cls_key in sd else 3

        self.model = ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone=None, num_classes=num_classes
        )
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> List[Detection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = TF.to_tensor(rgb).to(self.device)
        out = self.model([tensor])[0]

        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        labels = out["labels"].cpu().numpy()
        dets: List[Detection] = []
        for box, sc, lbl in zip(boxes, scores, labels):
            if self.player_class_id is not None and int(lbl) != self.player_class_id:
                continue
            sc_f = float(sc)
            if sc_f < self.score_thresh:
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            dets.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    foot_point=((x1 + x2) * 0.5, y2),
                    score=sc_f,
                    source="bbox",
                )
            )
        return dets


class FCOSAdapter:
    """FCOS ResNet50-FPN adapter (explicitly sets weights_backbone=None)."""

    def __init__(
        self,
        weights_path: str | Path,
        score_thresh: float = 0.35,
        player_class_id: int = 1,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.score_thresh = score_thresh
        self.player_class_id = player_class_id
        self.model = fcos_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            num_classes=2,
            min_size=480,
            max_size=800,
        )
        sd = torch.load(str(weights_path), map_location=self.device)
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> List[Detection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = TF.to_tensor(rgb).to(self.device)
        out = self.model([tensor])[0]

        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        labels = out["labels"].cpu().numpy()
        dets: List[Detection] = []
        for box, sc, lbl in zip(boxes, scores, labels):
            if self.player_class_id is not None and int(lbl) != self.player_class_id:
                continue
            sc_f = float(sc)
            if sc_f < self.score_thresh:
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            dets.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    foot_point=((x1 + x2) * 0.5, y2),
                    score=sc_f,
                    source="bbox",
                )
            )
        return dets


class TinyUNetAdapter:
    """100% Train From Scratch TinyUNet segmentation adapter (outputs mask->bbox+foot)."""

    def __init__(
        self,
        weights_path: str | Path,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt = torch.load(str(weights_path), map_location=self.device)
        cfg = TrackingConfig(
            player_input_mode=ckpt.get("player_mode", "3ch_single") if isinstance(ckpt, dict) else "3ch_single",
            player_base_ch=ckpt.get("base_ch", 16) if isinstance(ckpt, dict) else 16,
        )
        self.detector = PlayerDetector(weights_path=str(weights_path), device=self.device, config=cfg)

    def predict(self, frame_bgr: np.ndarray) -> List[Detection]:
        cands, _ = self.detector.detect(frame_bgr)
        return [
            Detection(
                bbox=tuple(float(v) for v in c.bbox),
                foot_point=(float(c.foot_mid_img[0]), float(c.foot_mid_img[1])),
                score=float(c.score),
                source="mask",
            )
            for c in cands
        ]

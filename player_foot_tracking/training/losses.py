"""Loss functions for player segmentation and foot keypoint heatmaps."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FEET_POS_THRESH, FEET_POS_WEIGHT


class DiceLoss(nn.Module):
    """Soft Dice loss operating on raw logits (safe with FP16)."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        targets_f = targets.float()
        dims = (1, 2, 3)
        intersection = (probs * targets_f).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class BCEDiceLoss(nn.Module):
    """Combined 0.5 * BCEWithLogitsLoss + 0.5 * DiceLoss for player masks."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.to(dtype=logits.dtype)
        return self.bce_weight * self.bce(logits, targets_f) + self.dice_weight * self.dice(
            logits, targets_f
        )


class WeightedHeatmapMSELoss(nn.Module):
    """Weighted MSE loss for sparse Gaussian foot heatmaps.

    Applies ``pos_weight`` to pixels where the ground-truth heatmap exceeds
    ``pos_thresh`` so the network does not collapse to predicting all zeros.
    """

    def __init__(
        self,
        pos_weight: float = FEET_POS_WEIGHT,
        pos_thresh: float = FEET_POS_THRESH,
        apply_sigmoid: bool = True,
    ) -> None:
        super().__init__()
        self.pos_weight = pos_weight
        self.pos_thresh = pos_thresh
        self.apply_sigmoid = apply_sigmoid

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        preds = torch.sigmoid(logits.float()) if self.apply_sigmoid else logits.float()
        gt = targets.float()
        weights = torch.where(
            gt > self.pos_thresh,
            torch.full_like(gt, self.pos_weight),
            torch.ones_like(gt),
        )
        sq_err = (preds - gt) ** 2
        return (weights * sq_err).mean()


class FocalHeatmapLoss(nn.Module):
    """CornerNet / CenterNet-style penalty-reduced focal loss for heatmaps."""

    def __init__(self, alpha: float = 2.0, beta: float = 4.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        preds = torch.clamp(torch.sigmoid(logits.float()), min=1e-4, max=1.0 - 1e-4)
        gt = targets.float()

        pos_mask = gt.eq(1.0).float()
        neg_mask = gt.lt(1.0).float()

        pos_loss = -torch.log(preds) * ((1.0 - preds) ** self.alpha) * pos_mask
        neg_loss = (
            -torch.log(1.0 - preds)
            * (preds ** self.alpha)
            * ((1.0 - gt) ** self.beta)
            * neg_mask
        )

        num_pos = pos_mask.sum()
        if num_pos == 0:
            return neg_loss.mean()
        return (pos_loss.sum() + neg_loss.sum()) / num_pos


def compute_mask_dice_iou(
    logits: torch.Tensor,
    targets: torch.Tensor,
    thresh: float = 0.5,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Return batch mean (dice, iou) metrics for binary segmentation."""
    probs = torch.sigmoid(logits.detach().float())
    preds = (probs >= thresh).float()
    gt = (targets.detach().float() >= thresh).float()

    inter = (preds * gt).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3)) - inter
    dice = ((2.0 * inter + eps) / (preds.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3)) + eps)).mean()
    iou = ((inter + eps) / (union + eps)).mean()
    return float(dice.item()), float(iou.item())

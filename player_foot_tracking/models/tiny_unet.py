"""Lightweight TinyUNet architecture trained 100% from scratch.

No pre-trained weights are ever loaded. All Conv2d layers use Kaiming Normal
initialization paired with BatchNorm2d.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import (
    FEET_BASE_CH,
    PLAYER_BASE_CH,
    PLAYER_INPUT_MODE,
    PLAYER_MODE_TO_CHANNELS,
)


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        padding = dilation
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=3,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_ch,
                out_ch,
                kernel_size=3,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Bilinear upsampling + 1x1 channel reduction + skip concat + DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up_reduce = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up_reduce(x)
        # Guard against odd spatial sizes after pooling
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TinyUNet(nn.Module):
    """Unified 4-stage Encoder-Decoder Tiny U-Net (Train From Scratch).

    With ``base_ch=16``, channels progress 16 -> 32 -> 64 -> 128 (~0.5–1.5M params).
    Returns **raw logits** (no Sigmoid inside ``forward``) for numerical stability
    under ``BCEWithLogitsLoss`` and mixed-precision FP16 training.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_ch: int = 16,
        use_dilated_bottleneck: bool = True,
    ) -> None:
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4
        c4 = base_ch * 8

        # 4-stage Encoder
        self.enc1 = DoubleConv(in_channels, c1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(c1, c2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = DoubleConv(c2, c3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4 = DoubleConv(c3, c4)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck with dilated convolutions to widen receptive field cheaply
        dilation = 2 if use_dilated_bottleneck else 1
        self.bottleneck = DoubleConv(c4, c4, dilation=dilation)

        # 4-stage Decoder with Skip Connections
        self.dec4 = UpBlock(c4, c4, c3)
        self.dec3 = UpBlock(c3, c3, c2)
        self.dec2 = UpBlock(c2, c2, c1)
        self.dec1 = UpBlock(c1, c1, c1)

        # Raw logits head
        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Apply Kaiming Normal initialization (strictly from scratch)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        p1 = self.pool1(s1)

        s2 = self.enc2(p1)
        p2 = self.pool2(s2)

        s3 = self.enc3(p2)
        p3 = self.pool3(s3)

        s4 = self.enc4(p3)
        p4 = self.pool4(s4)

        b = self.bottleneck(p4)

        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        return self.head(d1)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count total (or trainable) scalar parameters in a model."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def build_player_net(
    input_mode: str = PLAYER_INPUT_MODE,
    base_ch: int = PLAYER_BASE_CH,
    use_dilated_bottleneck: bool = True,
) -> TinyUNet:
    """Factory for ``player_net`` (default 5ch -> 1ch binary mask logits)."""
    if input_mode not in PLAYER_MODE_TO_CHANNELS:
        raise ValueError(
            f"Unsupported player input_mode={input_mode!r}. "
            f"Choose from {tuple(PLAYER_MODE_TO_CHANNELS)}."
        )
    in_ch = PLAYER_MODE_TO_CHANNELS[input_mode]
    return TinyUNet(
        in_channels=in_ch,
        out_channels=1,
        base_ch=base_ch,
        use_dilated_bottleneck=use_dilated_bottleneck,
    )


def build_feet_net(
    base_ch: int = FEET_BASE_CH,
    use_dilated_bottleneck: bool = True,
) -> TinyUNet:
    """Factory for ``feet_net`` (3ch RGB crop -> 2ch [left, right] foot logits)."""
    return TinyUNet(
        in_channels=3,
        out_channels=2,
        base_ch=base_ch,
        use_dilated_bottleneck=use_dilated_bottleneck,
    )

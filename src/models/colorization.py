"""ConvNeXt-Tiny U-Net colorization model with a high-resolution L skip stem."""
from __future__ import annotations

import torch
from torch import nn


def _group_count(channels: int, max_groups: int = 16) -> int:
    """Pick the largest GroupNorm group count <= max_groups that divides channels."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _conv_gn_gelu(
    in_channels: int, out_channels: int, *, stride: int = 1
) -> nn.Sequential:
    """Standard 3x3 Conv -> GroupNorm -> GELU block used across stem and decoder."""
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,  # GroupNorm right after Conv has its own shift (bias), so conv bias is redundant
        ),
        nn.GroupNorm(_group_count(out_channels), out_channels),
        nn.GELU(),
    )


class HighResLStem(nn.Module):
    """Extract fine spatial edges from raw grayscale L_norm before ConvNeXt's stride-4 stem.

    Input:  l_norm [B, 1, H, W] in [0, 1]
    Output: (l_full [B, 32, H, W], l_half [B, 64, H/2, W/2])
    """

    def __init__(
        self, in_channels: int = 1, full_channels: int = 32, half_channels: int = 64
    ) -> None:
        super().__init__()
        self.full_conv = _conv_gn_gelu(in_channels, full_channels, stride=1)
        self.half_conv = _conv_gn_gelu(full_channels, half_channels, stride=2)

    def forward(self, l_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        l_full = self.full_conv(l_norm)   # [B, 32, 224, 224] — sharpest beak/feather outlines
        l_half = self.half_conv(l_full)   # [B, 64, 112, 112] — stride=2 halves H & W
        return l_full, l_half

"""ConvNeXt-Tiny U-Net colorization model with a high-resolution L skip stem."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

# From src/data/colorization.py: converts [L*, a*, b*] back to viewable [0, 1] RGB images
from src.data.colorization import lab_to_rgb

# From src/models/backbone.py (Ahmed): wraps tiny.pt (or dummy ConvNeXt-Tiny) and returns s1..s4
from src.models.backbone import ConvNeXtBackbone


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


class DecoderBlock(nn.Module):
    """One U-Net upsampling stage: 2x zoom up -> glue skip features -> refine."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        # Smooth 2x resize followed by 3x3 conv (avoids transposed-conv checkerboards)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _conv_gn_gelu(in_channels, out_channels),
        )
        # After concatenating skip, channel count is (out_channels + skip_channels)
        self.fuse = nn.Sequential(
            _conv_gn_gelu(out_channels + skip_channels, out_channels),
            _conv_gn_gelu(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        merged = torch.cat((x, skip), dim=1)
        return self.fuse(merged)


class ConvNeXtColorizer(nn.Module):
    """Main Task 2 U-Net model: ConvNeXt-Tiny encoder + High-Res L skip + 5-stage decoder."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        load_weights: bool = True,
        freeze_backbone: bool = True,
        device: str | torch.device = "cpu",
        expected_sha256: str | None = None,
    ) -> None:
        super().__init__()

        # Called from src/models/backbone.py: loads tiny.pt (or dummy weights if load_weights=False)
        self.backbone = ConvNeXtBackbone(
            checkpoint_path=checkpoint_path,
            load_weights=load_weights,
            freeze=freeze_backbone,
            device=device,
            expected_sha256=expected_sha256,
        )
        dims = self.backbone.feature_dims  # {"s1": 96, "s2": 192, "s3": 384, "s4": 768}

        self.l_stem = HighResLStem(in_channels=1, full_channels=32, half_channels=64)

        # 5 upsampling stages walking back up: 7 -> 14 -> 28 -> 56 -> 112 -> 224
        self.dec4 = DecoderBlock(dims["s4"], dims["s3"], dims["s3"])  # 7->14, skip s3 (384ch)
        self.dec3 = DecoderBlock(dims["s3"], dims["s2"], dims["s2"])  # 14->28, skip s2 (192ch)
        self.dec2 = DecoderBlock(dims["s2"], dims["s1"], dims["s1"])  # 28->56, skip s1 (96ch)
        self.dec1 = DecoderBlock(dims["s1"], 64, 64)                  # 56->112, skip l_half (64ch)
        self.dec0 = DecoderBlock(64, 32, 32)                          # 112->224, skip l_full (32ch)

        # Final 1x1 conv turns 32 features into 2 color channels (a, b) in (-1, 1)
        self.head = nn.Sequential(
            nn.Conv2d(32, 2, kernel_size=1),
            nn.Tanh(),
        )

    def unfreeze_encoder_stages(self, stage_indices: Sequence[int] = (6, 7)) -> None:
        """Unfreeze upper ConvNeXt stages (e.g. (6, 7)) for partial fine-tuning."""
        # Called from src/models/backbone.py: sets requires_grad=True on chosen stages
        self.backbone.unfreeze_stages(stage_indices)

    def encoder_parameters(self):
        """Return trainable encoder parameters (used to give encoder a smaller LR)."""
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def decoder_parameters(self):
        """Return trainable stem + decoder + head parameters."""
        modules = (self.l_stem, self.dec4, self.dec3, self.dec2, self.dec1, self.dec0, self.head)
        return [p for m in modules for p in m.parameters() if p.requires_grad]

    def forward(
        self, encoder_input: torch.Tensor, l_norm: torch.Tensor
    ) -> torch.Tensor:
        """Predict scaled (a*, b*) / 128 in (-1, 1) with shape [B, 2, H, W]."""
        # Called from src/models/backbone.py: extracts multi-scale s1..s4 feature maps
        feats = self.backbone.forward_multiscale(encoder_input)
        l_full, l_half = self.l_stem(l_norm)

        x = self.dec4(feats["s4"], feats["s3"])  # [B, 384, 14, 14]
        x = self.dec3(x, feats["s2"])            # [B, 192, 28, 28]
        x = self.dec2(x, feats["s1"])            # [B, 96, 56, 56]
        x = self.dec1(x, l_half)                 # [B, 64, 112, 112]
        x = self.dec0(x, l_full)                 # [B, 32, 224, 224]
        return self.head(x)                      # [B, 2, 224, 224]

    @torch.inference_mode()
    def predict_rgb(
        self, encoder_input: torch.Tensor, l_norm: torch.Tensor
    ) -> torch.Tensor:
        """Run forward() and combine input L with predicted (a, b) into RGB [0, 1]."""
        ab_pred = self.forward(encoder_input, l_norm)
        lab = torch.cat((l_norm * 100.0, ab_pred * 128.0), dim=1)
        # Called from src/data/colorization.py: converts [L, a, b] -> [0, 1] RGB
        return lab_to_rgb(lab)



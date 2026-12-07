"""Training config, masked Lab loss, and AMP training loop for colorization."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

_LOSS_TYPES = ("l1", "mse")


@dataclass(frozen=True)
class ColorizationTrainConfig:
    """Validated training settings for Task 2 colorization."""

    epochs: int = 25
    decoder_lr: float = 3e-4
    encoder_lr: float = 2e-5
    weight_decay: float = 1e-4
    loss_type: str = "l1"                  # "l1" or "mse" (for Task 2 ablation)
    content_weight: float = 0.90           # 90% real photo pixels, 10% white padding
    unfreeze_stages: tuple[int, ...] = ()  # () = frozen tiny.pt; (6, 7) = partial fine-tune
    amp: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("epochs must be an integer >= 1")
        for name, val in (("decoder_lr", self.decoder_lr), ("encoder_lr", self.encoder_lr)):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0
            ):
                raise ValueError(f"{name} must be a finite number > 0")
        if self.loss_type not in _LOSS_TYPES:
            raise ValueError(f"loss_type must be one of {_LOSS_TYPES}")
        if not 0.0 <= self.content_weight <= 1.0:
            raise ValueError("content_weight must be in [0, 1]")


def masked_color_loss(
    ab_pred: torch.Tensor,
    ab_target: torch.Tensor,
    content_mask: torch.Tensor,
    *,
    loss_type: str = "l1",
    content_weight: float = 0.90,
) -> torch.Tensor:
    """Compute content-weighted L1 or MSE loss over (a, b) channels.

    Weights real image pixels (content_mask == 1) at ``content_weight`` (default 0.90)
    and white letterbox padding (content_mask == 0) at ``1 - content_weight`` (0.10).
    """
    if loss_type not in _LOSS_TYPES:
        raise ValueError(f"loss_type must be one of {_LOSS_TYPES}")
    if ab_pred.shape != ab_target.shape:
        raise ValueError("ab_pred and ab_target must have identical shape [B, 2, H, W]")

    # 1. Per-pixel, per-channel error (reduction="none" keeps [B, 2, H, W] so we can mask pixels)
    if loss_type == "l1":
        pixel_err = F.l1_loss(ab_pred, ab_target, reduction="none")
    else:
        pixel_err = F.mse_loss(ab_pred, ab_target, reduction="none")

    # 2. Expand mask from [B, 1, H, W] -> [B, 2, H, W] to cover both a and b channels
    mask = content_mask.to(dtype=pixel_err.dtype).expand_as(pixel_err)
    pad_mask = 1.0 - mask

    # 3. Average error inside real photo vs. average error on white padding
    content_count = mask.sum().clamp(min=1.0)
    content_loss = (pixel_err * mask).sum() / content_count

    pad_total = pad_mask.sum()
    if pad_total > 0:
        pad_loss = (pixel_err * pad_mask).sum() / pad_total
        return content_weight * content_loss + (1.0 - content_weight) * pad_loss
    return content_loss

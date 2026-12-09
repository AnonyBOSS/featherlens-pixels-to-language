"""Training config, masked Lab loss, and AMP training loop for colorization."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# From src/data/colorization.py: moves/converts cached or precomputed batches on device
from src.data.colorization import prepare_colorization_batch

# From src/models/colorization.py: the ConvNeXt-Tiny U-Net model
from src.models.colorization import ConvNeXtColorizer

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
    flip_prob: float = 0.5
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


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_colorization_optimizer(
    model: ConvNeXtColorizer, config: ColorizationTrainConfig
) -> torch.optim.AdamW:
    """Create AdamW with separate learning rates for decoder and unfrozen encoder."""
    # Called from src/models/colorization.py: separates decoder vs. unfrozen encoder weights
    param_groups = [
        {"params": model.decoder_parameters(), "lr": config.decoder_lr},
    ]
    encoder_params = model.encoder_parameters()
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": config.encoder_lr})
    return torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)


def run_colorization_epoch(
    model: ConvNeXtColorizer,
    loader: DataLoader,
    config: ColorizationTrainConfig,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Run one full train (optimizer != None) or validation (optimizer is None) epoch."""
    training = optimizer is not None
    use_amp = config.amp and device.type == "cuda"
    model.train(training)

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):
        for batch in loader:
            ready = prepare_colorization_batch(
                batch, device=device, training=training, flip_prob=config.flip_prob
            )
            encoder_input = ready["encoder_input"]
            l_norm = ready["l_norm"]
            ab_target = ready["ab_target"]
            content_mask = ready["content_mask"]

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                ab_pred = model(encoder_input, l_norm)
                loss = masked_color_loss(
                    ab_pred,
                    ab_target,
                    content_mask,
                    loss_type=config.loss_type,
                    content_weight=config.content_weight,
                )

            if training:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = encoder_input.shape[0]
            total_loss += float(loss.detach().item()) * batch_size
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("DataLoader produced zero samples")
    return total_loss / total_samples


def _log_to_mlflow(
    run_dir: Path, config: ColorizationTrainConfig, history: list[dict[str, float]]
) -> None:
    """Log params and per-epoch losses to local MLflow (featherlens-t2-color)."""
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow

    mlflow.set_tracking_uri((run_dir.resolve() / "mlruns").as_uri())
    mlflow.set_experiment("featherlens-t2-color")
    with mlflow.start_run():
        mlflow.log_params({k: str(v) for k, v in asdict(config).items()})
        for row in history:
            epoch = int(row["epoch"])
            mlflow.log_metrics(
                {"train_loss": row["train_loss"], "val_loss": row["val_loss"]},
                step=epoch,
            )


def train_colorization(
    model: ConvNeXtColorizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: ColorizationTrainConfig,
    *,
    run_dir: str | Path,
    device: str | torch.device = "cpu",
    log_mlflow: bool = False,
) -> dict[str, object]:
    """Train ConvNeXtColorizer, save best.pt / last.pt / history.json, and return summary."""
    _set_seed(config.seed)
    target_device = torch.device(device)
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Called from src/models/colorization.py: unfreezes selected backbone blocks if requested
    if config.unfreeze_stages:
        model.unfreeze_encoder_stages(config.unfreeze_stages)
    model.to(target_device)

    optimizer = build_colorization_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    use_amp = config.amp and target_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        train_loss = run_colorization_epoch(
            model, train_loader, config, device=target_device, optimizer=optimizer, scaler=scaler
        )
        val_loss = run_colorization_epoch(
            model, val_loader, config, device=target_device
        )
        scheduler.step()

        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        print(
            f"Epoch {epoch}/{config.epochs} - train_loss={train_loss:.4f} val_loss={val_loss:.4f}",
            flush=True,
        )

        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": min(best_val_loss, val_loss),
        }
        torch.save(payload, out_dir / "last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(payload, out_dir / "best.pt")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    if log_mlflow:
        _log_to_mlflow(out_dir, config, history)

    return {
        "best_val_loss": best_val_loss,
        "best_checkpoint": str(out_dir / "best.pt"),
        "history": history,
    }


"""An explicit classification training loop over the prepared CUB loaders.

The loop is pure computation: it opens no files, writes no checkpoints, and
talks to no tracking service. Callers supply any dict-batch loaders whose
batches contain ``image`` and ``label`` tensors and receive a full per-epoch
history plus the best-validation state dict; persistence and experiment
tracking stay with the CLI layer. The model family is irrelevant — pretrained
adapters and the scratch baseline share this loop.
"""

from collections.abc import Callable, Mapping
import copy
from dataclasses import dataclass
import math
import random

import numpy as np
from torch import Tensor, nn
from torch.utils.data import DataLoader
import torch

from src.evaluation.metrics import confusion_matrix, summarize_classification


OPTIMIZERS = ("adam", "sgd", "adagrad")


def _check_bool(value: object, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool")


def _check_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _check_int(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class TrainingConfig:
    """Validated immutable optimization settings for one training run.

    ``optimizer`` picks Adam (the default), SGD with momentum 0.9, or Adagrad.
    When ``decouple_bn_bias_wd=False``, all parameters share ``weight_decay``;
    when ``True``, only parameters with ``ndim >= 2`` receive weight decay.
    """

    epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    seed: int = 42
    amp: bool = True
    optimizer: str = "adam"
    nesterov: bool = False
    decouple_bn_bias_wd: bool = False
    warmup_epochs: int | None = None
    min_lr_ratio: float = 0.01
    mixup_cutmix_prob: float = 0.0
    mixup_alpha: float = 0.4
    cutmix_alpha: float = 1.0
    ema_decay: float = 0.0
    cooldown_epochs: int = 0

    def __post_init__(self) -> None:
        _check_int(self.epochs, "epochs", minimum=1)
        if _check_finite_number(self.learning_rate, "learning_rate") <= 0:
            raise ValueError("learning_rate must be a finite number > 0")
        if _check_finite_number(self.weight_decay, "weight_decay") < 0:
            raise ValueError("weight_decay must be a finite number >= 0")
        if not 0 <= _check_finite_number(self.label_smoothing, "label_smoothing") < 1:
            raise ValueError("label_smoothing must be a finite number in [0, 1)")
        seed = _check_int(self.seed, "seed", minimum=0)
        if seed >= 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        _check_bool(self.amp, "amp")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
        _check_bool(self.nesterov, "nesterov")
        _check_bool(self.decouple_bn_bias_wd, "decouple_bn_bias_wd")
        if self.warmup_epochs is not None:
            _check_int(self.warmup_epochs, "warmup_epochs", minimum=0)
        min_lr_ratio = _check_finite_number(self.min_lr_ratio, "min_lr_ratio")
        if not 0.0 < min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in (0, 1]")
        mix_p = _check_finite_number(self.mixup_cutmix_prob, "mixup_cutmix_prob")
        if not 0.0 <= mix_p <= 1.0:
            raise ValueError("mixup_cutmix_prob must be in [0, 1]")
        if _check_finite_number(self.mixup_alpha, "mixup_alpha") <= 0.0:
            raise ValueError("mixup_alpha must be > 0")
        if _check_finite_number(self.cutmix_alpha, "cutmix_alpha") <= 0.0:
            raise ValueError("cutmix_alpha must be > 0")
        ema_decay = _check_finite_number(self.ema_decay, "ema_decay")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        _check_int(self.cooldown_epochs, "cooldown_epochs", minimum=0)


def build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    """Create the optimizer named by ``config.optimizer`` over trainable parameters."""
    lr, wd = config.learning_rate, config.weight_decay
    if config.decouple_bn_bias_wd:
        trainable = [p for p in model.parameters() if p.requires_grad]
        decay_params = [p for p in trainable if p.ndim >= 2]
        no_decay_params = [p for p in trainable if p.ndim < 2]
        params: Any = [
            group
            for group in (
                {"params": decay_params, "weight_decay": wd},
                {"params": no_decay_params, "weight_decay": 0.0},
            )
            if group["params"]
        ]
        if config.optimizer == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=config.nesterov)
        if config.optimizer == "adagrad":
            return torch.optim.Adagrad(params, lr=lr)
        return torch.optim.Adam(params, lr=lr)

    params = model.parameters()
    if config.optimizer == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd, nesterov=config.nesterov)
    if config.optimizer == "adagrad":
        return torch.optim.Adagrad(params, lr=lr, weight_decay=wd)
    return torch.optim.Adam(params, lr=lr, weight_decay=wd)


class ModelEMA:
    """Exponential moving average shadow copy of trainable parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        ema_decay = _check_finite_number(decay, "decay")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        self.decay = ema_decay
        self.ema = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        one_minus_decay = 1.0 - self.decay
        for ema_param, src_param in zip(self.ema.parameters(), model.parameters()):
            ema_param.mul_(self.decay).add_(src_param.detach(), alpha=one_minus_decay)
        for ema_buf, src_buf in zip(self.ema.buffers(), model.buffers()):
            ema_buf.copy_(src_buf.detach())


def make_soft_targets(targets: Tensor, num_classes: int, label_smoothing: float = 0.0) -> Tensor:
    """Convert integer class IDs ``[B]`` into smoothed one-hot targets ``[B, C]``."""
    off = label_smoothing / num_classes
    on = 1.0 - label_smoothing + off
    soft = torch.full((targets.shape[0], num_classes), off, dtype=torch.float32, device=targets.device)
    soft.scatter_(1, targets.unsqueeze(1), on)
    return soft


def apply_mixup_cutmix(
    images: Tensor,
    targets: Tensor,
    *,
    num_classes: int,
    label_smoothing: float = 0.0,
    mixup_cutmix_prob: float = 0.8,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
    py_rng: random.Random | None = None,
    torch_rng: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Randomly apply 50/50 Mixup or CutMix with smoothed soft targets."""
    soft = make_soft_targets(targets, num_classes, label_smoothing)
    batch_size = images.shape[0]
    rng = py_rng if py_rng is not None else random
    if batch_size < 2 or mixup_cutmix_prob <= 0.0 or rng.random() >= mixup_cutmix_prob:
        return images, soft

    perm = torch.randperm(batch_size, generator=torch_rng).to(images.device)
    if rng.random() < 0.5:
        lam = rng.betavariate(mixup_alpha, mixup_alpha)
        mixed_images = lam * images + (1.0 - lam) * images[perm]
        mixed_targets = lam * soft + (1.0 - lam) * soft[perm]
        return mixed_images, mixed_targets

    lam = rng.betavariate(cutmix_alpha, cutmix_alpha)
    height, width = images.shape[-2], images.shape[-1]
    cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
    cut_w = max(1, int(width * cut_ratio))
    cut_h = max(1, int(height * cut_ratio))
    cx = rng.randrange(width)
    cy = rng.randrange(height)
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(width, x1 + cut_w)
    y2 = min(height, y1 + cut_h)

    mixed_images = images.clone()
    mixed_images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
    lam_adj = 1.0 - ((x2 - x1) * (y2 - y1)) / float(width * height)
    mixed_targets = lam_adj * soft + (1.0 - lam_adj) * soft[perm]
    return mixed_images, mixed_targets


def soft_ce_loss(logits: Tensor, soft_targets: Tensor) -> Tensor:
    """Batch-mean cross-entropy loss against soft target distributions."""
    return -(soft_targets * torch.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()


@dataclass(frozen=True)
class EpochReport:
    """One epoch's averaged metrics; ``epoch`` counts from 1."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    learning_rate: float


@dataclass(frozen=True)
class TrainingResult:
    """Full run history plus the state dict of the best validation epoch.

    ``best_state`` tensors are detached CPU copies, so the result stays
    portable regardless of the training device. The live model keeps the
    final epoch's parameters.
    """

    reports: tuple[EpochReport, ...]
    best_epoch: int
    best_val_accuracy: float
    best_state: dict[str, Tensor]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, str):
        return torch.device(device)
    if isinstance(device, torch.device):
        return device
    raise TypeError("device must be a str, torch.device, or None")


def _snapshot(model: nn.Module) -> dict[str, Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def evaluate_classification(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: str | torch.device,
    criterion: nn.Module | None = None,
    amp: bool = False,
) -> tuple[float, Tensor]:
    """Average loss and one CPU confusion matrix over a full loader pass.

    The model must already live on ``device``. Batches are dict batches with
    ``image`` and ``label``; the returned matrix follows
    :func:`src.evaluation.metrics.confusion_matrix` orientation. Evaluation
    runs in full precision unless ``amp`` is requested.
    """
    resolved = _resolve_device(device)
    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    seen = 0
    predictions: list[Tensor] = []
    labels: list[Tensor] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(resolved, non_blocking=True)
            targets = batch["label"].to(resolved, non_blocking=True)
            with torch.autocast(device_type=resolved.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
                loss = loss_fn(logits, targets)
            loss_sum += float(loss.detach()) * images.size(0)
            seen += images.size(0)
            predictions.append(logits.argmax(dim=1).cpu())
            labels.append(targets.cpu())
    if was_training:
        model.train()
    if seen == 0:
        raise ValueError("loader yielded no batches")
    matrix = confusion_matrix(torch.cat(predictions), torch.cat(labels), num_classes=int(logits.shape[-1]))
    return loss_sum / seen, matrix


def _infer_num_classes(model: nn.Module) -> int | None:
    cfg_classes = getattr(getattr(model, "config", None), "num_classes", None)
    if isinstance(cfg_classes, int) and not isinstance(cfg_classes, bool) and cfg_classes > 0:
        return cfg_classes
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Linear):
            return module.out_features
    return None


def train_classification(
    model: nn.Module,
    loaders: Mapping[str, DataLoader],
    config: TrainingConfig,
    *,
    device: str | torch.device | None = None,
    on_epoch: Callable[[EpochReport], None] | None = None,
) -> TrainingResult:
    """Optimize ``model`` over prepared loaders and return the run history.

    Supports SGD (optionally Nesterov), Adam, and Adagrad with a per-step
    warmup + cosine schedule, optional BN/bias weight-decay decoupling,
    Mixup/CutMix, EMA weight tracking, and late-epoch augmentation cooldown.
    """
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig")
    if not isinstance(loaders, Mapping) or "train" not in loaders or "val" not in loaders:
        raise ValueError("loaders must be a mapping containing 'train' and 'val'")
    for name, loader in loaders.items():
        if not isinstance(loader, DataLoader):
            raise TypeError(f"loader {name!r} must be a DataLoader")
    if on_epoch is not None and not callable(on_epoch):
        raise TypeError("on_epoch must be callable or None")
    _seed_everything(config.seed)
    resolved = _resolve_device(device)
    model.to(resolved)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = build_optimizer(model, config)
    steps_per_epoch = max(1, len(loaders["train"]))
    total_steps = max(1, config.epochs * steps_per_epoch)
    if config.warmup_epochs is not None:
        warmup_steps = config.warmup_epochs * steps_per_epoch
    else:
        warmup_steps = total_steps // 10 if total_steps >= 10 else 0

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            if config.warmup_epochs is not None:
                return max(1e-3, (step + 1) / warmup_steps)
            return 0.1 + 0.9 * (step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return config.min_lr_ratio + (1.0 - config.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    use_amp = config.amp and resolved.type == "cuda"
    scaler = torch.amp.GradScaler(resolved.type, enabled=use_amp)
    ema = ModelEMA(model, decay=config.ema_decay) if config.ema_decay > 0.0 else None
    py_rng = random.Random(config.seed)
    torch_rng = torch.Generator(device="cpu").manual_seed(config.seed)
    num_classes = _infer_num_classes(model)
    train_transform = getattr(loaders["train"].dataset, "transform", None)

    reports: list[EpochReport] = []
    best_accuracy = -1.0
    best_epoch = 0
    best_state: dict[str, Tensor] = {}
    for epoch in range(1, config.epochs + 1):
        model.train()
        in_cooldown = config.cooldown_epochs > 0 and epoch > (config.epochs - config.cooldown_epochs)
        mix_p = 0.0 if in_cooldown else config.mixup_cutmix_prob
        if hasattr(train_transform, "strong"):
            train_transform.strong = not in_cooldown

        loss_sum = 0.0
        seen = 0
        epoch_predictions: list[Tensor] = []
        epoch_labels: list[Tensor] = []
        for batch in loaders["train"]:
            images = batch["image"].to(resolved, non_blocking=True)
            targets = batch["label"].to(resolved, non_blocking=True)
            batch_images = images
            soft_targets: Tensor | None = None
            if mix_p > 0.0:
                if num_classes is None:
                    raise ValueError("Cannot infer num_classes for Mixup/CutMix")
                batch_images, soft_targets = apply_mixup_cutmix(
                    images,
                    targets,
                    num_classes=num_classes,
                    label_smoothing=config.label_smoothing,
                    mixup_cutmix_prob=mix_p,
                    mixup_alpha=config.mixup_alpha,
                    cutmix_alpha=config.cutmix_alpha,
                    py_rng=py_rng,
                    torch_rng=torch_rng,
                )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=resolved.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch_images)
                if soft_targets is not None:
                    loss = soft_ce_loss(logits, soft_targets)
                else:
                    loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not use_amp or scaler.get_scale() >= scale_before:
                scheduler.step()
                if ema is not None:
                    ema.update(model)
            loss_sum += float(loss.detach()) * images.size(0)
            seen += images.size(0)
            epoch_predictions.append(logits.argmax(dim=1).cpu())
            epoch_labels.append(targets.cpu())
        if seen == 0:
            raise ValueError("train loader yielded no batches")
        train_summary = summarize_classification(
            confusion_matrix(torch.cat(epoch_predictions), torch.cat(epoch_labels),
                             num_classes=int(logits.shape[-1])),
        )
        val_loss, val_matrix = evaluate_classification(
            model, loaders["val"], device=resolved, criterion=criterion, amp=use_amp,
        )
        val_summary = summarize_classification(val_matrix)
        candidate_model: nn.Module = model
        if ema is not None:
            ema_val_loss, ema_val_matrix = evaluate_classification(
                ema.ema, loaders["val"], device=resolved, criterion=criterion, amp=use_amp,
            )
            ema_val_summary = summarize_classification(ema_val_matrix)
            if ema_val_summary["accuracy"] > val_summary["accuracy"]:
                val_loss = ema_val_loss
                val_summary = ema_val_summary
                candidate_model = ema.ema

        report = EpochReport(
            epoch=epoch,
            train_loss=loss_sum / seen,
            train_accuracy=train_summary["accuracy"],
            val_loss=val_loss,
            val_accuracy=val_summary["accuracy"],
            learning_rate=scheduler.get_last_lr()[0],
        )
        reports.append(report)
        if report.val_accuracy > best_accuracy:
            best_accuracy = report.val_accuracy
            best_epoch = epoch
            best_state = _snapshot(candidate_model)
        if on_epoch is not None:
            on_epoch(report)
    model.train()
    return TrainingResult(
        reports=tuple(reports),
        best_epoch=best_epoch,
        best_val_accuracy=best_accuracy,
        best_state=best_state,
    )


__all__ = [
    "OPTIMIZERS",
    "TrainingConfig",
    "ModelEMA",
    "build_optimizer",
    "make_soft_targets",
    "apply_mixup_cutmix",
    "soft_ce_loss",
    "EpochReport",
    "TrainingResult",
    "evaluate_classification",
    "train_classification",
]

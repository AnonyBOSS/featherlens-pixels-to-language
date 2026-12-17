"""Manifest-ordered evaluation of Task 2 colorizers on original fitted RGB canvases."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.cli_tasks import enforce_official_test_guard
from src.data.colorization import lab_to_rgb, prepare_colorization_batch
from src.data.image_io import load_rgb
from src.data.preparation import load_classification_manifest
from src.data.source import CubSource, _SOURCES, load_cub_split
from src.models.colorization import ConvNeXtColorizer
from src.models.contracts import fit_and_pad_with_mask
from src.training.colorization_trainer import ColorizationTrainConfig, masked_color_loss

__all__ = [
    "ColorizationEvalConfig", "ColorizationEvalDataset", "select_colorization_eval_rows",
    "join_colorization_targets", "reconstruct_pred_rgb", "extract_solid_content_box",
    "compute_content_ssim", "compute_colorization_batch_metrics",
    "aggregate_colorization_records", "load_colorization_checkpoint",
    "evaluate_colorization_model", "run_colorization_evaluation", "main",
]

_SPLITS = ("train", "val", "test")
_METRICS = ("content_psnr", "content_mae_255", "content_lab_l1", "content_ssim",
            "full_psnr", "full_mae_255", "full_lab_l1")


def _validate_selection(split, max_samples):
    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}")
    if max_samples is not None:
        if split == "test":
            raise ValueError("max_samples is forbidden on official test")
        if type(max_samples) is not int or max_samples < 1:
            raise ValueError("max_samples must be a positive integer")


@dataclass(frozen=True)
class ColorizationEvalConfig:
    split: str = "val"
    batch_size: int = 8
    num_workers: int = 0
    device: str = "auto"
    image_size: int = 224
    max_samples: int | None = None
    save_images: bool = True

    def __post_init__(self):
        _validate_selection(self.split, self.max_samples)
        for name in ("batch_size", "image_size", "num_workers"):
            value = getattr(self, name)
            minimum = 0 if name == "num_workers" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(self.save_images, bool):
            raise ValueError("save_images must be boolean")
        if self.device != "auto":
            try:
                if not isinstance(self.device, str):
                    raise TypeError
                torch.device(self.device)
            except (TypeError, RuntimeError) as error:
                raise ValueError(f"invalid device {self.device!r}") from error

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


def select_colorization_eval_rows(
    source: CubSource, manifest: Sequence[Mapping[str, Any]], *,
    split: str, max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Validate the entire eligible partition before taking a smoke-test prefix."""
    _validate_selection(split, max_samples)
    official = "test" if split == "test" else "train"
    if source.spec != _SOURCES[official]:
        raise ValueError(f"{split} requires the pinned {official} source")
    rows = []
    indices, ids = set(), set()
    for row in manifest:
        if row.get("partition") != split or row.get("eligible") is not True:
            continue
        index = row.get("source_row")
        if row.get("source_split") != official:
            raise ValueError(f"expected source_split {official}")
        if type(index) is not int or not 0 <= index < len(source.dataset):
            raise ValueError(f"invalid source_row {index!r}")
        image_id = row.get("image_id")
        if image_id != source.spec.image_id(index):
            raise ValueError(f"image_id mismatch at source_row {index}")
        if index in indices or image_id in ids:
            raise ValueError(f"duplicate source_row or image_id at {index}")
        indices.add(index)
        ids.add(image_id)
        rows.append(dict(row))
    if not rows:
        raise ValueError(f"no eligible rows for {split}")
    return rows[:max_samples]


class ColorizationEvalDataset(Dataset):
    """Decode once, sharing the exact same canvas between model and reference."""

    def __init__(self, source: CubSource, manifest, *, split="val", image_size=224,
                 max_samples=None):
        self.source = source
        self.image_size = image_size
        self.rows = select_colorization_eval_rows(
            source, manifest, split=split, max_samples=max_samples
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with load_rgb(self.source.dataset[row["source_row"]]["image"]) as image:
            canvas, mask, box = fit_and_pad_with_mask(image, size=self.image_size)
        with canvas:
            rgb = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).contiguous()
        raw = {"rgb_u8": rgb[None], "content_mask": torch.from_numpy(mask)[None, None]}
        ready = prepare_colorization_batch(raw, device=torch.device("cpu"), training=False)
        return {
            **{key: value[0] for key, value in ready.items()},
            "target_rgb": rgb.float() / 255.0, "rgb_u8": rgb,
            "image_id": row["image_id"], "source_row": row["source_row"],
            "class_name": row.get("class_name") or "",
            "content_box": box, "padding_fraction": 1.0 - float(mask.mean()),
        }


def join_colorization_targets(batch: Mapping[str, Any], reference: Mapping[str, Any]):
    """Join a raw or cached loader batch to an aligned evaluation loader batch."""
    ids = list(batch.get("image_id", ()))
    if not ids or ids != list(reference["image_id"]) or len(set(ids)) != len(ids):
        raise ValueError("image_id sequence mismatch")
    if not torch.equal(batch["content_mask"], reference["content_mask"]):
        raise ValueError("content_mask geometry mismatch")
    keys = ("rgb_u8",) if "rgb_u8" in batch else ("l_norm", "ab_target", "encoder_input")
    for key in keys:
        if key not in batch or not torch.equal(batch[key], reference[key]):
            raise ValueError(f"{key} mismatch with original canvas")
    return {**batch, **reference}


def reconstruct_pred_rgb(l_norm: torch.Tensor, ab_pred: torch.Tensor) -> torch.Tensor:
    return lab_to_rgb(torch.cat((100.0 * l_norm, 128.0 * ab_pred), dim=1))


def extract_solid_content_box(mask_2d: torch.Tensor) -> tuple[int, int, int, int]:
    """Return the inclusive occupied extent as x, y, width, height."""
    if mask_2d.ndim != 2 or not ((mask_2d == 0) | (mask_2d == 1)).all():
        raise ValueError("expected a binary 2D mask")
    y, x = mask_2d.nonzero(as_tuple=True)
    if not x.numel():
        raise ValueError("content area must be positive")
    x0, y0 = int(x.min()), int(y.min())
    w, h = int(x.max()) - x0 + 1, int(y.max()) - y0 + 1
    if w * h != x.numel():
        raise ValueError("content mask must be a solid rectangle")
    return x0, y0, w, h


def compute_content_ssim(pred_rgb_chw, target_rgb_chw, mask_2d) -> tuple[float | None, str | None]:
    """Population SSIM using only valid windows in the content rectangle."""
    x0, y0, w, h = extract_solid_content_box(mask_2d)
    for rgb in (pred_rgb_chw, target_rgb_chw):
        if rgb.shape != (3, *mask_2d.shape) or not torch.isfinite(rgb).all():
            raise ValueError("expected finite aligned CHW RGB")
    if min(w, h) < 11:
        return None, "crop_smaller_than_11px"
    x, y = (rgb[:, y0:y0+h, x0:x0+w].double() for rgb in (pred_rgb_chw, target_rgb_chw))
    if torch.equal(x, y):
        return 1.0, None
    offsets = torch.arange(-5, 6, dtype=x.dtype, device=x.device)
    kernel = torch.softmax(-0.5 * (offsets / 1.5).square(), dim=0)
    # Treat channels and moment types as independent images for separable filtering.
    moments = torch.cat((x, y, x*x, y*y, x*y))[:, None]
    horizontal = F.conv2d(moments, kernel.view(1, 1, 1, 11))
    mx, my, xx, yy, xy = F.conv2d(horizontal, kernel.view(1, 1, 11, 1)).chunk(5)
    vx = (xx - mx.square()).clamp_min(0)
    vy = (yy - my.square()).clamp_min(0)
    cov = xy - mx * my
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mx * my + c1) * (2 * cov + c2)
             / ((mx.square() + my.square() + c1) * (vx + vy + c2)))
    return score.mean().item(), None


def _region_mean(values: torch.Tensor, mask: torch.Tensor | None) -> float:
    if mask is None:
        return values.mean().item()
    return ((values * mask).sum() / (values.size(0) * mask.double().sum())).item()


def compute_colorization_batch_metrics(
    pred_rgb, target_rgb, content_mask, *, ab_pred=None, ab_target=None, full_available=True,
) -> list[dict[str, Any]]:
    """Score each image separately. Chroma errors require both unclipped ab tensors."""
    if pred_rgb.ndim != 4 or not pred_rgb.numel():
        raise ValueError("expected nonempty NCHW RGB")
    n, _, h, w = pred_rgb.shape
    if (ab_pred is None) != (ab_target is None):
        raise ValueError("supply both ab_pred and ab_target")
    tensors = [(pred_rgb, 3), (target_rgb, 3), (content_mask, 1)]
    if ab_pred is not None:
        tensors.extend([(ab_pred, 2), (ab_target, 2)])
    for tensor, channels in tensors:
        if (tensor.dtype != torch.float32 or tensor.shape != (n, channels, h, w)
                or tensor.device != pred_rgb.device or not torch.isfinite(tensor).all()):
            raise ValueError("expected finite aligned float32 NCHW tensors")
        if channels == 3 and (tensor.min() < 0 or tensor.max() > 1):
            raise ValueError("RGB must be in [0, 1]")

    records = []
    for i in range(n):
        mask = content_mask[i, 0]
        ssim, reason = compute_content_ssim(pred_rgb[i], target_rgb[i], mask)
        row = {"content_ssim": ssim}
        if reason:
            row["content_ssim_unavailable_reason"] = reason
        error = (pred_rgb[i].double() - target_rgb[i]).abs()
        chroma = None if ab_pred is None else (ab_pred[i].double() - ab_target[i]).abs()
        for region, weight in (("content", mask), ("full", None)):
            if region == "full" and not full_available:
                row.update(full_psnr=None, full_mae_255=None, full_lab_l1=None)
                continue

            row[f"{region}_psnr"] = -10 * math.log10(max(_region_mean(error.square(), weight), 1e-10))
            row[f"{region}_mae_255"] = 255 * _region_mean(error, weight)
            row[f"{region}_lab_l1"] = None if chroma is None else _region_mean(chroma, weight)
        records.append(row)
    return records


def aggregate_colorization_records(records) -> dict[str, dict[str, Any]]:
    """Give each valid image one vote, including when averaging dB."""
    result = {}
    for key in _METRICS:
        values = np.asarray([r[key] for r in records if r.get(key) is not None], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite {key}")
        stats = dict.fromkeys(("mean", "std", "median", "p10", "p90"))
        if values.size:
            p10, median, p90 = np.percentile(values, [10, 50, 90]).tolist()
            stats.update(mean=float(values.mean()), std=float(values.std()),
                         median=median, p10=p10, p90=p90)
        result[key] = {**stats, "count": len(values)}
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_colorization_checkpoint(checkpoint_path, *, device):
    """Restore a trainer checkpoint without fetching separate backbone weights."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise ValueError("checkpoint requires a config dictionary")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("checkpoint requires a tensor model_state_dict")
    raw = payload["config"].copy()
    names = {field.name for field in fields(ColorizationTrainConfig)}
    if raw.keys() - names:
        raise ValueError(f"unknown training fields: {sorted(raw.keys() - names)}")
    stages = raw.get("unfreeze_stages", ())
    if not isinstance(stages, (tuple, list)) or any(type(s) is not int for s in stages):
        raise ValueError("invalid unfreeze_stages")
    defaulted = sorted(names - raw.keys())
    raw["unfreeze_stages"] = tuple(stages)
    try:
        config = ColorizationTrainConfig(**raw)
        if (type(config.amp) is not bool or type(config.seed) is not int
                or not 0 <= config.flip_prob <= 1 or not math.isfinite(config.weight_decay)
                or config.weight_decay < 0 or isinstance(config.content_weight, bool)):
            raise ValueError("invalid training settings")
    except TypeError as error:
        raise ValueError("invalid checkpoint config") from error
    metadata = {key: payload.get(key) for key in ("epoch", "train_loss", "val_loss", "best_val_loss")}
    for key, value in metadata.items():
        if value is not None and (type(value) not in (float, int) or not math.isfinite(value)
                                  or (key == "epoch" and type(value) is not int)):
            raise ValueError(f"invalid checkpoint {key}")
    metadata.update(defaulted_fields=defaulted, checkpoint_sha256=_sha256(checkpoint_path))
    model = ConvNeXtColorizer(load_weights=False, freeze_backbone=True, device=device)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), config, metadata


def _revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _save_images(directory, image_id, lightness, pred, target):
    paths = {}
    for name, tensor in (("gray", lightness.expand_as(target)), ("pred", pred), ("target", target)):
        # Pinned IDs include the repository owner's slash.
        path = directory / f"{image_id}_{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = tensor.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        with path.open("xb") as stream:
            Image.fromarray(pixels).save(stream, format="PNG")
        paths[f"{name}_path"] = str(path)
    return paths


def _guard(split, allow_official_test, max_samples):
    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}")
    enforce_official_test_guard(split, allow_official_test)
    _validate_selection(split, max_samples)


@torch.inference_mode()
def evaluate_colorization_model(
    model, train_config: ColorizationTrainConfig, prepared_dir="preparation", *,
    config: ColorizationEvalConfig = ColorizationEvalConfig(), output_dir=None,
    allow_official_test=False, checkpoint_metadata=None, source=None, manifest_rows=None,
) -> dict[str, Any]:
    """Evaluate an already restored model, optionally using an injected offline source."""
    _guard(config.split, allow_official_test, config.max_samples)
    started = time.perf_counter()
    device = config.resolve_device()
    use_amp = train_config.amp and device.type == "cuda"
    manifest_path = Path(prepared_dir) / "classification_manifest.jsonl"
    injected = manifest_rows is not None
    if not injected:
        manifest_rows = load_classification_manifest(prepared_dir)
    if injected or not manifest_path.is_file():
        serialized = json.dumps(manifest_rows, sort_keys=True, allow_nan=False)
        manifest_digest = hashlib.sha256(serialized.encode()).hexdigest()
    else:
        manifest_digest = _sha256(manifest_path)
    if source is None:
        source = load_cub_split("test" if config.split == "test" else "train")
    dataset = ColorizationEvalDataset(source, manifest_rows, split=config.split,
                                      image_size=config.image_size, max_samples=config.max_samples)
    loader = DataLoader(dataset, batch_size=config.batch_size, num_workers=config.num_workers,
                        shuffle=False, drop_last=False)
    images_dir = per_image_path = metrics_path = None
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        if any(output.glob("colorization_*_*.json*")) or (output / "images").exists():
            raise FileExistsError(f"use a separate colorization run directory: {output}")
        per_image_path = output / f"colorization_{config.split}_per_image.jsonl"
        metrics_path = output / f"colorization_{config.split}_metrics.json"
        if config.save_images:
            images_dir = output / "images"

    model.to(device).float().eval()
    records = []
    total_loss = 0.0
    for batch in loader:
        ready = prepare_colorization_batch(batch, device=device, training=False)
        inputs = ready["encoder_input"], ready["l_norm"]
        target = batch["target_rgb"].to(device)
        with torch.autocast(device.type, enabled=False):
            ab = model(*inputs)
            pred = reconstruct_pred_rgb(ready["l_norm"], ab)
            scores = compute_colorization_batch_metrics(
                pred, target, ready["content_mask"], ab_pred=ab, ab_target=ready["ab_target"]
            )
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = masked_color_loss(
                model(*inputs) if use_amp else ab, ready["ab_target"], ready["content_mask"],
                loss_type=train_config.loss_type, content_weight=train_config.content_weight,
            )
        total_loss += loss.item() * len(scores)
        if not math.isfinite(total_loss):
            raise ValueError("nonfinite masked_loss")
        for i, score in enumerate(scores):
            image_id = batch["image_id"][i]
            row = dict(score, image_id=image_id, source_row=int(batch["source_row"][i]),
                       content_box=[int(v[i]) for v in batch["content_box"]],
                       padding_fraction=float(batch["padding_fraction"][i]))
            if batch["class_name"][i]:
                row["class_name"] = batch["class_name"][i]
            if images_dir:
                row.update(_save_images(images_dir, image_id, ready["l_norm"][i], pred[i], target[i]))
            records.append(row)

    ids = "\n".join(row["image_id"] for row in records)
    provenance = {
        **(checkpoint_metadata or {}), "run_id": uuid.uuid4().hex, "code_revision": _revision(),
        "source_revision": source.spec.revision, "source_split": source.spec.source_split,
        "manifest_sha256": manifest_digest,
        "ordered_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
        "protocol": "canvas", "order": "manifest", "device": str(device),
        "precision": "float32", "loss_precision": "cuda_autocast" if use_amp else "float32",
        "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "elapsed_seconds": time.perf_counter() - started, "seed": train_config.seed,
    }
    report = {
        "schema_version": 1, "task": "colorization", "split": config.split,
        "num_samples": len(records), "loss_type": train_config.loss_type,
        "masked_loss": total_loss / len(records), "metrics": aggregate_colorization_records(records),
        "config": {**asdict(config), "training": asdict(train_config)}, "provenance": provenance,
        "per_image_path": str(per_image_path) if per_image_path else None,
        "images_dir": str(images_dir) if images_dir else None,
    }
    if metrics_path:
        with per_image_path.open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        with metrics_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def run_colorization_evaluation(
    checkpoint_path, prepared_dir="preparation", *, split="val", batch_size=8,
    num_workers=0, device="auto", image_size=224, max_samples=None, save_images=True,
    output_dir=None, allow_official_test=False, source=None, manifest_rows=None,
) -> dict[str, Any]:
    _guard(split, allow_official_test, max_samples)
    config = ColorizationEvalConfig(split, batch_size, num_workers, device, image_size,
                                    max_samples, save_images)
    model, training, metadata = load_colorization_checkpoint(
        checkpoint_path, device=config.resolve_device()
    )
    return evaluate_colorization_model(
        model, training, prepared_dir, config=config, output_dir=output_dir,
        allow_official_test=allow_official_test, checkpoint_metadata=metadata,
        source=source, manifest_rows=manifest_rows,
    )


class ZeroChromaBaseline(torch.nn.Module):
    """Predicts ab = 0 everywhere: the grayscale input itself, used as a benchmark floor.

    Any colorizer worth training must beat this on PSNR/MAE/SSIM over the same rows,
    because it already reproduces the lightness channel exactly.
    """

    def forward(self, encoder_input: torch.Tensor, l_norm: torch.Tensor) -> torch.Tensor:
        return l_norm.new_zeros((l_norm.shape[0], 2, *l_norm.shape[-2:]))


def _published(name: str):
    def build() -> torch.nn.Module:
        from src.evaluation.published_colorizers import PublishedColorizer

        return PublishedColorizer(name)
    return build


# zero-chroma is the trivial floor; eccv16 / siggraph17 are the published colorizers of
# Zhang et al. (weights downloaded once from the authors' release), plan section 5.1.
BASELINES = {"zero-chroma": ZeroChromaBaseline, "eccv16": _published("eccv16"),
             "siggraph17": _published("siggraph17")}


def run_colorization_baseline(
    baseline, prepared_dir="preparation", *, split="val", batch_size=8, num_workers=0,
    device="auto", image_size=224, max_samples=None, save_images=True, output_dir=None,
    allow_official_test=False, source=None, manifest_rows=None,
) -> dict[str, Any]:
    """Score a reference colorizer with exactly the protocol used for trained checkpoints."""
    if baseline not in BASELINES:
        raise ValueError(f"unknown baseline {baseline!r}; choose from {sorted(BASELINES)}")
    _guard(split, allow_official_test, max_samples)
    config = ColorizationEvalConfig(split, batch_size, num_workers, device, image_size,
                                    max_samples, save_images)
    report = evaluate_colorization_model(
        BASELINES[baseline](), ColorizationTrainConfig(), prepared_dir, config=config,
        output_dir=None, allow_official_test=allow_official_test,
        checkpoint_metadata={"baseline": baseline}, source=source, manifest_rows=manifest_rows,
    )
    report["baseline"] = baseline
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"colorization_{split}_{baseline}_metrics.json"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--checkpoint", dest="checkpoint_path", type=Path)
    model.add_argument("--baseline", choices=sorted(BASELINES),
                       help="Score a reference colorizer instead of a trained checkpoint")
    parser.add_argument("--prepared-dir", type=Path, default=Path("preparation"))
    parser.add_argument("--split", "--partition", choices=_SPLITS, default="val")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--no-save-images", dest="save_images", action="store_false")
    parser.add_argument("--allow-official-test", action="store_true")
    args = parser.parse_args(argv)
    options = vars(args)
    baseline = options.pop("baseline")
    checkpoint_path = options.pop("checkpoint_path")
    try:
        if baseline is not None:
            report = run_colorization_baseline(baseline, **options)
        else:
            report = run_colorization_evaluation(checkpoint_path, **options)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

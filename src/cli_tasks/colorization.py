"""Task 2 (Image Colorization) CLI handler registered into src.cli_tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import yaml

# From src/cli_tasks/__init__.py (Ahmed): registers this task and checks test-split guard
from src.cli_tasks import enforce_official_test_guard, register_task

# From src/data/colorization.py: builds Lab inputs, caches, datasets, and DataLoaders
from src.data.colorization import (
    CachedColorizationDataset,
    CubColorizationDataset,
    export_colorization_cache,
    make_colorization_loaders,
    prepare_colorization_sample,
)

# From src/data/image_io.py, preparation.py, source.py (M1): loads manifest and CUB images
from src.data.image_io import load_rgb
from src.data.preparation import load_classification_manifest
from src.data.source import load_cub_split

# From src/models/colorization.py: the U-Net colorization model
from src.models.colorization import ConvNeXtColorizer

# From src/training/colorization_trainer.py: config, epoch runner, and training loop
from src.training.colorization_trainer import (
    ColorizationTrainConfig,
    run_colorization_epoch,
    train_colorization,
)


def _resolve_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {path}")
    return data


def _train_config_from_dict(
    raw: dict[str, Any], *, flip_prob: float = 0.5
) -> ColorizationTrainConfig:
    return ColorizationTrainConfig(
        epochs=int(raw.get("epochs", 25)),
        decoder_lr=float(raw.get("decoder_lr", 3e-4)),
        encoder_lr=float(raw.get("encoder_lr", 2e-5)),
        weight_decay=float(raw.get("weight_decay", 1e-4)),
        loss_type=str(raw.get("loss_type", "l1")),
        content_weight=float(raw.get("content_weight", 0.90)),
        unfreeze_stages=tuple(int(s) for s in raw.get("unfreeze_stages", ())),
        flip_prob=float(raw.get("flip_prob", flip_prob)),
        amp=bool(raw.get("amp", True)),
        seed=int(raw.get("seed", 42)),
    )


class ColorizationTaskHandler:
    """Implements train, evaluate, and predict for ``--task colorization``."""

    name = "colorization"

    def train(self, args: argparse.Namespace) -> int:
        cfg = _load_yaml(args.config)
        data_cfg = cfg.get("data", {})
        model_cfg = cfg.get("model", {})
        train_cfg = cfg.get("training", {})

        prepared_dir = Path(args.prepared_dir or data_cfg.get("prepared_dir", "preparation"))
        run_dir = Path(args.run_dir or cfg.get("output_dir", "outputs/color_run"))
        image_size = int(data_cfg.get("image_size", 224))
        batch_size = int(data_cfg.get("batch_size", 32))
        num_workers = int(data_cfg.get("num_workers", 0))
        flip_prob = float(data_cfg.get("flip_prob", 0.5))
        seed = int(data_cfg.get("seed", 42))

        device = _resolve_device(getattr(args, "device", None))
        cache_dir = data_cfg.get("cache_dir")

        if cache_dir:
            cache_root = Path(cache_dir)
            train_cache = cache_root / f"color_train_{image_size}.pt"
            val_cache = cache_root / f"color_val_{image_size}.pt"
            if not train_cache.is_file() or not val_cache.is_file():
                manifest = load_classification_manifest(prepared_dir)
                source = load_cub_split("train")
                export_colorization_cache(
                    source, manifest, partition="train", image_size=image_size, output_path=train_cache
                )
                export_colorization_cache(
                    source, manifest, partition="val", image_size=image_size, output_path=val_cache
                )
            train_ds = CachedColorizationDataset(train_cache)
            val_ds = CachedColorizationDataset(val_cache)
        else:
            manifest = load_classification_manifest(prepared_dir)
            source = load_cub_split("train")
            train_ds = CubColorizationDataset(
                source, manifest, partition="train",
                image_size=image_size, training=True, flip_prob=flip_prob,
            )
            val_ds = CubColorizationDataset(
                source, manifest, partition="val",
                image_size=image_size, training=False,
            )

        loaders = make_colorization_loaders(
            {"train": train_ds, "val": val_ds},
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
            pin_memory=(device.type == "cuda"),
        )

        checkpoint = model_cfg.get("backbone_checkpoint")
        model = ConvNeXtColorizer(
            checkpoint_path=checkpoint,
            load_weights=checkpoint is not None,
            freeze_backbone=bool(model_cfg.get("freeze_backbone", True)),
            device=device,
        )
        t_cfg = _train_config_from_dict(train_cfg, flip_prob=flip_prob)
        log_mlflow = (
            getattr(args, "tracking", "mlflow") == "mlflow"
            and bool(train_cfg.get("log_mlflow", True))
        )

        summary = train_colorization(
            model, loaders["train"], loaders["val"], t_cfg,
            run_dir=run_dir, device=device, log_mlflow=log_mlflow,
        )
        print(json.dumps(summary, indent=2))
        return 0

    def evaluate(self, args: argparse.Namespace) -> int:
        enforce_official_test_guard(args.split, getattr(args, "allow_official_test", False))
        checkpoint_path = Path(args.checkpoint or "outputs/color_run/best.pt")
        device = _resolve_device(getattr(args, "device", None))

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        t_cfg = _train_config_from_dict(ckpt.get("config", {}))

        model = ConvNeXtColorizer(load_weights=False, freeze_backbone=True, device=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)

        prepared_dir = Path(args.prepared_dir or "preparation")
        manifest = load_classification_manifest(prepared_dir)
        source = load_cub_split("test" if args.split == "test" else "train")
        ds = CubColorizationDataset(source, manifest, partition=args.split, training=False)
        loader = make_colorization_loaders(
            {args.split: ds},
            batch_size=int(getattr(args, "batch_size", 32)),
            num_workers=int(getattr(args, "num_workers", 0)),
            pin_memory=(device.type == "cuda"),
        )[args.split]

        loss = run_colorization_epoch(model, loader, t_cfg, device=device)
        result = {
            "task": "colorization",
            "split": args.split,
            "num_samples": len(ds),
            "loss_type": t_cfg.loss_type,
            "masked_loss": loss,
        }
        if args.output_dir is not None:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"colorization_{args.split}_metrics.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(result, indent=2))
        return 0

    def predict(self, args: argparse.Namespace) -> int:
        checkpoint_path = Path(args.checkpoint or "outputs/color_run/best.pt")
        output_path = Path(args.output or "outputs/colorized.png")
        device = _resolve_device(getattr(args, "device", None))

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = ConvNeXtColorizer(load_weights=False, freeze_backbone=True, device=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()

        with load_rgb({"path": str(args.image)}) as img:
            sample = prepare_colorization_sample(img, image_size=224, horizontal_flip=False)

        enc_in = sample["encoder_input"].unsqueeze(0).to(device)
        l_norm = sample["l_norm"].unsqueeze(0).to(device)
        rgb = model.predict_rgb(enc_in, l_norm).squeeze(0).cpu()

        rgb_u8 = (rgb.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb_u8).save(output_path)
        print(json.dumps({"status": "written", "output": str(output_path)}))
        return 0


register_task("colorization", ColorizationTaskHandler())

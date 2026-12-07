"""Task 3 image captioning commands for ``python -m src.cli ... --task caption``.

``train`` reads a caption YAML config (``configs/caption_*.yaml``); ``evaluate``
needs only a checkpoint, because training stores the data and decoding
settings inside it. Both work on the cached frozen-encoder features, so
neither touches image pixels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from src.cli_tasks import enforce_official_test_guard, register_task
from src.data.captioning import (
    CaptionFeatureDataset,
    build_caption_vocabulary,
    load_spatial_cache,
    load_split_captions,
)
from src.training.caption_trainer import (
    build_caption_decoder,
    evaluate_caption_loss,
    generate_captions,
    load_caption_checkpoint,
    load_caption_run_config,
    train_caption_decoder,
)

__all__ = ["CaptionTask"]


def _device(requested: str | None) -> torch.device:
    return torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))


def _load_cache(run_config: dict[str, Any], partition: str) -> dict[str, Any]:
    path = Path(run_config["cache_dir"]) / f"spatial_{partition}_{run_config['image_size']}.pt"
    return load_spatial_cache(
        path, split=partition, size=run_config["image_size"],
        expected_sha256=run_config["cache_sha256"][partition],
    )


def _print_epoch(row: dict[str, Any]) -> None:
    print(
        f"epoch {row['epoch']}: train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
        f"lr={row['learning_rate']:.2e} ({row['seconds']:.1f}s)",
        flush=True,
    )


class CaptionTask:
    """The ``caption`` task handler (see ``src.models.contracts.TaskHandler``)."""

    name = "caption"

    def train(self, args: argparse.Namespace) -> int:
        """Train the decoder named in ``--config``; ``--resume`` continues ``--run-dir``."""
        if getattr(args, "initial_checkpoint", None) is not None:
            raise ValueError("caption training does not support --initial-checkpoint; use --resume")
        config = load_caption_run_config(args.config)
        run_config = config.to_dict()
        prepared_dir = Path(args.prepared_dir or config.prepared_dir)
        run_dir = Path(args.run_dir or config.output_dir)
        device = _device(args.device)

        captions = {partition: load_split_captions(prepared_dir, partition) for partition in ("train", "val")}
        vocabulary = build_caption_vocabulary(captions["train"], min_freq=config.min_freq)
        datasets = {
            partition: CaptionFeatureDataset(
                _load_cache(run_config, partition), captions[partition], vocabulary, max_len=config.max_len
            )
            for partition in ("train", "val")
        }
        torch.manual_seed(config.training.seed)  # the same initial weights on every run
        decoder = build_caption_decoder(config.decoder, config.decoder_config(len(vocabulary)))

        summary = train_caption_decoder(
            decoder,
            decoder_name=config.decoder,
            train_data=datasets["train"],
            val_data=datasets["val"],
            vocabulary=vocabulary,
            config=config.training,
            run_dir=run_dir,
            device=device,
            resume=bool(getattr(args, "resume", False)),
            tracking=getattr(args, "tracking", "mlflow"),
            on_epoch=_print_epoch,
            run_config={**run_config, "prepared_dir": str(prepared_dir)},
        )
        vocabulary.save(run_dir / "vocab.json")
        print(json.dumps(summary, allow_nan=False))
        return 0

    def evaluate(self, args: argparse.Namespace) -> int:
        """Score a checkpoint on ``--partition`` and save its captions next to the references."""
        enforce_official_test_guard(args.split, getattr(args, "allow_official_test", False))
        if args.checkpoint is None:
            raise ValueError("caption evaluation needs --checkpoint")
        device = _device(args.device)
        decoder, vocabulary, payload = load_caption_checkpoint(args.checkpoint, device=device)
        run_config = payload["run_config"]
        if run_config is None:
            raise ValueError("checkpoint has no data settings; train it with `python -m src.cli train --task caption`")

        split = args.split
        prepared_dir = Path(args.prepared_dir or run_config["prepared_dir"])
        captions = load_split_captions(prepared_dir, split)
        cache = _load_cache(run_config, split)
        decoding = {
            "beam_size": args.beam_size or run_config["beam_size"],
            "max_len": run_config["max_len"],
            "length_penalty": run_config["length_penalty"],
            "no_repeat_ngram": run_config["no_repeat_ngram"],
        }
        loss = evaluate_caption_loss(
            decoder, CaptionFeatureDataset(cache, captions, vocabulary, max_len=run_config["max_len"]),
            batch_size=args.batch_size, device=device,
        )
        predictions = generate_captions(
            decoder, CaptionFeatureDataset(cache, captions, vocabulary, mode="images"), vocabulary,
            batch_size=args.batch_size, device=device, **decoding,
        )

        checkpoint = Path(args.checkpoint)
        summary = {
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": checkpoint.with_name(checkpoint.name + ".sha256").read_text(encoding="ascii").strip(),
            "decoder": payload["decoder"]["name"],
            "split": split,
            "num_images": len(predictions),
            "loss": loss,
            "decoding": decoding,
        }
        output_dir = Path(args.output_dir or checkpoint.parent)
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"captions_{split}_beam{decoding['beam_size']}.json"
        output.write_text(json.dumps({**summary, "predictions": predictions}, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
        print(json.dumps({**summary, "output": str(output)}, allow_nan=False))
        return 0

    def predict(self, args: argparse.Namespace) -> int:
        raise ValueError("caption predict is not available yet: it needs the frozen tiny.pt encoder location")


register_task("caption", CaptionTask())

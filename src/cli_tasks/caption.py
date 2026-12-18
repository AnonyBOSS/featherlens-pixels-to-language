"""Task 3 image captioning commands for ``python -m src.cli ... --task caption``.

``train`` reads a caption YAML config (``configs/caption_*.yaml``); ``evaluate``
and ``predict`` need only a checkpoint, because training stores the data and
decoding settings inside it. For a checkpoint without them, the settings come
from ``configs/caption_{decoder}.yaml``. ``train`` and ``evaluate`` work on the
cached frozen-encoder features; ``predict`` runs the same encoder on a new image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

from src.cli_tasks import enforce_official_test_guard, register_task
from src.data.captioning import (
    CaptionFeatureDataset,
    CaptionVocabulary,
    build_caption_vocabulary,
    load_spatial_cache,
    load_split_captions,
)
from src.data.image_io import load_rgb
from src.data.transforms import classification_transform
from src.evaluation.caption_metrics import evaluate_captions, sentence_rouge_l
from src.models.backbone import ConvNeXtBackbone
from src.training.caption_trainer import (
    build_caption_decoder,
    evaluate_caption_loss,
    generate_captions,
    load_caption_checkpoint,
    load_caption_run_config,
    train_caption_decoder,
)

__all__ = ["ENCODER_CHECKPOINT", "ENCODER_SHA256", "CaptionTask"]

# The frozen ConvNeXt-Tiny that exported the feature caches. Its SHA-256 is
# pinned because a decoder only understands features from this exact encoder.
ENCODER_CHECKPOINT = Path("classifier/tiny.pt")
ENCODER_SHA256 = "98731eaf05477d5b928bb78d8e8e627c5b7c094e6c60ecde8c2c7351cc00409d"
CONFIG_DIR = Path("configs")


def _device(requested: str | None) -> torch.device:
    return torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))


def _load_cache(run_config: dict[str, Any], partition: str) -> dict[str, Any]:
    path = Path(run_config["cache_dir"]) / f"spatial_{partition}_{run_config['image_size']}.pt"
    return load_spatial_cache(
        path, split=partition, size=run_config["image_size"],
        expected_sha256=run_config["cache_sha256"][partition],
    )


def _load_trained(args: argparse.Namespace, device: torch.device) -> tuple[Any, CaptionVocabulary, dict[str, Any]]:
    """Load ``--checkpoint``; its payload always has a ``run_config`` with data and decoding settings."""
    if args.checkpoint is None:
        raise ValueError("this caption command needs --checkpoint")
    decoder, vocabulary, payload = load_caption_checkpoint(args.checkpoint, device=device)
    if payload["run_config"] is None:
        config_path = CONFIG_DIR / f"caption_{payload['decoder']['name']}.yaml"
        print(f"checkpoint has no run settings; using data and decoding from {config_path}", file=sys.stderr)
        run_config = load_caption_run_config(config_path).to_dict()
        payload["run_config"] = {**run_config, "max_len": decoder.config.max_len}
    return decoder, vocabulary, payload


def _decoding_options(
    run_config: dict[str, Any], beam_size: int | None, length_penalty: float | None = None
) -> dict[str, Any]:
    """The checkpoint's saved decoding settings, with ``--beam-size`` / ``--length-penalty`` on top.

    The GUI uses the same rule, so both give the same caption for the same checkpoint.
    """
    if length_penalty is not None and length_penalty < 0:
        raise ValueError(f"--length-penalty must be >= 0, got {length_penalty}")
    return {
        "beam_size": run_config["beam_size"] if beam_size is None else beam_size,
        "max_len": run_config["max_len"],
        "length_penalty": run_config["length_penalty"] if length_penalty is None else float(length_penalty),
        "no_repeat_ngram": run_config["no_repeat_ngram"],
    }


def _encode_image(path: Path, image_size: int, device: torch.device) -> torch.Tensor:
    """Return ``[1, L, 768]`` features made the same way as the training caches."""
    if not ENCODER_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"frozen encoder not found: put tiny.pt and tiny.pt.sha256 in {ENCODER_CHECKPOINT.parent}/"
        )
    with load_rgb({"path": path}) as image:
        pixels = classification_transform(training=False, image_size=image_size, geometry="fit")(image)
    backbone = ConvNeXtBackbone(ENCODER_CHECKPOINT, device=device, expected_sha256=ENCODER_SHA256)
    with torch.no_grad():
        features = backbone.forward_spatial_tokens(pixels.unsqueeze(0).to(device))
    return features.half().float()  # the caches are float16, so round the same way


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
        """Score a checkpoint on ``--partition`` with the loss, BLEU-1..4 and ROUGE-L.

        Writes ``captions_{split}_beam{k}_metrics.json`` and, one row per image,
        ``captions_{split}_beam{k}_predictions.jsonl`` (with ``_lp{lp}`` added when
        ``--length-penalty`` overrides the checkpoint's saved value).
        """
        enforce_official_test_guard(args.split, getattr(args, "allow_official_test", False))
        device = _device(args.device)
        decoder, vocabulary, payload = _load_trained(args, device)
        run_config = payload["run_config"]

        split = args.split
        prepared_dir = Path(args.prepared_dir or run_config["prepared_dir"])
        captions = load_split_captions(prepared_dir, split)
        cache = _load_cache(run_config, split)
        decoding = _decoding_options(run_config, args.beam_size, getattr(args, "length_penalty", None))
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
            **evaluate_captions([row["caption"] for row in predictions], [row["references"] for row in predictions]),
            "decoding": decoding,
        }
        rows = [
            {
                "source_row": row["image_id"],  # cache image IDs are rows of the official source split
                "partition": split,
                "beam_size": decoding["beam_size"],
                "length_penalty": decoding["length_penalty"],
                "hypothesis": row["caption"],
                "references": row["references"],
                "rouge_l": sentence_rouge_l(row["caption"], row["references"])["rouge_l"],
            }
            for row in predictions
        ]
        output_dir = Path(args.output_dir or checkpoint.parent)
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"captions_{split}_beam{decoding['beam_size']}"
        if getattr(args, "length_penalty", None) is not None:  # keep the default-setting files apart
            prefix += f"_lp{decoding['length_penalty']:g}"
        metrics_path = output_dir / f"{prefix}_metrics.json"
        predictions_path = output_dir / f"{prefix}_predictions.jsonl"
        metrics_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        predictions_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
        print(json.dumps({**summary, "metrics_path": str(metrics_path), "predictions_path": str(predictions_path)},
                         allow_nan=False))
        return 0

    def predict(self, args: argparse.Namespace) -> int:
        """Caption ``--image`` with a checkpoint and the frozen encoder, and print the result as JSON."""
        if getattr(args, "output", None) is not None:
            raise ValueError("caption predict prints the caption and does not support --output")
        device = _device(args.device)
        decoder, vocabulary, payload = _load_trained(args, device)
        run_config = payload["run_config"]
        decoding = _decoding_options(run_config, args.beam_size, getattr(args, "length_penalty", None))

        features = _encode_image(Path(args.image), run_config["image_size"], device)
        token_ids = decoder.generate(features, **decoding)
        print(json.dumps({
            "image": str(args.image),
            "checkpoint": Path(args.checkpoint).name,
            "decoder": payload["decoder"]["name"],
            "decoding": decoding,
            "caption": vocabulary.decode(token_ids[0].cpu()),
        }, allow_nan=False))
        return 0


register_task("caption", CaptionTask())

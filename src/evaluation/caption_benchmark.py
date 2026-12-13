"""Zero-shot BLIP captioning benchmark over prepared CUB-200-2011 splits."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Protocol, runtime_checkable

from PIL import Image, ImageOps
import torch

from src.cli_tasks import enforce_official_test_guard
from src.data.captioning import clean_caption
from src.data.image_io import _normalize_rgb, load_rgb
from src.data.preparation import load_classification_manifest
from src.data.source import load_cub_split
from src.evaluation.caption_metrics import evaluate_captions, sentence_rouge_l

__all__ = [
    "BlipBenchmarkConfig",
    "BlipCaptionGenerator",
    "CaptionBatchGenerator",
    "main",
    "run_blip_benchmark",
]

_PARTITIONS = ("train", "val", "test")


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class BlipBenchmarkConfig:
    """Validated settings for zero-shot BLIP caption generation."""

    model_id: str = "Salesforce/blip-image-captioning-base"
    batch_size: int = 16
    max_new_tokens: int = 36
    num_beams: int = 3
    device: str = "auto"
    max_samples: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        _positive_int(self.batch_size, "batch_size")
        _positive_int(self.max_new_tokens, "max_new_tokens")
        _positive_int(self.num_beams, "num_beams")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        if self.device != "auto":
            try:
                torch.device(self.device)
            except (RuntimeError, TypeError) as error:
                raise ValueError(f"invalid device {self.device!r}") from error
        if self.max_samples is not None:
            _positive_int(self.max_samples, "max_samples")

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class CaptionBatchGenerator(Protocol):
    """Minimal batch image-to-caption interface for BLIP benchmarking and tests."""

    def generate_batch(self, images: Sequence[Image.Image]) -> list[str]:
        """Generate one caption string per image in ``images``."""
        ...


def _import_blip_classes() -> tuple[Any, Any]:
    try:
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except ImportError as error:
        raise ImportError(
            "BLIP benchmark requires optional benchmark dependencies. "
            "Install them with: pip install -r requirements-benchmarks.txt"
        ) from error
    return BlipProcessor, BlipForConditionalGeneration


def _to_rgb(image: Image.Image) -> Image.Image:
    if not isinstance(image, Image.Image):
        raise TypeError("images must contain PIL.Image.Image instances")
    with ImageOps.exif_transpose(image) as oriented:
        return _normalize_rgb(oriented)


class BlipCaptionGenerator:
    """Lazy-loading Hugging Face BLIP image captioning generator."""

    def __init__(
        self,
        config: BlipBenchmarkConfig | None = None,
        *,
        processor: Any = None,
        model: Any = None,
    ) -> None:
        self.config = config or BlipBenchmarkConfig()
        if not isinstance(self.config, BlipBenchmarkConfig):
            raise TypeError("config must be a BlipBenchmarkConfig")
        self.device = self.config.resolve_device()

        if processor is None or model is None:
            blip_processor_cls, blip_model_cls = _import_blip_classes()
            if processor is None:
                processor = blip_processor_cls.from_pretrained(self.config.model_id)
            if model is None:
                model = blip_model_cls.from_pretrained(self.config.model_id)

        self.processor = processor
        self.model = model.to(self.device)
        self.model.eval()

    def generate_batch(self, images: Sequence[Image.Image]) -> list[str]:
        if not images:
            return []
        rgb_images: list[Image.Image] = []
        try:
            for image in images:
                rgb_images.append(_to_rgb(image))
            with torch.inference_mode():
                encoded = self.processor(images=rgb_images, return_tensors="pt")
                model_inputs = {
                    key: value.to(self.device) if hasattr(value, "to") else value
                    for key, value in encoded.items()
                }
                output_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    num_beams=self.config.num_beams,
                )
                decoded = self.processor.batch_decode(
                    output_ids, skip_special_tokens=True
                )
                return [str(text).strip() for text in decoded]
        finally:
            for rgb in rgb_images:
                rgb.close()


def _extract_source_rgb(source: Any, source_row: int) -> Image.Image:
    raw = source.dataset[source_row]
    image_ref = raw["image"]
    if isinstance(image_ref, Image.Image):
        return _to_rgb(image_ref)
    return load_rgb(image_ref)


def _align_partition_records(
    prepared_dir: str | Path,
    partition: str,
    *,
    source: Any = None,
    manifest_rows: Sequence[Mapping[str, Any]] | None = None,
    max_samples: int | None = None,
) -> tuple[Any, list[tuple[int, str, tuple[str, ...]]]]:
    if manifest_rows is None:
        manifest_rows = load_classification_manifest(prepared_dir)
    rows = [row for row in manifest_rows if row.get("partition") == partition]
    if not rows:
        raise ValueError(f"no prepared rows in partition {partition}")
    if max_samples is not None:
        rows = rows[:max_samples]

    source_split = "test" if partition == "test" else "train"
    if source is None:
        source = load_cub_split(source_split)
    if source.spec.source_split != source_split:
        raise ValueError(
            f"partition {partition} needs the official {source_split} source"
        )

    records = {
        image.source_row: (image, captions)
        for image, captions in source.iter_records()
    }
    aligned: list[tuple[int, str, tuple[str, ...]]] = []
    for row in rows:
        source_row = row.get("source_row")
        if (
            isinstance(source_row, bool)
            or not isinstance(source_row, int)
            or source_row not in records
        ):
            raise ValueError(
                f"manifest source_row {source_row!r} is not in the {source_split} source"
            )
        if row.get("source_split") != source_split:
            raise ValueError(
                f"manifest row {row.get('image_id')!r} is not from the {source_split} source"
            )
        image, captions = records[source_row]
        if image.image_id != row.get("image_id"):
            raise ValueError(
                f"manifest identity disagrees with the source at row {source_row}"
            )
        cleaned_refs = tuple(
            text for text in (clean_caption(c.clean_caption) for c in captions) if text
        )
        if not cleaned_refs:
            raise ValueError(f"image {image.image_id} has no usable captions")
        aligned.append((source_row, image.image_id, cleaned_refs))
    return source, aligned


def run_blip_benchmark(
    prepared_dir: str | Path,
    partition: str = "val",
    *,
    output_dir: str | Path | None = None,
    config: BlipBenchmarkConfig | None = None,
    allow_official_test: bool = False,
    generator: CaptionBatchGenerator | None = None,
    source: Any = None,
    manifest_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run batched zero-shot BLIP captioning on one prepared CUB partition."""
    if partition not in _PARTITIONS:
        raise ValueError(f"partition must be one of {_PARTITIONS}")
    enforce_official_test_guard(partition, allow_official_test)

    cfg = config or BlipBenchmarkConfig()
    if not isinstance(cfg, BlipBenchmarkConfig):
        raise TypeError("config must be a BlipBenchmarkConfig")
    if generator is not None and not isinstance(generator, CaptionBatchGenerator):
        raise TypeError("generator must satisfy CaptionBatchGenerator")

    started = time.perf_counter()
    resolved_source, aligned = _align_partition_records(
        prepared_dir,
        partition,
        source=source,
        manifest_rows=manifest_rows,
        max_samples=cfg.max_samples,
    )
    active_generator = generator if generator is not None else BlipCaptionGenerator(cfg)

    hyps: list[str] = []
    refs: list[tuple[str, ...]] = []
    prediction_rows: list[dict[str, Any]] = []

    for start in range(0, len(aligned), cfg.batch_size):
        chunk = aligned[start : start + cfg.batch_size]
        batch_images: list[Image.Image] = []
        try:
            for source_row, _, _ in chunk:
                batch_images.append(_extract_source_rgb(resolved_source, source_row))
            batch_hyps = active_generator.generate_batch(batch_images)
        finally:
            for img in batch_images:
                img.close()

        if len(batch_hyps) != len(chunk) or any(
            not isinstance(hyp, str) for hyp in batch_hyps
        ):
            raise ValueError("generator must return one string per image in the batch")

        for (source_row, image_id, ref_group), raw_hyp in zip(chunk, batch_hyps):
            per_image_rouge = sentence_rouge_l(raw_hyp, ref_group)["rouge_l"]
            hyps.append(raw_hyp)
            refs.append(ref_group)
            prediction_rows.append(
                {
                    "source_row": source_row,
                    "image_id": image_id,
                    "partition": partition,
                    "hypothesis": raw_hyp,
                    "cleaned_hypothesis": clean_caption(raw_hyp),
                    "references": list(ref_group),
                    "rouge_l": per_image_rouge,
                }
            )

    metrics = evaluate_captions(hyps, refs)
    report: dict[str, Any] = {
        "model_id": cfg.model_id,
        "partition": partition,
        "num_samples": len(prediction_rows),
        "config": cfg.to_dict(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "metrics": metrics,
    }

    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        metrics_path = destination / f"blip_{partition}_metrics.json"
        predictions_path = destination / f"blip_{partition}_predictions.jsonl"
        report["metrics_path"] = str(metrics_path)
        report["predictions_path"] = str(predictions_path)
        metrics_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        predictions_path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                for row in prediction_rows
            ),
            encoding="utf-8",
        )

    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run zero-shot BLIP captioning benchmark on prepared CUB splits."
    )
    parser.add_argument("--prepared-dir", type=Path, default=Path("preparation"))
    parser.add_argument(
        "--partition", choices=_PARTITIONS, default="val"
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--model-id", default="Salesforce/blip-image-captioning-base"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=36)
    parser.add_argument("--num-beams", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--allow-official-test", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = BlipBenchmarkConfig(
        model_id=args.model_id,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        device=args.device,
        max_samples=args.max_samples,
    )
    report = run_blip_benchmark(
        args.prepared_dir,
        partition=args.partition,
        output_dir=args.output_dir,
        config=config,
        allow_official_test=args.allow_official_test,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

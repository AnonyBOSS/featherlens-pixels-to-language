"""ConvNeXt-Tiny multiscale backbone and FP16 spatial-feature cache export.

The backbone deliberately reuses the M1 component loader and the M1
deterministic ``fit`` preprocessing so cached tokens match evaluation pixels.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import hashlib
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
import torch
from torch import nn

from src.data.image_io import _normalize_rgb, load_rgb
from src.data.preparation import load_classification_manifest
from src.data.source import load_cub_split
from src.data.transforms import classification_transform
from src.evaluation.inference import load_component
from src.models.contracts import MultiscaleFeatures, SpatialFeatureCache
from src.models.pretrained import ModelConfig, create_pretrained_model

__all__ = ["ConvNeXtBackbone", "export_spatial_features"]

_SPLITS = ("train", "val", "test")
_OUTPUT_STRIDE = 32
_FEATURE_DIM = 768


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0")
    return value


def _validate_export_request(split: str, size: int) -> None:
    if not isinstance(split, str) or split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("size must be a positive integer")
    if size % _OUTPUT_STRIDE:
        raise ValueError(f"size must be a multiple of {_OUTPUT_STRIDE}")


class ConvNeXtBackbone(nn.Module):
    """Frozen-by-default ConvNeXt-Tiny encoder with multiscale accessors.

    ``encoder`` is torchvision's eight-entry ``features`` sequential:
    stem at 0, stages at 1/3/5/7, and downsampling at 2/4/6.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        load_weights: bool = True,
        freeze: bool = True,
        device: str | torch.device = "cpu",
        expected_sha256: str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(load_weights, bool):
            raise TypeError("load_weights must be a bool")
        if not isinstance(freeze, bool):
            raise TypeError("freeze must be a bool")

        target = torch.device(device)
        self.device = target
        self.stage_indices = (1, 3, 5, 7)
        self.feature_dims = {"s1": 96, "s2": 192, "s3": 384, "s4": 768}
        self.payload: dict[str, Any] | None = None

        if load_weights:
            if checkpoint_path is None:
                raise ValueError("checkpoint_path is required when load_weights=True")
            model, payload = load_component(
                checkpoint_path, device=device, expected_sha256=expected_sha256
            )
            if model.config.architecture != "convnext_tiny":
                raise ValueError("checkpoint must contain a convnext_tiny encoder")
            self.payload = payload
            self.model_config = model.config
        else:
            config = ModelConfig(architecture="convnext_tiny", fine_tuning="full")
            model = create_pretrained_model(config, load_weights=False, progress=False)
            model.to(target)
            self.model_config = config

        self.encoder = model.encoder
        if len(self.encoder) != 8:
            raise ValueError("convnext_tiny encoder must expose eight feature blocks")

        for parameter in self.parameters():
            parameter.requires_grad_(not freeze)
        self.train(not freeze)

    def unfreeze_stages(self, stage_indices: Sequence[int]) -> None:
        """Enable gradients for the selected ``encoder`` blocks."""
        if isinstance(stage_indices, (str, bytes)) or not isinstance(
            stage_indices, Sequence
        ):
            raise TypeError("stage_indices must be a sequence of integers")
        for index in stage_indices:
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("stage_indices must contain integers")
            if not 0 <= index < len(self.encoder):
                raise ValueError(
                    f"stage index {index} is outside 0..{len(self.encoder) - 1}"
                )
        for index in stage_indices:
            block = self.encoder[index]
            for parameter in block.parameters():
                parameter.requires_grad_(True)
            block.train(self.training)

    def train(self, mode: bool = True):
        """Set module mode while keeping fully frozen blocks in eval mode."""
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        super().train(mode)
        for block in self.encoder:
            if not any(parameter.requires_grad for parameter in block.parameters()):
                block.eval()
        return self

    def forward_multiscale(self, x: torch.Tensor) -> MultiscaleFeatures:
        """Return stage outputs at strides 4, 8, 16, and 32."""
        outputs: list[torch.Tensor] = []
        for block in self.encoder:
            x = block(x)
            outputs.append(x)
        return {
            "s1": outputs[1],
            "s2": outputs[3],
            "s3": outputs[5],
            "s4": outputs[7],
        }

    def forward_spatial_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw stage-4 tokens ``[B, (H/32)*(W/32), 768]``."""
        spatial = self.forward_multiscale(x)["s4"]
        return spatial.flatten(2).transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor) -> MultiscaleFeatures:
        return self.forward_multiscale(x)


def _make_arrow_image_loader(
    split: str,
) -> Callable[[Mapping[str, Any]], Image.Image]:
    """Open the pinned Arrow split and return its EXIF-safe RGB rows."""
    official = "test" if split == "test" else "train"
    source = load_cub_split(official)

    def load(row: Mapping[str, Any]) -> Image.Image:
        index = row.get("source_row")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < len(source.dataset)
        ):
            raise ValueError("manifest source_row is invalid for the pinned source")
        raw = source.dataset[index]
        if raw["id"] != row.get("source_id") or raw["file_name"] != row.get("file_name"):
            raise ValueError("manifest identity disagrees with the pinned source")
        return load_rgb(raw["image"])

    return load


def _prepare_rgb(image: Image.Image) -> Image.Image:
    """Apply the M1 EXIF orientation and white-backed RGB normalization."""
    if not isinstance(image, Image.Image):
        raise TypeError("image_loader must return a PIL.Image.Image")
    with ImageOps.exif_transpose(image) as oriented:
        return _normalize_rgb(oriented)


def export_spatial_features(
    split: str,
    size: int = 224,
    *,
    prepared_dir: str | Path = "preparation",
    checkpoint_path: str | Path | None = None,
    output_path: str | Path | None = None,
    batch_size: int = 64,
    num_workers: int = 0,
    device: str = "cpu",
    backbone: ConvNeXtBackbone | None = None,
    manifest_rows: Sequence[Mapping[str, Any]] | None = None,
    image_loader: Callable[[Mapping[str, Any]], Image.Image] | None = None,
) -> Path:
    """Write a ``SpatialFeatureCache`` for one prepared split.

    Rows keep manifest order. With no ``image_loader``, the pinned Hugging Face
    Arrow split is read through M1's ``load_rgb``. ``num_workers`` is accepted
    for parity with M1 loaders; Arrow rows are decoded in-process so the pinned
    source stays deterministic.

    Integer ``image_id`` values are preserved. Prepared manifests use stable
    string IDs, so the validated integer ``source_row`` is used as the cache ID
    in that case.
    """
    _validate_export_request(split, size)
    _positive_int(batch_size, "batch_size")
    _non_negative_int(num_workers, "num_workers")

    if manifest_rows is None:
        rows = [
            dict(row)
            for row in load_classification_manifest(prepared_dir)
            if row.get("partition") == split
        ]
    else:
        rows = [dict(row) for row in manifest_rows]
    if not rows:
        raise ValueError(f"no prepared rows in partition {split}")

    image_ids: list[int] = []
    for row in rows:
        image_id = row.get("image_id")
        if isinstance(image_id, int) and not isinstance(image_id, bool):
            image_ids.append(image_id)
            continue
        source_row = row.get("source_row")
        if isinstance(source_row, bool) or not isinstance(source_row, int):
            raise ValueError(
                "every manifest row must contain an integer image_id or source_row"
            )
        image_ids.append(source_row)

    if backbone is None:
        backbone = ConvNeXtBackbone(
            checkpoint_path=checkpoint_path,
            load_weights=True,
            freeze=True,
            device=device,
        )
    backbone.eval()

    if image_loader is None:
        image_loader = _make_arrow_image_loader(split)
        owns_images = True
    else:
        owns_images = False

    transform = classification_transform(
        training=False, image_size=size, geometry="fit"
    )

    def transform_row(row: Mapping[str, Any]) -> torch.Tensor:
        image = image_loader(row)
        try:
            if not isinstance(image, Image.Image):
                raise TypeError("image_loader must return a PIL.Image.Image")
            if owns_images:
                tensor = transform(image)
            else:
                rgb = _prepare_rgb(image)
                try:
                    tensor = transform(rgb)
                finally:
                    rgb.close()
        finally:
            if owns_images and isinstance(image, Image.Image):
                image.close()
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.ndim != 3
            or tuple(tensor.shape) != (3, size, size)
        ):
            raise ValueError(
                "classification transform must return a (3, size, size) tensor"
            )
        return tensor

    try:
        target_device = next(backbone.parameters()).device
    except StopIteration:
        target_device = torch.device(device)

    tokens_per_image = (size // _OUTPUT_STRIDE) ** 2
    features = torch.empty(
        (len(rows), tokens_per_image, _FEATURE_DIM), dtype=torch.float16
    )
    batch: list[torch.Tensor] = []
    offset = 0

    with torch.inference_mode():
        for index, row in enumerate(rows):
            try:
                batch.append(transform_row(row))
            except Exception as error:
                raise RuntimeError(
                    f"Spatial export read failed for image {row.get('image_id')!r}: "
                    f"{error}"
                ) from error
            if len(batch) == batch_size or index == len(rows) - 1:
                images = torch.stack(batch).to(target_device)
                tokens = backbone.forward_spatial_tokens(images)
                if (
                    tokens.ndim != 3
                    or tuple(tokens.shape[1:]) != (tokens_per_image, _FEATURE_DIM)
                ):
                    raise ValueError(
                        "backbone returned an unexpected spatial token shape"
                    )
                features[offset : offset + len(batch)] = tokens.detach().to(
                    device="cpu", dtype=torch.float16
                )
                offset += len(batch)
                batch.clear()

    if offset != len(rows):
        raise RuntimeError("spatial export did not process every manifest row")

    payload: SpatialFeatureCache = {
        "features": features,
        "image_ids": image_ids,
        "split": split,
        "size": size,
        "feature_dim": _FEATURE_DIM,
    }
    destination = (
        Path(output_path)
        if output_path is not None
        else Path("outputs/cache") / f"spatial_{split}_{size}.pt"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return destination


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export ConvNeXt-Tiny FP16 spatial-feature caches."
    )
    parser.add_argument(
        "--splits", nargs="+", choices=_SPLITS, default=list(_SPLITS)
    )
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--prepared-dir", default="preparation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="outputs/cache")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser


def _main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.size <= 0 or args.size % _OUTPUT_STRIDE:
        parser.error(f"--size must be a positive multiple of {_OUTPUT_STRIDE}")
    if args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    if args.num_workers < 0:
        parser.error("--num-workers must be an integer >= 0")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    backbone = ConvNeXtBackbone(
        checkpoint_path=args.checkpoint,
        load_weights=True,
        freeze=True,
        device=args.device,
    )

    checksum_lines: list[str] = []
    for split in args.splits:
        path = export_spatial_features(
            split,
            args.size,
            prepared_dir=args.prepared_dir,
            checkpoint_path=args.checkpoint,
            output_path=output_dir / f"spatial_{split}_{args.size}.pt",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            backbone=backbone,
        )
        rows = [
            row
            for row in load_classification_manifest(args.prepared_dir)
            if row.get("partition") == split
        ]
        shape = (len(rows), (args.size // _OUTPUT_STRIDE) ** 2, _FEATURE_DIM)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        size_mb = path.stat().st_size / (1024 * 1024)
        print(
            f"{path.name}: shape={shape} dtype=torch.float16 "
            f"size={size_mb:.2f} MB sha256={digest}"
        )
        checksum_lines.append(f"{digest}  {path.name}")

    (output_dir / "SHA256SUMS.txt").write_text(
        "\n".join(checksum_lines) + "\n", encoding="ascii"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

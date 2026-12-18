"""Pure-PyTorch D65 sRGB <-> CIE Lab conversion and sample prep for colorization."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

# From src/data/image_io.py (M1): opens a dataset image safely as EXIF-corrected RGB PIL.Image
from .image_io import load_rgb

# From src/data/source.py (M1): holds the pinned HuggingFace CUB split and dataset metadata
from .source import CubSource, _SOURCES

# From src/models/contracts.py (Ahmed): resizes/centers an image onto a white square
# and returns (canvas_pil, boolean_content_mask, content_box) matching M1 geometry.
from src.models.contracts import fit_and_pad_with_mask

# From src/data/transforms.py (M1): pinned ImageNet RGB mean and std ((R,G,B), (R,G,B)).
from .transforms import IMAGENET_NORMALIZATION

# Standard CIE Lab threshold constants (where the cube-root curve switches to linear)
_LAB_EPSILON = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0

# D65 standard daylight white point (X_n, Y_n, Z_n)
_WHITE_X, _WHITE_Y, _WHITE_Z = 0.95047, 1.00000, 1.08883

# Reshape ImageNet mean/std from [3] -> [3, 1, 1] so they broadcast over [3, H, W]
_IMAGENET_MEAN = torch.tensor(IMAGENET_NORMALIZATION[0], dtype=torch.float32).view(3, 1, 1)
_IMAGENET_STD = torch.tensor(IMAGENET_NORMALIZATION[1], dtype=torch.float32).view(3, 1, 1)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert an sRGB tensor in [0, 1] with shape [..., 3, H, W] to CIE Lab.

    Returns a tensor of the same shape where:
      - channel 0 is L* (lightness, in [0, 100])
      - channel 1 is a* (green to red, roughly [-86, +98])
      - channel 2 is b* (blue to yellow, roughly [-108, +95])
    """
    if rgb.ndim < 3 or rgb.shape[-3] != 3:
        raise ValueError("rgb must have shape [..., 3, H, W]")

    # 1. Undo sRGB gamma curve to get physically linear light values
    rgb = rgb.clamp(0.0, 1.0)
    linear = torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        torch.pow((rgb + 0.055) / 1.055, 2.4),
    )

    # 2. Convert linear RGB -> CIE XYZ (using standard D65 matrix)
    r = linear[..., 0, :, :]
    g = linear[..., 1, :, :]
    b = linear[..., 2, :, :]

    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    # 3. Divide by daylight white point, then apply Lab nonlinear compression
    xyz = torch.stack((x / _WHITE_X, y / _WHITE_Y, z / _WHITE_Z), dim=-3)
    f_xyz = torch.where(
        xyz > _LAB_EPSILON,
        torch.pow(xyz.clamp(min=_LAB_EPSILON), 1.0 / 3.0),
        (_LAB_KAPPA * xyz + 16.0) / 116.0,
    )

    fx = f_xyz[..., 0, :, :]
    fy = f_xyz[..., 1, :, :]
    fz = f_xyz[..., 2, :, :]

    # 4. Compute L*, a*, b*
    l_chan = 116.0 * fy - 16.0
    a_chan = 500.0 * (fx - fy)
    b_chan = 200.0 * (fy - fz)
    return torch.stack((l_chan, a_chan, b_chan), dim=-3)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert a CIE Lab tensor with shape [..., 3, H, W] back to sRGB in [0, 1]."""
    if lab.ndim < 3 or lab.shape[-3] != 3:
        raise ValueError("lab must have shape [..., 3, H, W]")

    l_chan = lab[..., 0, :, :]
    a_chan = lab[..., 1, :, :]
    b_chan = lab[..., 2, :, :]

    # 1. Reverse Lab equations back to normalized XYZ
    fy = (l_chan + 16.0) / 116.0
    fx = fy + a_chan / 500.0
    fz = fy - b_chan / 200.0
    f_xyz = torch.stack((fx, fy, fz), dim=-3)

    xyz = torch.where(
        f_xyz > (6.0 / 29.0),
        torch.pow(f_xyz, 3.0),
        (116.0 * f_xyz - 16.0) / _LAB_KAPPA,
    )

    x = xyz[..., 0, :, :] * _WHITE_X
    y = xyz[..., 1, :, :] * _WHITE_Y
    z = xyz[..., 2, :, :] * _WHITE_Z

    # 2. Convert CIE XYZ -> linear RGB (inverse D65 matrix)
    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    linear = torch.stack((r_lin, g_lin, b_lin), dim=-3).clamp(min=0.0)

    # 3. Re-apply sRGB gamma curve and clamp to [0, 1]
    srgb = torch.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * torch.pow(linear, 1.0 / 2.4) - 0.055,
    )
    return srgb.clamp(0.0, 1.0)


def prepare_colorization_sample(
    img: Image.Image, *, image_size: int = 224, horizontal_flip: bool = False
) -> dict[str, torch.Tensor]:
    """Turn one RGB PIL image into model inputs, Lab ab targets, and content mask.

    Returns a dict with:
      - encoder_input: [3, H, W] ImageNet-normalized grayscale for ConvNeXtBackbone
      - l_norm:        [1, H, W] grayscale lightness in [0, 1] for High-Res L skip
      - ab_target:     [2, H, W] scaled (a*, b*) / 128.0 strictly inside (-1, 1)
      - content_mask:  [1, H, W] 1.0 on real photo pixels, 0.0 on white padding
    """
    # Called from src/models/contracts.py:
    # Pads the image to (image_size x image_size) over white and gives mask_np (True on photo, False on white border).
    canvas, mask_np, _ = fit_and_pad_with_mask(img, size=image_size)

    # Flip both the image and its mask left-to-right together so they stay aligned
    if horizontal_flip:
        canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask_np = np.ascontiguousarray(mask_np[:, ::-1])

    # Convert PIL uint8 (H, W, 3) in [0, 255] -> float32 PyTorch tensor (3, H, W) in [0, 1]
    rgb_np = np.asarray(canvas, dtype=np.float32) / 255.0
    rgb = torch.from_numpy(rgb_np).permute(2, 0, 1).contiguous()

    # Convert [3, H, W] sRGB into CIE Lab [L*, a*, b*]
    lab = rgb_to_lab(rgb)
    l_norm = (lab[0:1] / 100.0).clamp(0.0, 1.0)
    ab_target = lab[1:3] / 128.0

    # Replicate L to 3 channels and normalize with _IMAGENET_MEAN / _IMAGENET_STD (from src/data/transforms.py)
    encoder_input = (l_norm.repeat(3, 1, 1) - _IMAGENET_MEAN) / _IMAGENET_STD
    content_mask = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0)

    return {
        "encoder_input": encoder_input,
        "l_norm": l_norm,
        "ab_target": ab_target,
        "content_mask": content_mask,
    }


class CubColorizationDataset(Dataset):
    """PyTorch Dataset that turns a prepared CUB split into Lab colorization samples."""

    def __init__(
        self,
        source: CubSource,
        manifest: Sequence[Mapping[str, Any]],
        *,
        partition: str,
        image_size: int = 224,
        training: bool = False,
        flip_prob: float = 0.5,
    ) -> None:
        if partition not in ("train", "val", "test"):
            raise ValueError("partition must be train, val, or test")
        official = "test" if partition == "test" else "train"
        if source.spec != _SOURCES[official]:
            raise ValueError("Partition requires the matching pinned official source")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("image_size must be a positive integer")
        if not 0.0 <= flip_prob <= 1.0:
            raise ValueError("flip_prob must be in [0, 1]")

        # Keep only rows belonging to this split (train/val/test) that passed M1 integrity checks
        selected = [
            dict(row)
            for row in manifest
            if row.get("partition") == partition and row.get("eligible") is True
        ]
        if not selected:
            raise ValueError(f"No prepared rows in partition {partition}")

        self.source = source
        self.partition = partition
        self.image_size = image_size
        self.training = training
        self.flip_prob = flip_prob
        self.rows = tuple(sorted(selected, key=lambda row: row["source_row"]))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        raw = self.source.dataset[row["source_row"]]

        # Horizontal flip ONLY during training (never during val/test)
        do_flip = self.training and random.random() < self.flip_prob

        # Called from src/data/image_io.py: loads image cleanly in RGB mode
        with load_rgb(raw["image"]) as rgb:
            tensors = prepare_colorization_sample(
                rgb, image_size=self.image_size, horizontal_flip=do_flip
            )
        return {**tensors, "image_id": row["image_id"]}


def _seed_worker(worker_id: int) -> None:
    """Keep Python and NumPy RNG reproducible across DataLoader worker processes."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_colorization_loaders(
    datasets: Mapping[str, Dataset],
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool = False,
) -> dict[str, DataLoader]:
    """Wrap train/val/test colorization datasets into deterministic PyTorch DataLoaders."""
    offsets = {"train": 0, "val": 1, "test": 2}
    if not datasets:
        raise ValueError("Supply one or more named train/val/test datasets")
    loaders: dict[str, DataLoader] = {}
    for partition, dataset in datasets.items():
        if partition not in offsets:
            raise ValueError("Partitions must be train, val, or test")
        generator = torch.Generator().manual_seed(seed + offsets[partition])
        loaders[partition] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(partition == "train"),  # Shuffle train only; keep val/test deterministic
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
            generator=generator,
            worker_init_fn=_seed_worker,
        )
    return loaders


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def colorization_cache_ids(manifest: Sequence[Mapping[str, Any]], partition: str) -> list[str]:
    """Image IDs a ``color_{partition}`` cache must hold, in cache order."""
    rows = sorted(
        (r for r in manifest if r.get("partition") == partition and r.get("eligible") is True),
        key=lambda r: r["source_row"],
    )
    return [r["image_id"] for r in rows]


class CachedColorizationDataset(Dataset):
    """Fast RAM-cached dataset holding pre-padded uint8 RGB images and boolean masks.

    A stale or corrupt cache is never used silently: if a ``.sha256`` sidecar
    exists (written by :func:`export_colorization_cache`) the file must match it,
    and ``expected_image_ids`` / ``image_size``, when given, must match the cache.
    """

    def __init__(
        self,
        cache_path: str | Path,
        *,
        expected_image_ids: Sequence[str] | None = None,
        image_size: int | None = None,
    ) -> None:
        path = Path(cache_path)
        sidecar = path.with_name(path.name + ".sha256")
        if sidecar.is_file():
            expected = sidecar.read_text(encoding="ascii").split()[0]
            if _file_sha256(path) != expected:
                raise ValueError(f"{path} does not match {sidecar.name}; delete the cache to rebuild it")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.rgb_u8: torch.Tensor = payload["rgb_u8"]
        self.content_mask: torch.Tensor = payload["content_mask"]
        self.image_ids: list[str] = list(payload["image_ids"])
        if expected_image_ids is not None and self.image_ids != list(expected_image_ids):
            raise ValueError(f"{path} holds different images than the manifest; delete the cache to rebuild it")
        if image_size is not None and tuple(self.rgb_u8.shape[-2:]) != (image_size, image_size):
            raise ValueError(f"{path} was built for {tuple(self.rgb_u8.shape[-2:])}, not {image_size}px")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "rgb_u8": self.rgb_u8[index],
            "content_mask": self.content_mask[index],
            "image_id": self.image_ids[index],
        }


def export_colorization_cache(
    source: CubSource,
    manifest: Sequence[Mapping[str, Any]],
    *,
    partition: str,
    image_size: int = 224,
    output_path: str | Path,
) -> Path:
    """Decode, fit, and pad all images in a split once into a compact uint8 .pt file."""
    destination = Path(output_path)
    if destination.is_file():
        return destination

    if partition not in ("train", "val", "test"):
        raise ValueError("partition must be train, val, or test")
    official = "test" if partition == "test" else "train"
    if source.spec != _SOURCES[official]:
        raise ValueError("Partition requires the matching pinned official source")

    rows = sorted(
        (dict(r) for r in manifest if r.get("partition") == partition and r.get("eligible") is True),
        key=lambda r: r["source_row"],
    )
    if not rows:
        raise ValueError(f"No prepared rows in partition {partition}")

    n = len(rows)
    print(f"Building {partition} image cache ({n} images) -> {destination}...", flush=True)
    rgb_u8 = torch.empty((n, 3, image_size, image_size), dtype=torch.uint8)
    masks = torch.empty((n, 1, image_size, image_size), dtype=torch.bool)
    image_ids: list[str] = []

    for i, row in enumerate(rows):
        raw = source.dataset[row["source_row"]]
        with load_rgb(raw["image"]) as img:
            canvas, mask_np, _ = fit_and_pad_with_mask(img, size=image_size)
        arr = np.asarray(canvas, dtype=np.uint8)
        rgb_u8[i] = torch.from_numpy(arr).permute(2, 0, 1)
        masks[i, 0] = torch.from_numpy(mask_np)
        image_ids.append(row["image_id"])

    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"rgb_u8": rgb_u8, "content_mask": masks, "image_ids": image_ids},
        destination,
    )
    sidecar = destination.with_name(destination.name + ".sha256")
    sidecar.write_text(f"{_file_sha256(destination)}  {destination.name}\n", encoding="ascii")
    return destination


def prepare_colorization_batch(
    batch: Mapping[str, Any],
    *,
    device: torch.device,
    training: bool = False,
    flip_prob: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Move a batch to device, computing Lab inputs/targets on GPU if cached uint8."""
    if "encoder_input" in batch:
        return {
            "encoder_input": batch["encoder_input"].to(device, non_blocking=True),
            "l_norm": batch["l_norm"].to(device, non_blocking=True),
            "ab_target": batch["ab_target"].to(device, non_blocking=True),
            "content_mask": batch["content_mask"].to(device, non_blocking=True),
        }

    rgb = batch["rgb_u8"].to(device, non_blocking=True).float() / 255.0
    mask = batch["content_mask"].to(device, non_blocking=True).float()

    if training and flip_prob > 0.0:
        flip = torch.rand((rgb.shape[0], 1, 1, 1), device=device) < flip_prob
        rgb = torch.where(flip, rgb.flip(-1), rgb)
        mask = torch.where(flip, mask.flip(-1), mask)

    lab = rgb_to_lab(rgb)
    l_norm = (lab[:, 0:1] / 100.0).clamp(0.0, 1.0)
    ab_target = lab[:, 1:3] / 128.0
    mean = _IMAGENET_MEAN.to(device=device).unsqueeze(0)
    std = _IMAGENET_STD.to(device=device).unsqueeze(0)
    encoder_input = (l_norm.repeat(1, 3, 1, 1) - mean) / std
    return {
        "encoder_input": encoder_input,
        "l_norm": l_norm,
        "ab_target": ab_target,
        "content_mask": mask,
    }




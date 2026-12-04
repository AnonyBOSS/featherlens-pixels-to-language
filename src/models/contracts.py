"""Frozen Milestone 2 contracts shared by models, CLI tasks, and tests.

The padding geometry deliberately delegates to the M1 ``_FitAndPad`` and
``_normalize_rgb`` implementations so masks and pixels stay identical.
"""
from __future__ import annotations

import argparse
import math
from typing import Any, Protocol, TypedDict, runtime_checkable

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

from src.data.image_io import _normalize_rgb
from src.data.transforms import _FitAndPad

__all__ = [
    "ArgumentRegistrar",
    "BaseCaptionDecoder",
    "DummyCaptionDecoder",
    "MultiscaleFeatures",
    "SpatialFeatureCache",
    "TaskHandler",
    "fit_and_pad_with_mask",
    "make_dummy_multiscale_features",
    "make_dummy_spatial_cache",
    "register_task_arguments",
]


class MultiscaleFeatures(TypedDict):
    """Four spatial feature maps returned by the shared backbone."""

    s1: torch.Tensor
    s2: torch.Tensor
    s3: torch.Tensor
    s4: torch.Tensor


class SpatialFeatureCache(TypedDict):
    """Cached spatial tokens for one prepared split."""

    features: torch.Tensor
    image_ids: list[int]
    split: str
    size: int
    feature_dim: int


def fit_and_pad_with_mask(
    img: Image.Image, size: int = 224
) -> tuple[Image.Image, np.ndarray, tuple[int, int, int, int]]:
    """Return the M1 white-padded canvas, its content mask, and content box.

    The image is first made EXIF-safe and RGB over white. Scaling, half-up
    rounding, bilinear resampling, centering, and the white canvas then match
    ``src.data.transforms._FitAndPad`` exactly.

    The mask is ``True`` on the pasted content ``[y0:y0+h, x0:x0+w]`` and
    ``False`` on padding. The box is ``(x0, y0, w, h)``.
    """
    if not isinstance(img, Image.Image):
        raise TypeError("img must be a PIL.Image.Image")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("size must be a positive integer")

    with ImageOps.exif_transpose(img) as oriented:
        with _normalize_rgb(oriented) as rgb:
            canvas = _FitAndPad(size)(rgb)
            scale = size / max(rgb.size)
            width = max(1, min(size, math.floor(rgb.width * scale + 0.5)))
            height = max(1, min(size, math.floor(rgb.height * scale + 0.5)))
            x0 = (size - width) // 2
            y0 = (size - height) // 2
            mask = np.zeros((size, size), dtype=bool)
            mask[y0 : y0 + height, x0 : x0 + width] = True

    return canvas, mask, (x0, y0, width, height)


@runtime_checkable
class BaseCaptionDecoder(Protocol):
    """Minimal decoder interface consumed by the captioning pipeline."""

    def forward(
        self,
        feats: torch.Tensor,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return logits with shape ``[B, T, V]``."""
        ...

    def generate(
        self, feats: torch.Tensor, beam_size: int = 1, **kwargs: Any
    ) -> torch.Tensor:
        """Return token IDs with shape ``[B, T_gen]``."""
        ...


@runtime_checkable
class TaskHandler(Protocol):
    """One modular CLI task.

    Implementations may additionally provide ``register_arguments(parser)``;
    use :func:`register_task_arguments` so that hook stays optional.
    """

    name: str

    def train(self, args: argparse.Namespace) -> int:
        """Run task training and return a process exit code."""
        ...

    def evaluate(self, args: argparse.Namespace) -> int:
        """Run task evaluation and return a process exit code."""
        ...

    def predict(self, args: argparse.Namespace) -> int:
        """Run task prediction and return a process exit code."""
        ...


@runtime_checkable
class ArgumentRegistrar(Protocol):
    """Optional task hook for adding task-specific argparse arguments."""

    def register_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add this task's arguments to its subparser."""
        ...


def register_task_arguments(
    handler: TaskHandler, parser: argparse.ArgumentParser
) -> None:
    """Call a handler's optional ``register_arguments`` hook, if present."""
    hook = getattr(handler, "register_arguments", None)
    if hook is None:
        return
    if not callable(hook):
        raise TypeError("register_arguments must be callable")
    hook(parser)


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def make_dummy_multiscale_features(
    batch_size: int = 2,
    image_size: int = 224,
    device: str | torch.device = "cpu",
) -> MultiscaleFeatures:
    """Create finite dummy feature maps with the frozen M2 channel layout."""
    _positive_int(batch_size, "batch_size")
    _positive_int(image_size, "image_size")
    if image_size % 32:
        raise ValueError("image_size must be a multiple of 32")

    target = torch.device(device)

    def feature_map(channels: int, stride: int) -> torch.Tensor:
        spatial = image_size // stride
        return torch.randn(
            (batch_size, channels, spatial, spatial),
            dtype=torch.float32,
            device=target,
        )

    return {
        "s1": feature_map(96, 4),
        "s2": feature_map(192, 8),
        "s3": feature_map(384, 16),
        "s4": feature_map(768, 32),
    }


def make_dummy_spatial_cache(
    num_images: int = 4,
    size: int = 224,
    dim: int = 768,
    split: str = "val",
) -> SpatialFeatureCache:
    """Create a float16 spatial-token cache with one-based image IDs."""
    _positive_int(num_images, "num_images")
    _positive_int(size, "size")
    _positive_int(dim, "dim")
    if size % 32:
        raise ValueError("size must be a multiple of 32")
    if not isinstance(split, str) or not split:
        raise ValueError("split must be a non-empty string")

    tokens = (size // 32) ** 2
    return {
        "features": torch.randn(
            (num_images, tokens, dim), dtype=torch.float16
        ),
        "image_ids": list(range(1, num_images + 1)),
        "split": split,
        "size": size,
        "feature_dim": dim,
    }


class DummyCaptionDecoder(nn.Module):
    """Tiny deterministic-shape decoder used by day-1 integration tests."""

    BOS_TOKEN_ID = 1
    EOS_TOKEN_ID = 2

    def __init__(
        self, vocab_size: int = 32, feature_dim: int = 768, max_len: int = 12
    ) -> None:
        super().__init__()
        _positive_int(vocab_size, "vocab_size")
        _positive_int(feature_dim, "feature_dim")
        _positive_int(max_len, "max_len")
        if max_len < 2:
            raise ValueError("max_len must be at least 2")

        self.vocab_size = vocab_size
        self.feature_dim = feature_dim
        self.max_len = max_len
        self.feature_projection = nn.Linear(feature_dim, vocab_size)
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)

    def _pool_features(self, feats: torch.Tensor) -> torch.Tensor:
        if not isinstance(feats, torch.Tensor):
            raise TypeError("feats must be a torch.Tensor")
        if feats.ndim == 3:
            if feats.shape[0] < 1 or feats.shape[1] < 1:
                raise ValueError("feats must contain at least one sample and token")
            if feats.shape[2] != self.feature_dim:
                raise ValueError("feats last dimension must match feature_dim")
            return feats.mean(dim=1)
        if feats.ndim == 2:
            if feats.shape[0] < 1 or feats.shape[1] != self.feature_dim:
                raise ValueError("feats must have shape [B, feature_dim]")
            return feats
        raise ValueError("feats must have shape [B, D] or [B, L, D]")

    def forward(
        self,
        feats: torch.Tensor,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled = self._pool_features(feats)
        if not isinstance(tokens, torch.Tensor):
            raise TypeError("tokens must be a torch.Tensor")
        if tokens.ndim != 2 or tokens.dtype != torch.int64:
            raise ValueError("tokens must be an int64 tensor with shape [B, T]")
        if tokens.shape[0] != pooled.shape[0] or tokens.shape[1] < 1:
            raise ValueError("tokens must match the feature batch and be non-empty")
        if pad_mask is not None:
            if (
                not isinstance(pad_mask, torch.Tensor)
                or pad_mask.dtype != torch.bool
                or pad_mask.shape != tokens.shape
            ):
                raise ValueError("pad_mask must be a bool tensor matching tokens")

        logits = self.feature_projection(pooled).unsqueeze(1)
        logits = logits + self.token_embedding(tokens)
        if pad_mask is not None:
            logits = logits.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return logits.float()

    @torch.no_grad()
    def generate(
        self, feats: torch.Tensor, beam_size: int = 1, **kwargs: Any
    ) -> torch.Tensor:
        pooled = self._pool_features(feats)
        if isinstance(beam_size, bool) or not isinstance(beam_size, int) or beam_size < 1:
            raise ValueError("beam_size must be a positive integer")

        tokens = torch.zeros(
            (pooled.shape[0], self.max_len),
            dtype=torch.int64,
            device=feats.device,
        )
        tokens[:, 0] = self.BOS_TOKEN_ID
        tokens[:, -1] = self.EOS_TOKEN_ID
        return tokens

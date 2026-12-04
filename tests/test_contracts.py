"""Contract tests for the frozen Milestone 2 interfaces."""
import argparse
import math

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.image_io import _normalize_rgb
from src.data.transforms import _FitAndPad
from src.models.contracts import (
    BaseCaptionDecoder,
    DummyCaptionDecoder,
    TaskHandler,
    fit_and_pad_with_mask,
    make_dummy_multiscale_features,
    make_dummy_spatial_cache,
    register_task_arguments,
)


def _image(mode: str, width: int, height: int, seed: int) -> Image.Image:
    channels = 4 if mode == "RGBA" else 3
    pixels = np.random.default_rng(seed).integers(
        0, 256, (height, width, channels), dtype=np.uint8
    )
    image = Image.fromarray(pixels)
    assert image.mode == mode
    return image


@pytest.mark.parametrize(
    ("mode", "width", "height", "seed"),
    [
        ("RGB", 500, 301, 0),
        ("RGB", 301, 500, 1),
        ("RGB", 256, 256, 2),
        ("RGBA", 320, 240, 3),
    ],
)
def test_fit_and_pad_with_mask_matches_m1(mode, width, height, seed):
    image = _image(mode, width, height, seed)
    canvas, mask, (x0, y0, w, h) = fit_and_pad_with_mask(image, 224)

    with _normalize_rgb(image) as normalized:
        expected = _FitAndPad(224)(normalized)

    try:
        assert canvas.size == (224, 224)
        assert np.array_equal(np.asarray(canvas), np.asarray(expected))
        assert mask.shape == (224, 224)
        assert mask.dtype == bool
        assert int(mask.sum()) == w * h

        scale = 224 / max(image.size)
        expected_w = max(1, min(224, math.floor(width * scale + 0.5)))
        expected_h = max(1, min(224, math.floor(height * scale + 0.5)))
        assert (w, h) == (expected_w, expected_h)
        assert (x0, y0) == ((224 - w) // 2, (224 - h) // 2)

        pixels = np.asarray(canvas)
        assert np.all(pixels[~mask] == 255)
    finally:
        expected.close()
        canvas.close()


@pytest.mark.parametrize(
    ("image_size", "spatial"),
    [(224, (56, 28, 14, 7)), (448, (112, 56, 28, 14))],
)
def test_make_dummy_multiscale_features(image_size, spatial):
    features = make_dummy_multiscale_features(batch_size=2, image_size=image_size)

    assert set(features) == {"s1", "s2", "s3", "s4"}
    for key, channels, size in zip(
        ("s1", "s2", "s3", "s4"), (96, 192, 384, 768), spatial
    ):
        tensor = features[key]
        assert tensor.shape == (2, channels, size, size)
        assert tensor.dtype == torch.float32
        assert tensor.device.type == "cpu"
        assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("image_size", [0, 1, 31, 33, 225, -32])
def test_make_dummy_multiscale_features_rejects_bad_size(image_size):
    with pytest.raises(ValueError):
        make_dummy_multiscale_features(image_size=image_size)


def test_make_dummy_spatial_cache_contract():
    cache = make_dummy_spatial_cache(num_images=4, size=224)

    assert set(cache) == {"features", "image_ids", "split", "size", "feature_dim"}
    assert cache["features"].dtype == torch.float16
    assert cache["features"].shape == (4, 49, 768)
    assert cache["image_ids"] == [1, 2, 3, 4]
    assert cache["split"] == "val"
    assert cache["size"] == 224
    assert cache["feature_dim"] == 768


def test_make_dummy_spatial_cache_custom_shape():
    cache = make_dummy_spatial_cache(
        num_images=2, size=448, dim=16, split="train"
    )

    assert cache["features"].dtype == torch.float16
    assert cache["features"].shape == (2, 196, 16)
    assert cache["image_ids"] == [1, 2]
    assert cache["split"] == "train"
    assert cache["size"] == 448
    assert cache["feature_dim"] == 16


def test_make_dummy_spatial_cache_rejects_bad_size():
    with pytest.raises(ValueError):
        make_dummy_spatial_cache(size=225)


def test_dummy_caption_decoder_is_runtime_protocol():
    assert isinstance(DummyCaptionDecoder(), BaseCaptionDecoder)


def test_dummy_caption_decoder_forward_and_generate():
    decoder = DummyCaptionDecoder()
    feats = torch.randn(2, 768)
    tokens = torch.tensor([[1, 3, 4], [1, 5, 6]], dtype=torch.int64)

    logits = decoder(feats, tokens)
    assert logits.shape == (2, 3, 32)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    logits = decoder(
        torch.randn(2, 49, 768), tokens, torch.zeros(2, 3, dtype=torch.bool)
    )
    assert logits.shape == (2, 3, 32)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    generated = decoder.generate(feats)
    assert generated.shape == (2, 12)
    assert generated.dtype == torch.int64
    assert torch.equal(generated[:, 0], torch.ones(2, dtype=torch.int64))
    assert torch.equal(generated[:, -1], torch.full((2,), 2, dtype=torch.int64))


class _DummyTask:
    name = "dummy"

    def train(self, args: argparse.Namespace) -> int:
        return 0

    def evaluate(self, args: argparse.Namespace) -> int:
        return 0

    def predict(self, args: argparse.Namespace) -> int:
        return 0


def test_task_handler_protocol_and_optional_registration():
    task = _DummyTask()
    assert isinstance(task, TaskHandler)

    parser = argparse.ArgumentParser()
    register_task_arguments(task, parser)

    class _RegisteringTask(_DummyTask):
        def register_arguments(self, parser: argparse.ArgumentParser) -> None:
            parser.add_argument("--dummy", action="store_true")

    parser = argparse.ArgumentParser()
    register_task_arguments(_RegisteringTask(), parser)
    assert parser.parse_args(["--dummy"]).dummy is True

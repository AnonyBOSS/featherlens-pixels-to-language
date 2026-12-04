"""Offline CPU tests for the ConvNeXt-Tiny backbone and spatial cache export."""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.models.backbone import ConvNeXtBackbone, export_spatial_features

CACHE_KEYS = {"features", "image_ids", "split", "size", "feature_dim"}


@pytest.fixture(scope="module")
def backbone():
    return ConvNeXtBackbone(load_weights=False, freeze=True)


@pytest.mark.parametrize(
    ("image_size", "spatial"),
    [(224, (56, 28, 14, 7)), (448, (112, 56, 28, 14))],
)
def test_forward_multiscale_shapes(backbone, image_size, spatial):
    images = torch.zeros(1, 3, image_size, image_size)
    with torch.inference_mode():
        features = backbone.forward_multiscale(images)

    assert set(features) == {"s1", "s2", "s3", "s4"}
    for key, channels, size in zip(
        ("s1", "s2", "s3", "s4"), (96, 192, 384, 768), spatial
    ):
        tensor = features[key]
        assert tensor.shape == (1, channels, size, size)
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()


@pytest.mark.parametrize(
    ("image_size", "tokens"),
    [(224, 49), (448, 196)],
)
def test_forward_spatial_tokens_shapes(backbone, image_size, tokens):
    images = torch.zeros(1, 3, image_size, image_size)
    with torch.inference_mode():
        spatial = backbone.forward_spatial_tokens(images)

    assert spatial.shape == (1, tokens, 768)
    assert spatial.dtype == torch.float32
    assert torch.isfinite(spatial).all()


def test_forward_is_multiscale_alias(backbone):
    images = torch.zeros(1, 3, 224, 224)
    with torch.inference_mode():
        direct = backbone.forward_multiscale(images)
        aliased = backbone(images)

    assert set(aliased) == {"s1", "s2", "s3", "s4"}
    for key in direct:
        assert torch.equal(direct[key], aliased[key])


def test_freeze_unfreeze_and_train_modes():
    model = ConvNeXtBackbone(load_weights=False, freeze=True)

    assert model.training is False
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert all(not block.training for block in model.encoder)

    model.unfreeze_stages([6, 7])

    for index, block in enumerate(model.encoder):
        expected = index in (6, 7)
        assert all(
            parameter.requires_grad is expected for parameter in block.parameters()
        )

    model.train(True)
    assert model.training is True
    for index, block in enumerate(model.encoder):
        assert block.training is (index in (6, 7))

    model.train(False)
    assert model.training is False
    assert all(not block.training for block in model.encoder)


@pytest.mark.parametrize("index", [-1, 8, 100])
def test_unfreeze_stages_rejects_out_of_range(index):
    model = ConvNeXtBackbone(load_weights=False, freeze=True)
    with pytest.raises(ValueError):
        model.unfreeze_stages([index])


@pytest.mark.parametrize("index", [True, 1.5, "6"])
def test_unfreeze_stages_rejects_non_integers(index):
    model = ConvNeXtBackbone(load_weights=False, freeze=True)
    with pytest.raises(TypeError):
        model.unfreeze_stages([index])


def test_export_spatial_features_end_to_end(tmp_path):
    rows = [
        {"image_id": 101, "source_row": 0, "partition": "val"},
        {"image_id": 7, "source_row": 1, "partition": "val"},
        {"image_id": 55, "source_row": 2, "partition": "val"},
    ]
    colors = {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255)}

    def image_loader(row):
        return Image.new("RGB", (80, 50), colors[row["source_row"]])

    model = ConvNeXtBackbone(load_weights=False, freeze=True)
    destination = tmp_path / "spatial_val_224.pt"
    path = export_spatial_features(
        "val",
        224,
        output_path=destination,
        batch_size=2,
        backbone=model,
        manifest_rows=rows,
        image_loader=image_loader,
    )

    assert path == destination
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert set(payload) == CACHE_KEYS
    assert payload["features"].dtype == torch.float16
    assert payload["features"].shape == (3, 49, 768)
    assert payload["features"].device.type == "cpu"
    assert payload["image_ids"] == [101, 7, 55]
    assert payload["split"] == "val"
    assert payload["size"] == 224
    assert payload["feature_dim"] == 768
    assert torch.isfinite(payload["features"]).all()


def test_export_spatial_features_accepts_rgba_loader(tmp_path):
    rows = [{"image_id": 3, "source_row": 0, "partition": "val"}]
    pixels = np.zeros((40, 60, 4), dtype=np.uint8)
    pixels[..., 0] = 200
    pixels[..., 3] = 255

    def image_loader(row):
        return Image.fromarray(pixels)

    path = export_spatial_features(
        "val",
        224,
        output_path=tmp_path / "rgba.pt",
        backbone=ConvNeXtBackbone(load_weights=False, freeze=True),
        manifest_rows=rows,
        image_loader=image_loader,
    )

    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["features"].shape == (1, 49, 768)
    assert payload["image_ids"] == [3]


def test_export_spatial_features_derives_integer_ids_for_string_manifest_ids(
    tmp_path,
):
    rows = [
        {
            "image_id": "hf:Multimodal-Fatima/CUB_train@rev:train:7",
            "source_row": 7,
            "partition": "val",
        },
        {
            "image_id": "hf:Multimodal-Fatima/CUB_train@rev:train:11",
            "source_row": 11,
            "partition": "val",
        },
    ]

    def image_loader(row):
        return Image.new("RGB", (80, 50), (row["source_row"], 0, 0))

    path = export_spatial_features(
        "val",
        224,
        output_path=tmp_path / "string_ids.pt",
        batch_size=2,
        backbone=ConvNeXtBackbone(load_weights=False, freeze=True),
        manifest_rows=rows,
        image_loader=image_loader,
    )

    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["image_ids"] == [7, 11]


def test_export_rejects_invalid_split(tmp_path):
    with pytest.raises(ValueError):
        export_spatial_features("dev", 224, output_path=tmp_path / "cache.pt")


@pytest.mark.parametrize("size", [0, -32, 33, 225, 240])
def test_export_rejects_non_multiple_of_32(tmp_path, size):
    with pytest.raises(ValueError):
        export_spatial_features("val", size, output_path=tmp_path / "cache.pt")


def test_backbone_requires_checkpoint_when_loading_weights():
    with pytest.raises(ValueError):
        ConvNeXtBackbone(load_weights=True)

"""Offline unit tests for Task 2 colorization data, model, trainer, and CLI."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src import cli
from src.data.colorization import (
    CachedColorizationDataset,
    colorization_cache_ids,
    CubColorizationDataset,
    export_colorization_cache,
    lab_to_rgb,
    make_colorization_loaders,
    prepare_colorization_batch,
    prepare_colorization_sample,
    rgb_to_lab,
)
from src.data.source import _SOURCES
from src.models.colorization import ConvNeXtColorizer, DecoderBlock, HighResLStem
from src.training.colorization_trainer import (
    ColorizationTrainConfig,
    masked_color_loss,
    train_colorization,
)


def _png_ref(rgb_value: tuple[int, int, int], size: tuple[int, int] = (96, 64)) -> dict[str, bytes]:
    buf = io.BytesIO()
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = rgb_value
    Image.fromarray(arr).save(buf, format="PNG")
    return {"bytes": buf.getvalue()}


def test_rgb_lab_roundtrip_and_white_black():
    white = torch.ones(1, 3, 2, 2)
    black = torch.zeros(1, 3, 2, 2)
    assert torch.allclose(rgb_to_lab(white)[0, :, 0, 0], torch.tensor([100.0, 0.0, 0.0]), atol=1e-3)
    assert torch.allclose(rgb_to_lab(black)[0, :, 0, 0], torch.tensor([0.0, 0.0, 0.0]), atol=1e-4)

    torch.manual_seed(0)
    rgb = torch.rand(2, 3, 16, 16)
    recon = lab_to_rgb(rgb_to_lab(rgb))
    assert torch.allclose(rgb, recon, atol=1e-4)


def test_prepare_colorization_sample_mask_and_flip():
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    arr[:, :100] = [255, 0, 0]
    arr[:, 100:] = [0, 0, 255]
    img = Image.fromarray(arr)

    out = prepare_colorization_sample(img, image_size=224, horizontal_flip=False)
    flipped = prepare_colorization_sample(img, image_size=224, horizontal_flip=True)

    assert out["encoder_input"].shape == (3, 224, 224)
    assert out["l_norm"].shape == (1, 224, 224)
    assert out["ab_target"].shape == (2, 224, 224)
    assert out["content_mask"].shape == (1, 224, 224)
    assert -1.0 < out["ab_target"].min().item() <= out["ab_target"].max().item() < 1.0

    pad = (out["content_mask"] == 0.0).expand_as(out["ab_target"])
    assert torch.allclose(out["ab_target"][pad], torch.zeros_like(out["ab_target"][pad]), atol=1e-5)
    assert torch.allclose(out["ab_target"].flip(-1), flipped["ab_target"], atol=1e-5)


def test_dataset_and_loaders():
    source = SimpleNamespace(
        spec=_SOURCES["train"],
        dataset=[{"image": _png_ref((200, 50, 50))}, {"image": _png_ref((50, 50, 200))}],
    )
    manifest = [
        {"partition": "train", "eligible": True, "source_row": 0, "image_id": "img_0"},
        {"partition": "val", "eligible": True, "source_row": 1, "image_id": "img_1"},
    ]
    ds_train = CubColorizationDataset(source, manifest, partition="train", training=True)
    ds_val = CubColorizationDataset(source, manifest, partition="val", training=False)
    loaders = make_colorization_loaders({"train": ds_train, "val": ds_val}, batch_size=1)

    batch = next(iter(loaders["val"]))
    assert batch["encoder_input"].shape == (1, 3, 224, 224)
    assert batch["image_id"] == ["img_1"]


def test_colorizer_model_shapes_and_unfreeze():
    l_full, l_half = HighResLStem()(torch.rand(2, 1, 224, 224))
    assert l_full.shape == (2, 32, 224, 224) and l_half.shape == (2, 64, 112, 112)
    assert DecoderBlock(768, 384, 384)(torch.rand(2, 768, 7, 7), torch.rand(2, 384, 14, 14)).shape == (2, 384, 14, 14)

    model = ConvNeXtColorizer(load_weights=False, freeze_backbone=True)
    assert len(model.encoder_parameters()) == 0
    ab = model(torch.randn(2, 3, 224, 224), torch.rand(2, 1, 224, 224))
    assert ab.shape == (2, 2, 224, 224)
    assert -1.0 < ab.min().item() and ab.max().item() < 1.0

    rgb = model.predict_rgb(torch.randn(1, 3, 224, 224), torch.rand(1, 1, 224, 224))
    assert rgb.shape == (1, 3, 224, 224)

    model.unfreeze_encoder_stages((6, 7))
    assert len(model.encoder_parameters()) > 0


def test_masked_loss_and_trainer_smoke(tmp_path):
    pred = torch.zeros(1, 2, 2, 2, requires_grad=True)
    target = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]], [[1.0, 1.0], [0.0, 0.0]]]])
    mask = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])

    assert torch.isclose(masked_color_loss(pred, target, mask, loss_type="l1"), torch.tensor(0.90))
    assert torch.isclose(masked_color_loss(pred, target, mask, loss_type="mse"), torch.tensor(0.90))

    class _DummyDS(torch.utils.data.Dataset):
        def __len__(self): return 2
        def __getitem__(self, idx):
            return {
                "encoder_input": torch.randn(3, 224, 224),
                "l_norm": torch.rand(1, 224, 224),
                "ab_target": torch.zeros(2, 224, 224),
                "content_mask": torch.ones(1, 224, 224),
            }

    loader = torch.utils.data.DataLoader(_DummyDS(), batch_size=2)
    model = ConvNeXtColorizer(load_weights=False, freeze_backbone=True)
    cfg = ColorizationTrainConfig(epochs=1, amp=False)
    summary = train_colorization(model, loader, loader, cfg, run_dir=tmp_path, device="cpu", log_mlflow=False)

    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "last.pt").is_file()
    assert len(json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))) == 1
    assert summary["best_val_loss"] >= 0.0


def test_cli_colorization_predict_and_test_guard(tmp_path):
    ckpt = tmp_path / "best.pt"
    img = tmp_path / "bird.png"
    out = tmp_path / "out.png"

    model = ConvNeXtColorizer(load_weights=False, freeze_backbone=True)
    torch.save({"model_state_dict": model.state_dict(), "config": {}}, ckpt)
    Image.fromarray(np.full((64, 96, 3), 120, dtype=np.uint8)).save(img)

    assert cli.main([
        "predict", "--task", "colorization",
        "--checkpoint", str(ckpt), "--image", str(img), "--output", str(out), "--device", "cpu",
    ]) == 0
    assert out.is_file()

    assert cli.main([
        "evaluate", "--task", "colorization",
        "--checkpoint", str(ckpt), "--partition", "test",
    ]) == 1


def test_cached_dataset_and_batch_prep(tmp_path):
    source = SimpleNamespace(
        spec=_SOURCES["train"],
        dataset=[{"image": _png_ref((200, 50, 50))}, {"image": _png_ref((50, 50, 200))}],
    )
    manifest = [
        {"partition": "train", "eligible": True, "source_row": 0, "image_id": "img_0"},
        {"partition": "train", "eligible": True, "source_row": 1, "image_id": "img_1"},
    ]
    cache_path = export_colorization_cache(
        source, manifest, partition="train", image_size=224, output_path=tmp_path / "train.pt"
    )
    ds = CachedColorizationDataset(cache_path)
    loader = make_colorization_loaders({"train": ds}, batch_size=2)["train"]
    batch = next(iter(loader))
    ready = prepare_colorization_batch(batch, device=torch.device("cpu"), training=True, flip_prob=0.5)
    assert ready["encoder_input"].shape == (2, 3, 224, 224)
    assert ready["l_norm"].shape == (2, 1, 224, 224)
    assert ready["ab_target"].shape == (2, 2, 224, 224)
    assert ready["content_mask"].shape == (2, 1, 224, 224)



def test_colorization_cache_is_checked_against_its_hash_and_the_manifest(tmp_path):
    source = SimpleNamespace(
        spec=_SOURCES["train"],
        dataset=[{"image": _png_ref((200, 50, 50))}, {"image": _png_ref((50, 50, 200))}],
    )
    manifest = [
        {"partition": "train", "eligible": True, "source_row": 1, "image_id": "img_1"},
        {"partition": "train", "eligible": True, "source_row": 0, "image_id": "img_0"},
        {"partition": "val", "eligible": True, "source_row": 2, "image_id": "img_2"},
    ]
    cache_path = export_colorization_cache(
        source, manifest, partition="train", image_size=32, output_path=tmp_path / "color_train_32.pt"
    )
    assert colorization_cache_ids(manifest, "train") == ["img_0", "img_1"]
    assert (tmp_path / "color_train_32.pt.sha256").is_file()
    ds = CachedColorizationDataset(cache_path, expected_image_ids=["img_0", "img_1"], image_size=32)
    assert ds.image_ids == ["img_0", "img_1"]

    with pytest.raises(ValueError, match="different images"):
        CachedColorizationDataset(cache_path, expected_image_ids=["img_0"])
    with pytest.raises(ValueError, match="built for"):
        CachedColorizationDataset(cache_path, image_size=224)
    cache_path.write_bytes(cache_path.read_bytes() + b"stale")
    with pytest.raises(ValueError, match="sha256"):
        CachedColorizationDataset(cache_path)

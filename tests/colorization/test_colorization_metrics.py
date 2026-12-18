"""Offline checks for colorization scoring, alignment, restoration and CLI export."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from src import cli
from src.data.colorization import (
    CachedColorizationDataset, CubColorizationDataset, export_colorization_cache,
)
from src.data.source import CubSource, _SOURCES
from src.evaluation import colorization_metrics as cm
from src.training.colorization_trainer import ColorizationTrainConfig, run_colorization_epoch


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def test_content_and_full_metrics():
    rgb = torch.zeros(3, 3, 16, 20)
    ab = torch.zeros(3, 2, 16, 20)
    mask = torch.ones(3, 1, 16, 20)
    mask[0, :, :4] = 0
    mask[1, :, :, 12:] = 0
    pred = rgb.clone()
    pred[1] = 1 - mask[1]
    pred[2] = 0.1
    chroma = ab.clone()
    chroma[1] = 1 - mask[1]
    chroma[2, 0] = 0.5
    same, padded, uniform = cm.compute_colorization_batch_metrics(
        pred, rgb, mask, ab_pred=chroma, ab_target=ab
    )
    for row in same, padded:
        assert row["content_psnr"] == 100
        assert row["content_mae_255"] == row["content_lab_l1"] == 0
        assert row["content_ssim"] == 1
    assert same["full_psnr"] == 100
    assert padded["full_psnr"] == pytest.approx(-10 * np.log10(0.4))
    assert padded["full_lab_l1"] == pytest.approx(0.4)
    assert padded["full_mae_255"] == pytest.approx(102)
    for region in ("content", "full"):
        assert uniform[f"{region}_psnr"] == pytest.approx(20)
        assert uniform[f"{region}_mae_255"] == pytest.approx(25.5)
        assert uniform[f"{region}_lab_l1"] == 0.25
    stats = cm.aggregate_colorization_records([same, uniform])["content_psnr"]
    assert stats == pytest.approx(dict(mean=60, median=60, std=40, p10=28, p90=92, count=2))
    assert cm.aggregate_colorization_records([same])["content_mae_255"]["std"] == 0


def test_tiny_and_unavailable():
    rgb = torch.rand(1, 3, 10, 13)
    rows = cm.compute_colorization_batch_metrics(rgb, rgb, torch.ones_like(rgb[:, :1]),
                                                full_available=False)
    assert rows[0]["content_ssim_unavailable_reason"] == "crop_smaller_than_11px"
    for key in ("content_ssim", "full_mae_255", "full_psnr", "full_lab_l1"):
        assert rows[0][key] is None
        stats = cm.aggregate_colorization_records(rows)[key]
        assert stats.pop("count") == 0 and set(stats.values()) == {None}


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite(bad):
    rgb = torch.ones(1, 3, 12, 12)
    with pytest.raises(ValueError, match="finite"):
        cm.compute_colorization_batch_metrics(rgb * bad, rgb, rgb[:, :1])
    with pytest.raises(ValueError, match="finite"):
        cm.aggregate_colorization_records([{"content_ssim": bad}])


def test_invalid_tensors():
    rgb = torch.ones(1, 3, 12, 12)
    for mask in (rgb, rgb[:, :1].double(), rgb[:, :1, :10], rgb[:, :1] * 0.5, rgb[:, :1] * 0):
        with pytest.raises(ValueError):
            cm.compute_colorization_batch_metrics(rgb, rgb, mask)
    for bad in (rgb.double(), rgb * 2, rgb[:, :, :11]):
        with pytest.raises(ValueError):
            cm.compute_colorization_batch_metrics(bad, rgb, rgb[:, :1])
    for gap in (5, slice(None)):
        mask = torch.ones(12, 12)
        mask[gap, 5] = 0
        with pytest.raises(ValueError, match="solid rectangle"):
            cm.compute_content_ssim(rgb[0], rgb[0], mask)


def _numpy_ssim(a, b):
    # Independent direct 2D windows with centered deviations.
    yy, xx = np.mgrid[-5:6, -5:6]
    weights = np.exp(-(xx**2 + yy**2) / (2 * 1.5**2))
    weights /= weights.sum()
    x, y = (np.lib.stride_tricks.sliding_window_view(
        t.numpy().astype(float), (11, 11), axis=(1, 2)
    ) for t in (a, b))

    def avg(v):
        return (weights * v).sum(axis=(-1, -2), keepdims=True)

    mx, my = avg(x), avg(y)
    dx, dy = x - mx, y - my
    return np.mean((2*mx*my + 0.0001) / (mx**2 + my**2 + 0.0001)
                   * (2*avg(dx*dy) + 0.0009) / (avg(dx**2) + avg(dy**2) + 0.0009))


@pytest.mark.parametrize("pattern", ["constant", "linear", "texture"])
def test_ssim_oracle(pattern):
    mask = torch.zeros(18, 20)
    mask[1:16, 4:20] = 1
    assert cm.extract_solid_content_box(mask) == (4, 1, 16, 15)
    x = torch.rand(3, 18, 20, generator=torch.Generator().manual_seed(3))
    if pattern == "constant":
        x.fill_(0.3)
    if pattern == "linear":
        x[:] = torch.linspace(0, 1, 20)
    y = 1 - x
    score, reason = cm.compute_content_ssim(x, y, mask)
    assert reason is None
    assert score == pytest.approx(_numpy_ssim(x[:, 1:16, 4:], y[:, 1:16, 4:]), abs=1e-11)
    if pattern != "constant":
        assert score < 0


class _Rows(list):
    def select_columns(self, columns):
        return self


@pytest.fixture
def data(tmp_path):
    def build(split="val"):
        spec = _SOURCES["test" if split == "test" else "train"]
        raw, rows = _Rows(), []
        for i, size in enumerate([(24, 12), (12, 24), (20, 20)]):
            path = tmp_path / f"{i}.png"
            Image.new("RGB", size, (20, 80*i, 240)).save(path)
            raw.append({"image": {"path": str(path)}})
            rows.append(dict(partition=split, eligible=True, source_split=spec.source_split,
                             image_id=spec.image_id(i), source_row=i, class_name="bird"))
        return CubSource(spec, raw, ("bird",)), rows
    return build


def test_selection_and_canvas(data):
    source, rows = data("train")
    manifest = [dict(rows[0], eligible=1), dict(rows[0], partition="val"), *reversed(rows)]
    ds = cm.ColorizationEvalDataset(source, manifest, split="train", max_samples=2)
    assert [r["source_row"] for r in ds.rows] == [2, 1]
    sample = ds[1]
    assert sample["content_box"] == (56, 0, 112, 224)
    assert sample["padding_fraction"] == 0.5
    assert torch.equal(sample["target_rgb"][:, 100, 100], torch.tensor([20, 80, 240]) / 255)
    assert sample["content_mask"].dtype == torch.float32
    for invalid in ([], rows * 2, [dict(rows[0], image_id="bad")],
                    [dict(rows[0], source_split="test")],
                    *[[dict(rows[0], source_row=i)] for i in (-1, 3, True, 0.0)]):
        with pytest.raises(ValueError):
            cm.select_colorization_eval_rows(source, invalid, split="train", max_samples=1)
    with pytest.raises(ValueError, match="pinned"):
        cm.select_colorization_eval_rows(data("test")[0], rows, split="train")


@pytest.mark.parametrize("cached", [False, True])
def test_verified_join(data, tmp_path, cached):
    source, rows = data()
    if cached:
        dataset = CachedColorizationDataset(export_colorization_cache(
            source, rows, partition="val", image_size=32, output_path=tmp_path / "cache.pt"
        ))
    else:
        dataset = CubColorizationDataset(source, rows, partition="val", image_size=32)
    batch = next(iter(DataLoader(dataset, batch_size=3)))
    reference = next(iter(DataLoader(cm.ColorizationEvalDataset(source, rows, image_size=32),
                                     batch_size=3)))
    joined = cm.join_colorization_targets(batch, reference)
    assert torch.equal(joined["target_rgb"], reference["rgb_u8"].float() / 255)
    with pytest.raises(ValueError, match="image_id"):
        cm.join_colorization_targets(dict(batch, image_id=batch["image_id"][::-1]), reference)
    key = "rgb_u8" if cached else "ab_target"
    batch[key][0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match=key):
        cm.join_colorization_targets(batch, reference)


class TinyModel(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.125))

    def forward(self, encoder_input, l_norm):
        return l_norm.expand(-1, 2, -1, -1) * self.bias


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "ConvNeXtColorizer", TinyModel)
    path = tmp_path / "best.pt"

    def save(loss_type="mse"):
        training = ColorizationTrainConfig(loss_type=loss_type, content_weight=0.63,
                                            unfreeze_stages=(6, 7))
        torch.save(dict(config=asdict(training), model_state_dict=TinyModel().state_dict(),
                        epoch=3, train_loss=0.2, val_loss=0.3, best_val_loss=0.25), path)
        return path
    return save


@pytest.mark.parametrize("loss_type", ["l1", "mse"])
def test_checkpoint_and_trainer_parity(checkpoint, data, loss_type):
    path = checkpoint(loss_type)
    source, rows = data()
    model, config, meta = cm.load_colorization_checkpoint(path, device="cpu")
    assert not model.training and config.unfreeze_stages == (6, 7)
    assert meta["defaulted_fields"] == [] and meta["epoch"] == 3
    assert meta["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    loader = DataLoader(CubColorizationDataset(source, rows, partition="val"), batch_size=2)
    expected = run_colorization_epoch(model, loader, config, device=torch.device("cpu"))
    report = cm.run_colorization_evaluation(path, source=source, manifest_rows=rows,
                                           batch_size=2, device="cpu")
    assert report["masked_loss"] == expected
    assert report["loss_type"] == loss_type


def test_checkpoint_validation(checkpoint, monkeypatch):
    path = checkpoint()
    state = TinyModel().state_dict()
    real_load = torch.load
    calls = []

    def restricted(*args, **kwargs):
        calls.append(kwargs)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", restricted)
    torch.save(dict(config={"loss_type": "mse"}, model_state_dict=state), path)
    _, config, meta = cm.load_colorization_checkpoint(path, device="cpu")
    assert config.loss_type == "mse" and "content_weight" in meta["defaulted_fields"]
    for payload in [None, {}, {"config": {}}, {"model_state_dict": state},
                    dict(config=[], model_state_dict=state), dict(config={}, model_state_dict={}),
                    dict(config={"loss_type": "bad"}, model_state_dict=state),
                    dict(config={}, model_state_dict=state, val_loss=np.inf)]:
        torch.save(payload, path)
        with pytest.raises((ValueError, RuntimeError)):
            cm.load_colorization_checkpoint(path, device="cpu")
    assert all(call == {"map_location": "cpu", "weights_only": True} for call in calls)


@pytest.mark.parametrize("kwargs", [dict(batch_size=0), dict(num_workers=-1), dict(split="bad"),
                                    dict(device="wrong"), dict(image_size=True), dict(max_samples=0),
                                    dict(save_images=1), dict(split="test", max_samples=1)])
def test_config(kwargs):
    with pytest.raises(ValueError):
        cm.ColorizationEvalConfig(**kwargs)


def test_guard_before_io(monkeypatch, tmp_path, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected I/O")
    for name in ("load_cub_split", "load_classification_manifest", "load_colorization_checkpoint"):
        monkeypatch.setattr(cm, name, forbidden)
    with pytest.raises(ValueError, match="allow-official-test"):
        cm.evaluate_colorization_model(None, None, config=cm.ColorizationEvalConfig(split="test"))
    with pytest.raises(ValueError, match="allow-official-test"):
        cm.run_colorization_evaluation("missing", split="test")
    with pytest.raises(ValueError, match="max_samples"):
        cm.run_colorization_evaluation("missing", split="test", allow_official_test=True,
                                       max_samples=1)
    assert cli.main(["test", "--task", "colorization"]) == 1
    assert "allow-official-test" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cm.main(["--checkpoint", "missing", "--split", "test", "--allow-official-test",
                 "--max-samples", "1"])
    assert "max_samples" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["evaluate", "test", "standalone"])
def test_cli_exports(checkpoint, data, tmp_path, capsys, monkeypatch, command):
    split = "test" if command == "test" else "val"
    source, rows = data(split)
    monkeypatch.setattr(cm, "load_cub_split", lambda name: source if name == source.spec.source_split else None)
    monkeypatch.setattr(cm, "load_classification_manifest", lambda path: rows[::-1])
    out = tmp_path / "results"
    args = ["--checkpoint", str(checkpoint()), "--prepared-dir", str(tmp_path),
            "--device", "cpu", "--output-dir", str(out), "--batch-size", "2"]
    if command == "standalone":
        assert cm.main([*args, "--partition", "val", "--max-samples", "1", "--no-save-images"]) == 0
    else:
        extra = ["--allow-official-test"] if split == "test" else ["--split", "val"]
        assert cli.main([command, "--task", "colorization", *args, *extra]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((out / f"colorization_{split}_metrics.json").read_text())
    assert report["task"] == "colorization" and report["split"] == split
    records = list(map(json.loads, (out / f"colorization_{split}_per_image.jsonl").read_text().splitlines()))
    assert [r["source_row"] for r in records] == ([2] if command == "standalone" else [2, 1, 0])
    assert len(records) == report["num_samples"] == report["metrics"]["content_ssim"]["count"]
    assert report["metrics"]["content_psnr"]["mean"] == pytest.approx(
        np.mean([r["content_psnr"] for r in records]))
    if command == "standalone":
        assert report["images_dir"] is None and not (out / "images").exists()
        return
    for row in records:
        assert row["class_name"] == "bird"
        for kind in ("gray", "pred", "target"):
            path = Path(row[f"{kind}_path"])
            assert path == out / "images" / f"{row['image_id']}_{kind}.png"
            with Image.open(path) as image:
                assert image.format == "PNG" and image.mode == "RGB" and image.size == (224, 224)
                if kind == "target":
                    assert image.getpixel((112, 112)) == (20, 80 * row["source_row"], 240)


def test_zero_chroma_baseline_scores_gray_input(data, tmp_path, capsys, monkeypatch):
    source, rows = data()
    report = cm.run_colorization_baseline("zero-chroma", source=source, manifest_rows=rows,
                                          batch_size=2, device="cpu", save_images=False)
    assert report["baseline"] == "zero-chroma" and report["num_samples"] == 3
    assert report["provenance"]["baseline"] == "zero-chroma"
    psnr = report["metrics"]["content_psnr"]["mean"]
    assert math.isfinite(psnr) and psnr < 40  # saturated blue targets are far from gray
    with pytest.raises(ValueError, match="unknown baseline"):
        cm.run_colorization_baseline("eccv17", source=source, manifest_rows=rows)

    monkeypatch.setattr(cm, "load_cub_split", lambda name: source)
    monkeypatch.setattr(cm, "load_classification_manifest", lambda path: rows)
    out = tmp_path / "bench"
    assert cm.main(["--baseline", "zero-chroma", "--device", "cpu", "--output-dir", str(out),
                    "--no-save-images"]) == 0
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads((out / "colorization_val_zero-chroma_metrics.json").read_text())
    assert printed["metrics"] == saved["metrics"]


@pytest.mark.parametrize("name", ["eccv16", "siggraph17"])
def test_published_colorizers_run_through_the_same_protocol(name, data, monkeypatch):
    from src.evaluation.published_colorizers import PublishedColorizer

    source, rows = data()
    torch.manual_seed(0)
    model = PublishedColorizer(name, pretrained=False)
    monkeypatch.setitem(cm.BASELINES, name, lambda: model)
    report = cm.run_colorization_baseline(name, source=source, manifest_rows=rows,
                                          batch_size=2, device="cpu", save_images=False)
    assert report["baseline"] == name and report["num_samples"] == 3
    assert math.isfinite(report["metrics"]["content_psnr"]["mean"])
    assert "full_psnr" in report["metrics"]


def test_published_colorizer_architectures_match_the_release_layout():
    from src.evaluation.published_colorizers import ECCV16Generator, PublishedColorizer, SIGGRAPH17Generator

    # Parameter counts of the authors' released checkpoints (strict state_dict load checked offline).
    assert sum(p.numel() for p in ECCV16Generator().parameters()) == 32_236_011
    assert sum(p.numel() for p in SIGGRAPH17Generator().parameters()) == 34_187_027
    eccv = PublishedColorizer("eccv16", pretrained=False)
    ab = eccv(None, torch.rand(2, 1, 224, 224))
    assert ab.shape == (2, 2, 224, 224) and float(ab.abs().max()) < 1.0
    with pytest.raises(ValueError, match="unknown published colorizer"):
        PublishedColorizer("pix2pix", pretrained=False)


def test_published_colorizers_ignore_autocast():
    # The released ECCV16 weights reach ~1.9e5 in model7, past float16's 65504, so the
    # evaluator's autocast masked-loss pass overflowed to inf on CUDA. The wrapper must
    # keep the generator in float32 whatever autocast context it is called from.
    from src.evaluation.published_colorizers import PublishedColorizer

    model = PublishedColorizer("eccv16", pretrained=False).eval()
    seen = []
    model.generator.model1.register_forward_hook(lambda mod, inputs, out: seen.append(out.dtype))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        ab = model(None, torch.rand(1, 1, 64, 64))
    assert seen == [torch.float32] and ab.dtype == torch.float32


def test_siggraph17_automatic_mode_feeds_zero_hints_and_mask():
    # The released SIGGRAPH17 demo runs with ab hints = 0 and mask = 0; a -0.5 mask made it
    # score ~5 dB PSNR below the zero-chroma baseline on CUB.
    from src.evaluation.published_colorizers import PublishedColorizer

    model = PublishedColorizer("siggraph17", pretrained=False).eval()
    seen = []
    model.generator.model1[0].register_forward_hook(lambda mod, inputs, out: seen.append(inputs[0]))
    with torch.no_grad():
        model(None, torch.rand(1, 1, 32, 32))
    x = seen[0]
    assert x.shape[1] == 4 and torch.equal(x[:, 1:], torch.zeros_like(x[:, 1:]))


def test_cli_requires_checkpoint_or_baseline(capsys):
    with pytest.raises(SystemExit):
        cm.main(["--device", "cpu"])
    with pytest.raises(SystemExit):
        cm.main(["--checkpoint", "x.pt", "--baseline", "zero-chroma"])

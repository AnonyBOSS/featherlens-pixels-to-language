"""Offline checks for colorization plots and saved-run comparisons."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.evaluation.colorization_metrics import aggregate_colorization_records
from src.visualization import colorization_plots as cp


def _png(path, color):
    pixels = np.full((32, 32, 3), color, dtype=np.uint8)
    pixels[:16, :16] += 40
    Image.fromarray(pixels).save(path)
    return str(path)


def _assert_png(path):
    assert path.is_file() and path.stat().st_size > 1000
    with Image.open(path) as image:
        assert min(image.size) > 100
        assert np.asarray(image.convert("RGB"), dtype=np.float32).std() > 1


def _records(n=8, *, images=None, tint=(130, 145, 165), offset=0):
    rows = []
    for i in range(n):
        row = dict(image_id=f"brynnp/cub200-2011:train:{i:04d}", source_row=i,
                   class_name="001.Black_footed_Albatross", content_box=[0, 28, 224, 168],
                   padding_fraction=.05 + .06 * i, content_psnr=22 + offset + .5 * i,
                   content_mae_255=11.5, content_lab_l1=.066, content_ssim=.91,
                   full_psnr=22.4 + offset + .65 * i, full_mae_255=8.9, full_lab_l1=.052)
        if images:
            images.mkdir(parents=True, exist_ok=True)
            for key, color in (("gray", (128, 128, 128)), ("pred", tint), ("target", (140, 130, 110))):
                row[f"{key}_path"] = _png(images / f"{i}_{key}.png", color)
        rows.append(row)
    return rows


def _save(path, rows, split="val", loss="l1"):
    path.mkdir(parents=True, exist_ok=True)
    stem = f"colorization_{split}"
    records = path / f"{stem}_per_image.jsonl"
    records.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    summary = dict(schema_version=1, task="colorization", split=split, num_samples=len(rows),
                   loss_type=loss, masked_loss={"l1": .066, "mse": .011}[loss],
                   metrics=aggregate_colorization_records(rows), provenance=dict(protocol="canvas"),
                   per_image_path=str(records))
    (path / f"{stem}_metrics.json").write_text(json.dumps(summary, allow_nan=False))
    return path


def _history(*pairs):
    return [dict(epoch=i, train_loss=train, val_loss=val) for i, (train, val) in enumerate(pairs, 1)]


def test_ranking_breaks_ties_by_id():
    rows = [dict(image_id=name, content_psnr=value)
            for name, value in zip("cabdef", [25, 25, 25, 20, 20, 22.5])]
    assert cp.select_qualitative_indices(rows) == [
        (1, "best"), (2, "best"), (0, "median"), (5, "median"), (3, "worst"), (4, "worst")
    ]


@pytest.mark.parametrize("n", [1, 2, 4, 10])
def test_disjoint_selection(n):
    picks = cp.select_qualitative_indices(_records(n), num_best=2, num_median=2, num_worst=2)
    assert len(picks) == len({i for i, _ in picks}) == min(n, 6)
    if n == 2:
        assert picks == [(1, "best"), (0, "worst")]


def test_random_selection_is_reproducible_and_order_invariant():
    rows = _records(12)
    reverse = rows[::-1]
    picks = cp.select_random_indices(rows, count=4, seed=42)
    assert picks == cp.select_random_indices(rows, count=4, seed=42)
    assert len(set(picks)) == 4
    ids = [rows[i]["image_id"] for i in picks]
    assert ids == [reverse[i]["image_id"] for i in cp.select_random_indices(reverse)]
    assert ids != [rows[i]["image_id"] for i in cp.select_random_indices(rows, seed=99)]


def test_aligned_runs(tmp_path):
    rows = _records(4)
    first = cp.load_colorization_run(_save(tmp_path / "color_l1_frozen", rows))
    second = cp.load_colorization_run(_save(tmp_path / "color_mse_frozen", rows[::-1], loss="mse"))
    assert first["split"] == second["split"] == "val"
    assert cp.validate_aligned_runs([first, second]) == [r["image_id"] for r in rows]


@pytest.mark.parametrize("error", ["split mismatch", "image_id alignment mismatch", "duplicate image_id",
                                   "ambiguous"])
def test_invalid_runs(tmp_path, error):
    rows = _records(4)
    first = cp.load_colorization_run(_save(tmp_path / "first", rows))
    directory = tmp_path / "other"
    if error == "ambiguous":
        _save(directory, rows)
    elif error.startswith("image_id"):
        rows[-1]["image_id"] = "extra"
    elif error.startswith("duplicate"):
        rows[-1]["image_id"] = rows[0]["image_id"]
    _save(directory, rows, split="test" if error in ("ambiguous", "split mismatch") else "val")
    with pytest.raises(ValueError, match=error):
        cp.validate_aligned_runs([first, cp.load_colorization_run(directory)])


def test_training_curves(tmp_path, monkeypatch):
    frozen = _history((.095, .088), (.081, .074), (.072, .076))
    _assert_png(cp.plot_colorization_training_curves(frozen, tmp_path / "single.png"))
    histories = {
        "L1 Frozen": frozen,
        "L1 Partial": _history((.092, .084), (.078, .071), (.068, .072)),
        "MSE Frozen": _history((.018, .015), (.014, .012), (.011, .013)),
    }
    plt = cp._pyplot()
    figures = []
    close = plt.close

    def capture(fig):
        figures.append(fig)
        close(fig)

    monkeypatch.setattr(plt, "close", capture)
    types = {"L1 Frozen": "l1", "L1 Partial": "l1", "MSE Frozen": "mse"}
    _assert_png(cp.plot_colorization_training_curves(histories, tmp_path / "multi.png", loss_types=types))
    assert [len(fig.axes) for fig in figures] == [2]
    assert [len(ax.texts) for ax in figures[0].axes] == [2, 1]
    assert all(text.xy[0] == 2 for ax in figures[0].axes for text in ax.texts)


@pytest.mark.parametrize("rows", [[], [dict(epoch=0, train_loss=.1, val_loss=.1)], _history((np.nan, .1))])
def test_invalid_history(tmp_path, rows):
    with pytest.raises(ValueError):
        cp.plot_colorization_training_curves(rows, tmp_path / "bad.png")


def test_metric_comparison_with_missing_scores(tmp_path):
    keys = ("content_psnr", "full_psnr", "content_mae_255", "full_mae_255", "content_ssim", "content_lab_l1")

    def summary(*values):
        metrics = {k: dict(mean=v, count=0 if v is None else 1200) for k, v in zip(keys, values)}
        return dict(num_samples=1200, metrics=metrics)

    models = {"color_l1_frozen": summary(24.66, 25.91, 11.45, 8.76, .912, .066),
              "color_l1_partial": summary(24.61, None, 11.62, None, .895, .067)}
    _assert_png(cp.plot_colorization_metric_comparison(models, tmp_path / "metrics.png",
                                                       split="val", anchor="color_l1_frozen"))


@pytest.mark.parametrize("mixed", [True, False])
def test_error_diagnostics(tmp_path, mixed):
    models = {"color_l1_frozen": _records()} if mixed else {}
    models["color_l1_partial"] = _records(offset=-.8)
    for row in models["color_l1_partial"]:
        row.pop("full_psnr")
    _assert_png(cp.plot_colorization_error_diagnostics(models, tmp_path / "errors.png", split="val"))


def test_panel_paths_arrays_and_pil(tmp_path):
    rng = np.random.default_rng(0)
    pred = rng.random((32, 32, 3), dtype=np.float32)
    path = Path(_png(tmp_path / "pred.png", (100, 150, 180)))
    first, second = _records(2)
    first["gray_path"] = _png(tmp_path / "gray.png", (120, 120, 120))
    first["target_path"] = _png(tmp_path / "target.png", (110, 145, 175))
    first.update(tier="best", gray_path=Path(first["gray_path"]), target_path=Path(first["target_path"]),
                 predictions={"Model A": dict(pred_path=path, content_psnr=27.4, content_mae_255=8.2),
                              "Model B": dict(image=pred, content_psnr=25.1, content_mae_255=10.7)})
    second.update(tier="worst", class_name="042.Lazuli_Bunting",
                  gray=rng.integers(0, 255, (32, 32), dtype=np.uint8),
                  target=Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)),
                  predictions={"Model A": dict(image=pred, content_psnr=19.3, content_mae_255=18.4),
                               "Model B": dict(pred_path=path, content_psnr=20.1, content_mae_255=16.9)})
    _assert_png(cp.plot_colorization_qualitative_panel(
        [first, second], tmp_path / "panel.png", model_names=["Model A", "Model B"],
        selection_basis="Anchor Content PSNR"))


def test_cli_main_end_to_end_smoke(tmp_path, capsys):
    runs, histories = [], []
    for loss, offset, tint, history in (
        ("l1", .5, (130, 145, 165), _history((.09, .08), (.07, .068))),
        ("mse", .1, (125, 138, 155), _history((.02, .016), (.014, .011))),
    ):
        directory = tmp_path / f"color_{loss}_frozen"
        rows = _records(images=directory / "images", tint=tint, offset=offset)
        runs.append(str(_save(directory, rows, loss=loss)))
        path = directory / "history.json"
        path.write_text(json.dumps(history))
        histories.append(str(path))

    assert cp.main(["--runs", *runs, "--histories", *histories, "--anchor", "color_l1_frozen",
                    "--output-dir", str(tmp_path / "figures"), "--num-best", "2", "--num-median", "2",
                    "--num-worst", "2", "--num-random", "4", "--seed", "42"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    for key in ("training_curves", "metric_comparison", "error_diagnostics",
                "qualitative_best_median_worst", "qualitative_random"):
        _assert_png(Path(manifest[key]))
    path = Path(manifest["comparison_table"])
    assert path.is_file()
    table = json.loads(path.read_text())
    assert table["split"] == "val" and table["anchor"] == "color_l1_frozen"
    assert table["num_samples"] == 8
    assert [m["label"] for m in table["models"]] == ["color_l1_frozen", "color_mse_frozen"]
    for model in table["models"]:
        assert model["full_psnr"] > model["content_psnr"]
        assert model["content_lab_chroma_mae"] == pytest.approx(model["content_lab_l1"] * 128)

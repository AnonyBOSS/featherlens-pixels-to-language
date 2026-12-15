"""Offline publication-quality visualization figures for Task 2 image colorization."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from itertools import cycle
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
from PIL import Image

if __package__:
    from ._colorization_runs import (
        _integer, _label, _mapping, _number, _sequence, load_colorization_run,
        select_qualitative_indices, select_random_indices, validate_aligned_runs,
    )
else:  # Direct script invocation
    from _colorization_runs import (
        _integer, _label, _mapping, _number, _sequence, load_colorization_run,
        select_qualitative_indices, select_random_indices, validate_aligned_runs,
    )

__all__ = [
    "load_colorization_run", "validate_aligned_runs", "select_qualitative_indices",
    "select_random_indices", "plot_colorization_training_curves",
    "plot_colorization_metric_comparison", "plot_colorization_error_diagnostics",
    "plot_colorization_qualitative_panel", "main",
]

_BLUE, _TEAL, _INK, _MUTED, _GOLD = "#2563a6", "#138c89", "#17324d", "#526779", "#c27617"
_PALETTE = (_BLUE, _TEAL, _GOLD, "#b84a62", "#6b5ca5", "#2d8a56")
_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.labelcolor": _INK, "axes.titlecolor": _INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b7c5cf",
    "xtick.color": _MUTED, "ytick.color": _MUTED,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "grid.color": "#e2e9ef", "grid.linewidth": 0.7,
}
_METRICS = ("content_psnr", "full_psnr", "content_mae_255", "full_mae_255",
            "content_ssim", "content_lab_l1")


def _models(data, name):
    if not isinstance(data, Mapping) or not data:
        raise ValueError(f"{name} must be a non-empty mapping")
    for label, value in data.items():
        yield _label(label, name), value


def _pyplot():
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if plt.get_backend().lower() != "agg":
        plt.switch_backend("Agg")
    return plt


@contextmanager
def _figure(path, title, size, *, rows=1, cols=2, panel=False, comparison=False):
    plt = _pyplot()
    with plt.rc_context(_STYLE):
        if not comparison:
            fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
        else:
            fig, axes = plt.subplot_mosaic("AB;CC", figsize=size, height_ratios=[3.2, 1.35],
                                           gridspec_kw=dict(hspace=.42, wspace=.22))
        try:
            yield axes
            fig.suptitle(title, fontsize=12.8 if panel else 13, fontweight="bold",
                         color=_INK, y=0.995 if panel else (.98 if comparison else 1.02))
            if not comparison:
                fig.tight_layout(rect=(0, 0, 1, 0.965) if panel else None)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=200, bbox_inches="tight")
        finally:
            plt.close(fig)


def plot_colorization_training_curves(
    histories: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Mapping[str, Any]]],
    output_path: str | Path, *, loss_types: Mapping[str, str] | None = None,
    title: str = "Task 2 Colorization Training & Validation Loss",
) -> Path:
    """Group comparable loss curves and mark each validation minimum."""
    if not isinstance(histories, Mapping):
        histories = {"Colorization": histories}
    types = {} if loss_types is None else _mapping(loss_types, "loss_types")
    groups = {}
    for label, rows in _models(histories, "histories"):
        tokens = re.split(r"[^a-z0-9]+", label.lower())
        inferred = next((loss for loss in ("mse", "l1") if loss in tokens), "loss")
        loss = _label(types.get(label, inferred), "loss_type").strip().lower()
        values = []
        for row in _sequence(rows, label):
            if not {"epoch", "train_loss", "val_loss"} <= _mapping(row, label).keys():
                raise ValueError(f"missing history fields for {label}")
            values.append((_integer(row["epoch"], "epoch", 1), _number(row, "train_loss"),
                           _number(row, "val_loss")))
        groups.setdefault(loss, []).append((label, values))

    colors = cycle(_PALETTE)
    order = sorted(groups, key=lambda k: {"l1": 0, "mse": 1}.get(k, 2))
    with _figure(output_path, title, (6.8 * len(groups), 4.9), cols=len(groups)) as axes:
        for ax, loss in zip(axes[0], order):
            losses = []
            for label, values in groups[loss]:
                epochs, train, val = zip(*values)
                losses.extend(train + val)
                best, epoch = min(zip(val, epochs))
                color = next(colors)
                ax.plot(epochs, train, "o-", ms=3.8, lw=1.9, color=color, alpha=.85, label=f"{label} train")
                ax.plot(epochs, val, "s--", ms=4, lw=2.1, color=color,
                        label=f"{label} val (min={best:.4f} @ ep {epoch})")
                ax.axvline(epoch, color=color, ls=":", lw=1.3, alpha=.75)
                ax.scatter(epoch, best, s=64, color=color, edgecolor=_INK, zorder=6)
                ax.annotate(f"{best:.4f} (ep {epoch})", (epoch, best), xytext=(6, 8),
                            textcoords="offset points", fontsize=8.2, color=color, weight="bold")
            prefix = "" if loss == "loss" else loss.upper() + " "
            pad = max((max(losses) - min(losses)) * .14, 1e-4)
            ax.set(title=prefix + "Loss Runs" if prefix else "Training & Validation Loss",
                   xlabel="Epoch", ylabel=f"Masked {prefix}Loss (Lab ab)",
                   ylim=(max(0, min(losses) - .4 * pad), max(losses) + pad))
            ax.grid(True, ls=":")
            ax.legend(loc="upper right", fontsize=8.4)
    return Path(output_path)


def _title(kind, split, counts, anchor=None):
    meta = f"Split: {split}"
    if len(counts) == 1:
        meta += f" | N = {next(iter(counts))}"
    if anchor:
        meta += f" | Anchor: {anchor}"
    return f"Task 2 Colorization {kind} ({meta})"


def _means(entry, keys):
    metrics = entry["metrics"] if isinstance(entry.get("metrics"), Mapping) else entry
    result = {}
    for key in keys:
        value = metrics.get(key)
        result[key] = value.get("mean") if isinstance(value, Mapping) else value
    return result


def _bars(ax, labels, rows, metric, unit, direction, colors):
    key = "psnr" if metric == "PSNR" else "mae_255"
    series = [[row[f"{region}_{key}"] for row in rows] for region in ("content", "full")]
    values = [v for group in series for v in group if v is not None]
    low, high = 0, max(values) * 1.22 if max(values) > 0 else 1
    if key == "psnr":
        low, high = max(0, min(values) - 4), max(values) * 1.18
        if high <= low + 1:
            low, high = 0, max(values) * 1.2 + 1
    x = np.arange(len(labels))
    for group, color, offset, name in zip(series, colors, (-.18, .18), ("Content", "Full-Canvas")):
        ax.bar(x + offset, [np.nan if v is None else v for v in group], width=.36 * .92,
               color=color, label=f"{name} {metric}")
        for pos, value in zip(x + offset, group):
            if value is None:
                ax.text(pos, low + .04 * (high - low), "N/A", ha="center", fontsize=8.2,
                        color=_MUTED, weight="bold")
            else:
                ax.text(pos, value + .02 * (high - low), f"{value:.2f}", ha="center",
                        fontsize=8.5, color=_INK)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set(ylim=(low, high), ylabel=f"{metric} ({unit})  [{direction} is better]",
           title=f"Content vs. Full {metric} ({unit})", axisbelow=True)
    ax.grid(True, axis="y", ls=":")
    ax.legend(loc="upper right", fontsize=8.5)


def plot_colorization_metric_comparison(
    model_metrics: Mapping[str, Mapping[str, Any]], output_path: str | Path, *,
    split: str = "val", anchor: str | None = None, title: str | None = None,
) -> Path:
    """Compare photo-area and full-canvas metrics from saved colorization runs."""
    rows, labels, cells, counts = [], [], [], set()
    for name, entry in _models(model_metrics, "model_metrics"):
        row = _means(_mapping(entry, name), _METRICS)
        count = entry.get("num_samples")
        if not isinstance(count, int) or isinstance(count, bool):
            block = entry["metrics"] if isinstance(entry.get("metrics"), Mapping) else entry
            psnr = block.get("content_psnr")
            count = psnr.get("count") if isinstance(psnr, Mapping) else None
        if isinstance(count, int):
            counts.add(int(count))
        for key, value in row.items():
            if value is not None:
                row[key] = _number(row, key)
            elif key in ("content_psnr", "content_mae_255"):
                raise ValueError(f"{name} is missing required metric {key}")
        rows.append(row)
        labels.append(name + ("\n(anchor)" if name == anchor else ""))
        lab = row["content_lab_l1"]
        values = ["N/A" if v is None else f"{v:.{precision}f}"
                  for v, precision in zip(row.values(), (2, 2, 2, 2, 4, 4))]
        if lab is not None:
            values[-1] += f" ({lab * 128:.2f})"
        cells.append([name + (" ★" if name == anchor else ""), *values])

    heading = title or _title("Metric Comparison", split, counts, anchor)
    size = (max(12.2, 2.3 * len(rows) + 4), 6.4 + .32 * len(rows))
    with _figure(output_path, heading, size, comparison=True) as axes:
        _bars(axes["A"], labels, rows, "PSNR", "dB", "higher", (_BLUE, _TEAL))
        _bars(axes["B"], labels, rows, "MAE", "0–255", "lower", (_GOLD, _PALETTE[3]))
        axes["C"].axis("off")
        headers = ["Model", "Content PSNR\n(dB)", "Full PSNR\n(dB)", "Content MAE\n(/255)",
                   "Full MAE\n(/255)", "Content SSIM", "Content Lab L1\n(×128 Chroma MAE)"]
        table = axes["C"].table(cellText=cells, colLabels=headers, loc="center", cellLoc="center",
                                colWidths=[.2, .13, .12, .13, .12, .12, .18])
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1, 1.65)
        for (i, _), cell in table.get_celld().items():
            cell.set_edgecolor("#d0dbe3")
            cell.set_facecolor("#eef4f8" if not i else ("white" if i % 2 else "#f8fafc"))
            cell.set_text_props(weight="normal" if i else "bold", color=_INK)
    return Path(output_path)


def plot_colorization_error_diagnostics(
    records_by_model: Mapping[str, Sequence[Mapping[str, Any]]], output_path: str | Path,
    *, split: str = "val", title: str | None = None,
) -> Path:
    """Show shared-bin PSNR distributions and padding inflation."""
    scores, skipped = {}, []
    for name, rows in _models(records_by_model, "records_by_model"):
        scores[name] = [_number(_mapping(r, name), "content_psnr") for r in _sequence(rows, name)]
    values = np.concatenate(list(scores.values()))
    lo, hi = values.min(), values.max()
    bins = np.linspace(lo, hi, min(30, max(8, round(math.sqrt(values.size)))) + 1)
    if hi - lo <= 1e-9:
        bins = np.linspace(lo - .5, hi + .5, 11)
    heading = title or _title("Error Diagnostics", split, set(map(len, scores.values())))
    with _figure(output_path, heading, (13.2, 5)) as axes:
        hist, scatter = axes[0]
        for (name, content), color in zip(scores.items(), cycle(_PALETTE)):
            median = np.median(content)
            hist.hist(content, bins=bins, alpha=.28, color=color, edgecolor=color, lw=1.2,
                      label=f"{name} (med={median:.2f} dB)")
            hist.axvline(median, color=color, ls="--", lw=1.8)
            pairs = [(_number(r, "padding_fraction"), _number(r, "full_psnr") - psnr)
                     for r, psnr in zip(records_by_model[name], content)
                     if r.get("full_psnr") is not None and r.get("padding_fraction") is not None]
            if pairs:
                pads, deltas = zip(*pairs)
                scatter.scatter(pads, deltas, s=22, alpha=.55, color=color, edgecolors="none",
                                label=f"{name} (med Δ={np.median(deltas):+.2f} dB)")
            else:
                skipped.append(name)
        hist.set(title="Per-Image Content PSNR Distribution", xlabel="Content PSNR (dB)", ylabel="Image Count")
        hist.grid(True, ls=":")
        hist.legend(loc="upper left", fontsize=8.5)
        subtitle = "Padding Inflation vs. Padding Fraction"
        if len(skipped) == len(scores):
            scatter.set(title=subtitle, xticks=[], yticks=[])
            scatter.text(.5, .5, "Full-canvas PSNR unavailable\nfor all compared models",
                         ha="center", va="center", fontsize=10.5, color=_MUTED, transform=scatter.transAxes)
        else:
            if skipped:
                subtitle += f"\n(full metrics N/A: {', '.join(skipped)})"
            scatter.set_title(subtitle, fontsize=11)
            scatter.axhline(0, color=_MUTED, ls="--", lw=1.1)
            scatter.set(xlabel="Padding Fraction (1 − content area / canvas area)",
                        ylabel="Full PSNR − Content PSNR (dB)")
            scatter.grid(True, ls=":")
            scatter.legend(loc="upper left", fontsize=8.5)
    return Path(output_path)


def _image(row, key, path_key):
    source = row.get(key, row.get(path_key))
    if source is None:
        raise ValueError(f"missing {key} or {path_key}")
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            return image.convert("RGB")
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if not isinstance(source, np.ndarray):
        raise TypeError(f"{key} must be a path, PIL image or numpy array")
    if source.ndim == 2:
        source = np.repeat(source[..., None], 3, axis=2)
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError(f"invalid {key} image shape")
    if np.issubdtype(source.dtype, np.floating):
        if not np.isfinite(source).all():
            raise ValueError(f"{key} contains non-finite values")
        source = np.round(source * 255 if source.min() >= 0 and source.max() <= 1 else source)
    return np.clip(source, 0, 255).astype(np.uint8)


def _caption(row):
    short = _label(row.get("image_id"), "image_id").rsplit("/", 1)[-1]
    tier = f"[{row['tier'].title()}] " if row.get("tier") else ""
    species = re.sub(r"^\d+\.", "", row.get("class_name") or "").replace("_", " ").strip()
    if len(species) > 26:
        species = species[:23] + "..."
    return tier + (species + "\n" if species else "") + ("..." + short[-19:] if len(short) > 22 else short)


def plot_colorization_qualitative_panel(
    samples: Sequence[Mapping[str, Any]], output_path: str | Path, *, model_names: Sequence[str],
    selection_basis: str = "Anchor Content PSNR", title: str | None = None,
) -> Path:
    """Render grayscale, model predictions and original RGB side by side."""
    names = [_label(n, "model name") for n in _sequence(model_names, "model_names")]
    if len(set(names)) != len(names):
        raise ValueError("model_names must be unique")
    rows, cols = len(_sequence(samples, "samples")), len(names) + 2
    heading = title or f"Task 2 Colorization Qualitative Comparison — Selection: {selection_basis}"
    with _figure(output_path, heading, (2.85 * cols, 3.05 * rows + .7), rows=rows, cols=cols, panel=True) as axes:
        for i, sample in enumerate(samples):
            caption = _caption(_mapping(sample, "sample"))
            cells = [("Grayscale Input (L)", _image(sample, "gray", "gray_path"), caption)]
            predictions = _mapping(sample.get("predictions"), "predictions")
            for name in names:
                if name not in predictions:
                    raise ValueError(f"missing model {name}")
                pred = _mapping(predictions[name], name)
                stats = f"PSNR {_number(pred, 'content_psnr'):.2f} dB | MAE {_number(pred, 'content_mae_255'):.2f}"
                cells.append((name, _image(pred, "image", "pred_path"), stats))
            cells.append(("Original RGB", _image(sample, "target", "target_path"), ""))
            for ax, (header, image, detail) in zip(axes[i], cells):
                ax.imshow(image)
                label = header + "\n" + detail if i == 0 else detail
                ax.set_title(label.rstrip(), fontsize=8.6 if detail else 9.2, color=_INK)
                ax.axis("off")
    return Path(output_path)


def _paths(arguments, kind):
    seen = set()
    for raw in arguments:
        label, sep, value = raw.partition("=")
        if sep and (not label.strip() or not value.strip()):
            raise ValueError(f"invalid label=path argument: {raw!r}")
        path = Path(value.strip() if sep else raw)
        default = path.name if kind == "run" else path.parent.name or path.stem
        name = label.strip() if sep else default
        if name in seen:
            raise ValueError(f"duplicate {kind} label {name!r}; disambiguate with label=path")
        seen.add(name)
        yield name, path


def _samples(selected, records, lookup):
    samples = []
    for i, tier in selected:
        row = records[i]
        predictions = {name: rows[row["image_id"]] for name, rows in lookup.items()}
        paths = [row.get("gray_path"), row.get("target_path")]
        paths.extend(pred.get("pred_path") for pred in predictions.values())
        if not all(isinstance(p, str) and Path(p).is_file() for p in paths):
            return []
        samples.append(dict(row, tier=tier, predictions=predictions))
    return samples


def _generate(args):
    runs = {name: load_colorization_run(path) for name, path in _paths(args.runs, "run")}
    ids = validate_aligned_runs(runs)
    anchor = next(iter(runs)) if args.anchor is None else args.anchor
    if anchor not in runs:
        matches = [name for name, run in runs.items() if run["label"] == anchor]
        if len(matches) != 1:
            raise ValueError(f"unknown anchor {anchor!r}; available runs: {list(runs)}")
        anchor = matches[0]
    split = runs[anchor]["split"]
    summaries = {name: run["summary"] for name, run in runs.items()}
    records = {name: run["records"] for name, run in runs.items()}
    artifacts = {}

    def render(key, plot, data, **options):
        artifacts[key] = str(plot(data, args.output_dir / f"{key}.png", **options))

    if args.histories:
        histories = {name: json.loads(path.read_text(encoding="utf-8"))
                     for name, path in _paths(args.histories, "history")}
        types = {name: str(s["loss_type"]) for name, s in summaries.items() if s.get("loss_type")}
        render("training_curves", plot_colorization_training_curves, histories, loss_types=types)
    render("metric_comparison", plot_colorization_metric_comparison, summaries, split=split, anchor=anchor)
    render("error_diagnostics", plot_colorization_error_diagnostics, records, split=split)
    lookup = {name: {r["image_id"]: r for r in rows} for name, rows in records.items()}
    ranked = select_qualitative_indices(records[anchor], num_best=args.num_best,
                                        num_median=args.num_median, num_worst=args.num_worst)
    indices = select_random_indices(records[anchor], count=args.num_random, seed=args.seed)
    for key, selection, basis in (
        ("best_median_worst", ranked, f"{anchor} Content PSNR (Best / Median / Worst)"),
        ("random", [(i, "random") for i in indices], f"Seeded Random (seed={args.seed})"),
    ):
        samples = _samples(selection, records[anchor], lookup)
        if samples:
            render(f"qualitative_{key}", plot_colorization_qualitative_panel, samples,
                   model_names=list(runs), selection_basis=basis)

    models = []
    for name, summary in summaries.items():
        means = _means(summary, (*_METRICS, "full_lab_l1"))
        values = {k: None if v is None else float(v) for k, v in means.items()}
        lab = values["content_lab_l1"]
        models.append(dict(label=name, is_anchor=name == anchor, split=split, num_samples=len(ids),
                           loss_type=summary.get("loss_type"), masked_loss=summary.get("masked_loss"),
                           protocol=(summary.get("provenance") or {}).get("protocol"), **values,
                           content_lab_chroma_mae=None if lab is None else lab * 128))
    table = dict(split=split, anchor=anchor, num_samples=len(ids), models=models)
    path = args.output_dir / "comparison_table.json"
    path.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return dict(artifacts, comparison_table=str(path))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare saved Task 2 colorization runs.")
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories ([label=]path)")
    parser.add_argument("--histories", nargs="*", help="Training histories ([label=]path)")
    parser.add_argument("--anchor", help="Ranking label or directory name (default: first run)")
    parser.add_argument("--output-dir", type=Path, required=True)
    for tier in ("best", "median", "worst", "random"):
        parser.add_argument(f"--num-{tier}", type=int, default=4 if tier == "random" else 2)
    parser.add_argument("--seed", type=int, default=42)
    try:
        print(json.dumps(_generate(parser.parse_args(argv)), indent=2, allow_nan=False))
    except (ValueError, TypeError, FileNotFoundError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

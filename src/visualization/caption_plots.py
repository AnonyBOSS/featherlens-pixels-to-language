"""Visualization and explainability figures for Task 3 image captioning."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import sys
import textwrap
from typing import Any

import numpy as np
from PIL import Image
import torch

from src.models.contracts import fit_and_pad_with_mask

__all__ = [
    "plot_attention_grid",
    "plot_caption_metric_comparison",
    "plot_caption_training_curves",
    "plot_qualitative_panel",
    "select_qualitative_indices",
]

_BLUE = "#2563a6"
_TEAL = "#138c89"
_INK = "#17324d"
_MUTED = "#526779"
_GOLD = "#c27617"
_PALETTE = (_BLUE, _TEAL, _GOLD, "#b84a62", "#6b5ca5", "#2d8a56")
_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelcolor": _INK,
    "axes.titlecolor": _INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#b7c5cf",
    "xtick.color": _MUTED,
    "ytick.color": _MUTED,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "grid.color": "#e2e9ef",
    "grid.linewidth": 0.7,
}


def _pyplot():
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if plt.get_backend().lower() != "agg":
        plt.switch_backend("Agg")
    return plt


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0")
    return value


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _save_figure(fig: Any, output_path: str | Path) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200, bbox_inches="tight")
    return destination


def plot_caption_training_curves(
    histories: Mapping[str, Sequence[Mapping[str, Any]]],
    output_path: str | Path,
    *,
    title: str = "Task 3 Captioning Training & Validation Loss",
) -> Path:
    """Plot side-by-side train and validation loss curves for one or more decoders."""
    if not isinstance(histories, Mapping) or not histories:
        raise ValueError("histories must be a non-empty mapping")

    parsed: list[tuple[str, list[tuple[int, float, float]]]] = []
    for model_name, rows in histories.items():
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("history keys must be non-empty strings")
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
            raise ValueError(f"history for {model_name!r} must be a non-empty sequence")
        model_rows: list[tuple[int, float, float]] = []
        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise TypeError(f"history[{model_name!r}][{idx}] must be a mapping")
            for required in ("epoch", "train_loss", "val_loss"):
                if required not in row:
                    raise ValueError(
                        f"history[{model_name!r}][{idx}] is missing {required!r}"
                    )
            epoch = _positive_int(row["epoch"], f"{model_name}.epoch")
            train_loss = _finite_float(row["train_loss"], f"{model_name}.train_loss")
            val_loss = _finite_float(row["val_loss"], f"{model_name}.val_loss")
            model_rows.append((epoch, train_loss, val_loss))
        parsed.append((model_name, model_rows))

    plt = _pyplot()
    with plt.rc_context(_STYLE):
        fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(12.5, 4.8))
        try:
            for idx, (model_name, model_rows) in enumerate(parsed):
                color = _PALETTE[idx % len(_PALETTE)]
                epochs = [r[0] for r in model_rows]
                train_losses = [r[1] for r in model_rows]
                val_losses = [r[2] for r in model_rows]

                ax_train.plot(
                    epochs,
                    train_losses,
                    marker="o",
                    markersize=4,
                    linewidth=2.0,
                    color=color,
                    label=model_name,
                )

                best_ep, _, best_val = min(model_rows, key=lambda r: (r[2], r[0]))
                ax_val.plot(
                    epochs,
                    val_losses,
                    marker="s",
                    markersize=4,
                    linestyle="--",
                    linewidth=2.0,
                    color=color,
                    label=f"{model_name} (best={best_val:.4f} @ ep {best_ep})",
                )
                ax_val.scatter(
                    [best_ep],
                    [best_val],
                    s=70,
                    color=color,
                    edgecolor=_INK,
                    zorder=5,
                )

            for ax, subtitle in ((ax_train, "Train Loss"), (ax_val, "Validation Loss")):
                ax.set_title(subtitle)
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Cross-Entropy Loss (per token)")
                ax.grid(True, linestyle=":")
                ax.legend(loc="upper right", fontsize=9)

            fig.suptitle(title, fontsize=13, fontweight="bold", color=_INK, y=1.02)
            fig.tight_layout()
            return _save_figure(fig, output_path)
        finally:
            plt.close(fig)


def plot_caption_metric_comparison(
    results: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
    *,
    metrics: Sequence[str] = ("bleu_1", "bleu_4", "rouge_l"),
    title: str = "Task 3 Captioning Metric Comparison",
) -> Path:
    """Plot a grouped bar chart comparing caption models or decoding settings."""
    if not isinstance(results, Mapping) or not results:
        raise ValueError("results must be a non-empty mapping")
    if isinstance(metrics, (str, bytes)) or not isinstance(metrics, Sequence) or not metrics:
        raise ValueError("metrics must be a non-empty sequence of metric names")
    metric_names = list(metrics)
    for m in metric_names:
        if not isinstance(m, str) or not m.strip():
            raise ValueError("each metric name must be a non-empty string")

    model_names = list(results.keys())
    matrix: list[list[float]] = []
    for model_name in model_names:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("result keys must be non-empty strings")
        entry = results[model_name]
        if not isinstance(entry, Mapping):
            raise TypeError(f"results[{model_name!r}] must be a mapping")
        row: list[float] = []
        for metric in metric_names:
            if metric not in entry:
                raise ValueError(f"results[{model_name!r}] is missing metric {metric!r}")
            val = _finite_float(entry[metric], f"{model_name}.{metric}")
            if val < 0.0:
                raise ValueError(f"{model_name}.{metric} must be non-negative")
            row.append(val)
        matrix.append(row)

    plt = _pyplot()
    with plt.rc_context(_STYLE):
        width_fig = max(7.5, 2.4 * len(metric_names) + 1.5)
        fig, ax = plt.subplots(figsize=(width_fig, 4.8))
        try:
            n_models = len(model_names)
            group_x = np.arange(len(metric_names), dtype=float)
            bar_width = min(0.75 / n_models, 0.32)
            offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * bar_width

            max_val = max(val for row in matrix for val in row)
            top = 0.1 if max_val <= 0.0 else max_val * 1.18

            for m_idx, model_name in enumerate(model_names):
                vals = matrix[m_idx]
                bars = ax.bar(
                    group_x + offsets[m_idx],
                    vals,
                    width=bar_width * 0.92,
                    color=_PALETTE[m_idx % len(_PALETTE)],
                    label=model_name,
                )
                for bar in bars:
                    height = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        height + top * 0.015,
                        f"{height:.4f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color=_INK,
                    )

            ax.set_xticks(group_x)
            ax.set_xticklabels(
                [m.upper().replace("_", "-") for m in metric_names], fontsize=10
            )
            ax.set_ylim(0.0, top)
            ax.set_ylabel("Score")
            ax.set_title(title)
            ax.grid(True, axis="y", linestyle=":")
            ax.set_axisbelow(True)
            ax.legend(loc="upper right", fontsize=9)
            fig.tight_layout()
            return _save_figure(fig, output_path)
        finally:
            plt.close(fig)


def plot_attention_grid(
    image: Image.Image,
    tokens: Sequence[str],
    attention_weights: np.ndarray | torch.Tensor,
    output_path: str | Path,
    *,
    image_size: int = 224,
    max_tokens: int = 16,
    cols: int = 4,
    title: str | None = None,
) -> Path:
    """Overlay step-by-step spatial attention weights onto the white-padded image."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    _positive_int(image_size, "image_size")
    _positive_int(max_tokens, "max_tokens")
    _positive_int(cols, "cols")
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence) or not tokens:
        raise ValueError("tokens must be a non-empty sequence of strings")
    if any(not isinstance(tok, str) for tok in tokens):
        raise TypeError("every token in tokens must be a str")

    raw_attn = (
        attention_weights.detach().cpu().numpy()
        if isinstance(attention_weights, torch.Tensor)
        else np.asarray(attention_weights)
    )
    if raw_attn.ndim != 2:
        raise ValueError("attention_weights must be 2D with shape [T, L]")
    steps, num_cells = raw_attn.shape
    if steps != len(tokens) or steps < 1 or num_cells < 1:
        raise ValueError(
            "attention_weights shape [T, L] must be non-empty and match len(tokens)"
        )
    if not np.isfinite(raw_attn).all():
        raise ValueError("attention_weights must contain only finite values")
    grid_side = math.isqrt(num_cells)
    if grid_side * grid_side != num_cells:
        raise ValueError(
            f"attention_weights last dimension L={num_cells} must be a perfect square"
        )

    padded_img, _, _ = fit_and_pad_with_mask(image, size=image_size)
    try:
        padded_arr = np.asarray(padded_img)
    finally:
        padded_img.close()

    shown = min(steps, max_tokens)
    total_tiles = 1 + shown
    ncols = min(cols, total_tiles)
    nrows = math.ceil(total_tiles / ncols)

    plt = _pyplot()
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.1 * nrows))
        axes_grid = np.atleast_1d(axes).reshape(-1)
        try:
            axes_grid[0].imshow(padded_arr)
            axes_grid[0].set_title(f"Input ({image_size}x{image_size})", fontsize=10)
            axes_grid[0].axis("off")

            for step in range(shown):
                ax = axes_grid[step + 1]
                grid = raw_attn[step].reshape(grid_side, grid_side).astype(np.float32)
                low, high = float(grid.min()), float(grid.max())
                if high - low <= 1e-12:
                    norm_grid = np.zeros_like(grid, dtype=np.float32)
                else:
                    norm_grid = ((grid - low) / (high - low)).astype(np.float32)

                with Image.fromarray(norm_grid) as grid_pil:
                    with grid_pil.resize(
                        (image_size, image_size), resample=Image.Resampling.BILINEAR
                    ) as up_pil:
                        heatmap = np.clip(np.asarray(up_pil, dtype=np.float32), 0.0, 1.0)

                ax.imshow(padded_arr)
                ax.imshow(heatmap, cmap="inferno", alpha=0.5, vmin=0.0, vmax=1.0)
                ax.set_title(f"{step + 1}. {tokens[step]}", fontsize=10)
                ax.axis("off")

            for extra_ax in axes_grid[total_tiles:]:
                extra_ax.axis("off")

            if title:
                fig.suptitle(title, fontsize=13, fontweight="bold", color=_INK, y=1.01)
            fig.tight_layout()
            return _save_figure(fig, output_path)
        finally:
            plt.close(fig)


def plot_qualitative_panel(
    samples: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    *,
    image_size: int = 224,
    title: str = "Task 3 Qualitative Caption Comparison",
) -> Path:
    """Render a multi-row qualitative comparison panel of images, refs, and predictions."""
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence) or not samples:
        raise ValueError("samples must be a non-empty sequence of mappings")
    _positive_int(image_size, "image_size")

    validated: list[tuple[np.ndarray, str, list[str], list[tuple[str, str]]]] = []
    for idx, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise TypeError(f"samples[{idx}] must be a mapping")
        img = sample.get("image")
        if not isinstance(img, Image.Image):
            raise TypeError(f"samples[{idx}]['image'] must be a PIL.Image.Image")
        label = sample.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"samples[{idx}]['label'] must be a non-empty string")
        refs = sample.get("references")
        if (
            isinstance(refs, (str, bytes))
            or not isinstance(refs, Sequence)
            or not refs
            or any(not isinstance(r, str) for r in refs)
        ):
            raise ValueError(
                f"samples[{idx}]['references'] must be a non-empty sequence of strings"
            )
        preds = sample.get("predictions")
        if not isinstance(preds, Mapping) or not preds:
            raise ValueError(
                f"samples[{idx}]['predictions'] must be a non-empty mapping"
            )
        pred_items: list[tuple[str, str]] = []
        for model_name, pred_text in preds.items():
            if not isinstance(model_name, str) or not isinstance(pred_text, str):
                raise TypeError(
                    f"samples[{idx}]['predictions'] must map str to str"
                )
            pred_items.append((model_name, pred_text))

        padded_img, _, _ = fit_and_pad_with_mask(img, size=image_size)
        try:
            padded_arr = np.asarray(padded_img).copy()
        finally:
            padded_img.close()
        validated.append((padded_arr, label, list(refs[:2]), pred_items))

    n_rows = len(validated)
    plt = _pyplot()
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(
            n_rows,
            2,
            figsize=(11.5, 3.2 * n_rows),
            gridspec_kw={"width_ratios": [1.0, 2.3]},
            layout="constrained",
        )
        axes_2d = np.asarray(axes).reshape(n_rows, 2)
        try:
            for row_idx, (img_arr, label, refs, pred_items) in enumerate(validated):
                ax_img = axes_2d[row_idx, 0]
                ax_txt = axes_2d[row_idx, 1]

                ax_img.imshow(img_arr)
                ax_img.set_title(label, fontsize=10, fontweight="bold", color=_INK)
                ax_img.axis("off")

                lines = [
                    textwrap.fill(f"Ref {r_i + 1}: {ref}", width=72)
                    for r_i, ref in enumerate(refs)
                ]
                lines.append("")
                for model_name, pred_text in pred_items:
                    lines.append(
                        textwrap.fill(f"{model_name}: {pred_text}", width=72)
                    )

                ax_txt.axis("off")
                ax_txt.text(
                    0.02,
                    0.94,
                    "\n".join(lines),
                    va="top",
                    ha="left",
                    fontsize=9.5,
                    color=_INK,
                    linespacing=1.35,
                    transform=ax_txt.transAxes,
                    bbox={
                        "boxstyle": "round,pad=0.5",
                        "facecolor": "#f8fafc",
                        "edgecolor": "#d0dbe3",
                    },
                )

            fig.suptitle(title, fontsize=13, fontweight="bold", color=_INK)
            return _save_figure(fig, output_path)
        finally:
            plt.close(fig)


def select_qualitative_indices(
    scores: Sequence[float],
    *,
    num_best: int = 2,
    num_median: int = 2,
    num_worst: int = 2,
) -> dict[str, list[int]]:
    """Deterministically select disjoint best, median, and worst sample indices."""
    if isinstance(scores, (str, bytes)) or not isinstance(scores, Sequence) or not scores:
        raise ValueError("scores must be a non-empty sequence of numbers")
    _non_negative_int(num_best, "num_best")
    _non_negative_int(num_median, "num_median")
    _non_negative_int(num_worst, "num_worst")

    validated = [_finite_float(score, f"scores[{idx}]") for idx, score in enumerate(scores)]
    ranked = sorted(range(len(validated)), key=lambda idx: (validated[idx], idx))

    used: set[int] = set()
    best: list[int] = []
    for idx in reversed(ranked):
        if len(best) >= num_best:
            break
        best.append(idx)
        used.add(idx)

    worst: list[int] = []
    for idx in ranked:
        if len(worst) >= num_worst:
            break
        if idx not in used:
            worst.append(idx)
            used.add(idx)

    remaining = [idx for idx in ranked if idx not in used]
    median: list[int] = []
    while len(median) < num_median and remaining:
        mid = len(remaining) // 2
        median.append(remaining.pop(mid))

    return {"best": best, "median": median, "worst": worst}

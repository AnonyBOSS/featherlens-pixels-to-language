"""Saved colorization run validation and deterministic sample selection."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import islice
import json
import math
from pathlib import Path
import random
import re
from typing import Any

_SPLITS = ("train", "val", "test")
_METRICS_FILE = re.compile(r"colorization_(train|val|test)_metrics\.json")


def _sequence(values, name):
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ValueError(f"{name} must be a non-empty sequence")
    return values


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(row, key):
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{key} must be a finite number")
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return float(value)


def _ids(records, name="records", *, strict=False):
    ids = []
    for i, row in enumerate(_sequence(records, name)):
        key = _mapping(row, f"{name}[{i}]").get("image_id")
        if strict:
            _label(key, f"{name}[{i}].image_id")
        elif key is not None and not isinstance(key, str):
            raise TypeError("image_id must be a string")
        ids.append(str(i) if key is None else key)
    if strict and len(set(ids)) != len(ids):
        raise ValueError(f"duplicate image_id in {name}")
    return ids


def load_colorization_run(run_dir: str | Path) -> dict[str, Any]:
    """Read one colorization evaluation summary and its sibling records."""
    path = Path(run_dir)
    files = list(path.glob("*_metrics.json"))
    matches = [m for f in files if (m := _METRICS_FILE.fullmatch(f.name))]
    if not matches:
        raise FileNotFoundError(f"no colorization_*_metrics.json found in {path}")
    if len(files) != 1:
        raise ValueError(f"ambiguous metrics files in {path}")
    sibling = path / files[0].name.replace("_metrics.json", "_per_image.jsonl")
    if not sibling.is_file():
        raise FileNotFoundError(f"missing sibling per-image JSONL {sibling}")
    if len(list(path.glob("*_per_image.jsonl"))) > 1:
        raise ValueError(f"ambiguous per-image files in {path}")
    summary = json.loads(files[0].read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or not isinstance(summary.get("metrics"), dict):
        raise ValueError(f"{files[0]} must contain a metrics mapping")
    split = matches[0][1]
    if summary.get("split") != split:
        raise ValueError(f"split mismatch in {files[0]}")
    with sibling.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not records or not all(isinstance(row, dict) for row in records):
        raise ValueError(f"{sibling} must contain one or more JSON objects")
    _ids(records, str(sibling), strict=True)
    count = summary.get("num_samples")
    if count is not None and _integer(count, "num_samples", 1) != len(records):
        raise ValueError(f"sample count mismatch in {path}")
    return dict(label=path.name, summary=summary, records=records, split=split, run_dir=str(path))


def validate_aligned_runs(
    runs: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Return IDs in first-run order after checking split and membership."""
    if isinstance(runs, Mapping):
        runs = list(runs.values())
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence or mapping")
    for i, run in enumerate(_sequence(runs, "runs")):
        split = _mapping(run, f"runs[{i}]").get("split")
        if split not in _SPLITS:
            raise ValueError(f"invalid split {split!r}")
        ids = _ids(run.get("records"), f"runs[{i}].records", strict=True)
        if i == 0:
            ordered, reference = ids, set(ids)
        elif split != runs[0]["split"]:
            raise ValueError(f"split mismatch in runs[{i}]")
        elif set(ids) != reference:
            raise ValueError(f"image_id alignment mismatch in runs[{i}]: "
                             f"{len(reference.difference(ids))} missing, {len(set(ids) - reference)} extra")
    return ordered


def select_qualitative_indices(
    records: Sequence[Mapping[str, Any]], *, metric: str = "content_psnr",
    num_best: int = 2, num_median: int = 2, num_worst: int = 2,
) -> list[tuple[int, str]]:
    """Allocate scarce rows round-robin, then rank each tier with ID tie-breaks."""
    ids = _ids(records)
    _label(metric, "metric")
    if any(row.get(metric) is None for row in records):
        raise ValueError(f"missing finite metric {metric!r}")
    scores = [_number(row, metric) for row in records]
    limits = {"best": _integer(num_best, "num_best"), "worst": _integer(num_worst, "num_worst"),
              "median": _integer(num_median, "num_median")}
    slots = (tier for i in range(max(limits.values())) for tier, limit in limits.items() if i < limit)
    quota = Counter(islice(slots, len(ids)))
    best = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))[:quota["best"]]
    used = set(best)
    remaining = sorted((i for i in range(len(ids)) if i not in used), key=lambda i: (scores[i], ids[i]))
    worst, middle = remaining[:quota["worst"]], remaining[quota["worst"]:]
    median = [middle.pop(len(middle) // 2) for _ in range(quota["median"])]
    return [(i, tier) for tier, picks in (("best", best), ("median", median), ("worst", worst))
            for i in picks]


def select_random_indices(
    records: Sequence[Mapping[str, Any]], *, count: int = 4, seed: int = 42,
) -> list[int]:
    """Sample in stable image ID order."""
    ids = _ids(records)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    ordered = sorted(range(len(ids)), key=ids.__getitem__)
    return random.Random(seed).sample(ordered, min(len(ids), _integer(count, "count")))

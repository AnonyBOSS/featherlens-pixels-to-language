"""Task 3 caption analysis: trivial baselines, caption collapse, significance and decoding sweeps.

These answer the questions a high BLEU on CUB raises (review F1, F5, F12):

* ``baselines``: what BLEU does one fixed caption get, and what does copying the
  caption of the nearest train image get? The constant caption is either the most
  frequent train caption or the train caption with the best ``val`` BLEU-4 (picked
  on ``val`` only, then scored once on each partition).
* ``collapse``: how many distinct captions a model emits, which ones dominate, and
  how that compares with one human reference per image.
* ``colours``: colour hallucination: how often a colour word in a generated caption
  appears in none of the image's references, and how often a colour most
  references agree on is missing.
* ``bootstrap``: a paired bootstrap over images for the BLEU-4 / ROUGE-L gap
  between two prediction files of the same split.
* ``sweep``: beam size x length penalty grid for one checkpoint on one split.

Usage::

    python -m src.evaluation.caption_analysis baselines --config configs/caption_transformer.yaml \\
        --partitions val test --allow-official-test --output-dir outputs/caption_analysis
    python -m src.evaluation.caption_analysis collapse PRED.jsonl [PRED.jsonl ...] --output-dir DIR
    python -m src.evaluation.caption_analysis bootstrap A.jsonl B.jsonl --output-dir DIR
    python -m src.evaluation.caption_analysis sweep --checkpoint outputs/cap_transf/best.pt \\
        --partition val --beam-sizes 1 3 5 --length-penalties 0.0 0.7 1.0 1.3 --output-dir DIR
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch

from src.data.captioning import load_spatial_cache, load_split_captions, tokenize_caption
from src.evaluation.caption_metrics import caption_diversity, evaluate_captions, sentence_rouge_l

__all__ = [
    "COLOUR_WORDS",
    "best_constant_caption",
    "collapse_report",
    "colour_report",
    "consensus_caption",
    "most_frequent_caption",
    "nearest_neighbour_captions",
    "paired_bootstrap",
    "pool_features",
]

_N = (1, 2, 3, 4)


def _ngrams(tokens: tuple[str, ...], n: int) -> Counter:
    return Counter(tokens[i:i + n] for i in range(len(tokens) - n + 1))


def _text(tokens: tuple[str, ...]) -> str:
    return " ".join(tokens)


# --- constant-caption baselines ----------------------------------------------------


def most_frequent_caption(train_captions: Mapping[int, Sequence[str]]) -> str:
    """The most frequent train caption after tokenization (ties: alphabetical)."""
    counts = Counter(tokenize_caption(text) for refs in train_captions.values() for text in refs)
    counts.pop((), None)
    if not counts:
        raise ValueError("no non-empty train captions")
    best = min(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    return _text(best)


class _ConstantScorer:
    """Fast corpus BLEU for the same hypothesis on every image of one split.

    Matches :func:`src.evaluation.caption_metrics.bleu_scores` (closest reference
    length, clipped counts, epsilon smoothing) for a constant hypothesis.
    """

    def __init__(self, references: Sequence[Sequence[str]], smooth_epsilon: float = 0.1):
        self.epsilon = smooth_epsilon
        self.ref_lengths: list[list[int]] = []
        self.max_counts: list[dict[tuple[str, ...], int]] = []
        for refs in references:
            tokenized = [tokenize_caption(ref) for ref in refs]
            self.ref_lengths.append([len(tokens) for tokens in tokenized])
            best: dict[tuple[str, ...], int] = {}
            for tokens in tokenized:
                for n in _N:
                    for gram, count in _ngrams(tokens, n).items():
                        if count > best.get(gram, 0):
                            best[gram] = count
            self.max_counts.append(best)

    def bleu_4(self, hypothesis: tuple[str, ...]) -> float:
        hyp_len = len(hypothesis)
        if hyp_len == 0:
            return 0.0
        grams = {n: _ngrams(hypothesis, n) for n in _N}
        clipped = dict.fromkeys(_N, 0)
        ref_total = 0
        for lengths, best in zip(self.ref_lengths, self.max_counts):
            ref_total += min(lengths, key=lambda length: (abs(length - hyp_len), length))
            for n in _N:
                clipped[n] += sum(min(count, best.get(gram, 0)) for gram, count in grams[n].items())
        images = len(self.max_counts)
        if clipped[1] == 0:
            return 0.0
        log_sum = 0.0
        for n in _N:
            total = sum(grams[n].values()) * images
            if total == 0:
                return 0.0
            log_sum += math.log(clipped[n] / total if clipped[n] else self.epsilon / total)
        hyp_total = hyp_len * images
        penalty = 1.0 if hyp_total >= ref_total else math.exp(1.0 - ref_total / hyp_total)
        return penalty * math.exp(log_sum / 4)


def best_constant_caption(
    train_captions: Mapping[int, Sequence[str]],
    val_references: Sequence[Sequence[str]],
    *,
    max_candidates: int = 2000,
) -> tuple[str, float]:
    """The train caption that, used for every ``val`` image, gets the best corpus BLEU-4.

    Candidates are the ``max_candidates`` most frequent distinct train captions.
    Selection uses ``val`` only; return ``(caption, val_bleu_4)``.
    """
    counts = Counter(tokenize_caption(text) for refs in train_captions.values() for text in refs)
    counts.pop((), None)
    candidates = [tokens for tokens, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    scorer = _ConstantScorer(val_references)
    best_tokens, best_score = candidates[0], -1.0
    for tokens in candidates[:max_candidates]:
        score = scorer.bleu_4(tokens)
        if score > best_score:
            best_tokens, best_score = tokens, score
    return _text(best_tokens), best_score


# --- nearest-neighbour baseline ----------------------------------------------------


def pool_features(cache: Mapping[str, Any]) -> torch.Tensor:
    """Mean-pool ``[N, L, D]`` spatial tokens to L2-normalized ``[N, D]`` float32."""
    pooled = cache["features"].float().mean(dim=1)
    return torch.nn.functional.normalize(pooled, dim=1)


def consensus_caption(references: Sequence[str]) -> str:
    """The reference with the highest mean ROUGE-L against the image's other references."""
    if len(references) == 1:
        return references[0]
    scores = [
        sum(sentence_rouge_l(ref, [other])["rouge_l"] for j, other in enumerate(references) if j != i)
        for i, ref in enumerate(references)
    ]
    return references[max(range(len(references)), key=lambda i: (scores[i], -i))]


def nearest_neighbour_captions(
    query_features: torch.Tensor,
    train_features: torch.Tensor,
    train_references: Sequence[Sequence[str]],
    *,
    batch_size: int = 1024,
) -> tuple[list[str], list[int]]:
    """Caption each query with the consensus caption of its nearest train image (cosine).

    Returns ``(captions, train_indices)``. Features must come from
    :func:`pool_features`.
    """
    neighbours: list[int] = []
    for start in range(0, query_features.shape[0], batch_size):
        similarity = query_features[start:start + batch_size] @ train_features.T
        neighbours.extend(similarity.argmax(dim=1).tolist())
    cache: dict[int, str] = {}
    captions = []
    for index in neighbours:
        if index not in cache:
            cache[index] = consensus_caption(list(train_references[index]))
        captions.append(cache[index])
    return captions, neighbours


# --- caption collapse ----------------------------------------------------------------


def collapse_report(hypotheses: Sequence[str], references: Sequence[Sequence[str]], *, top: int = 10) -> dict[str, Any]:
    """Diversity of generated captions next to one human reference per image."""
    counts = Counter(_text(tokenize_caption(hyp)) for hyp in hypotheses)
    images = len(hypotheses)
    ranked = counts.most_common()
    human = [refs[0] for refs in references]
    return {
        "num_images": images,
        "model": caption_diversity(list(hypotheses)),
        "human_first_reference": caption_diversity(human),
        "top_captions": [
            {"caption": caption, "count": count, "share_pct": 100.0 * count / images}
            for caption, count in ranked[:top]
        ],
        "top_1_share_pct": 100.0 * ranked[0][1] / images,
        "top_10_share_pct": 100.0 * sum(count for _, count in ranked[:10]) / images,
        "singleton_captions": sum(1 for _, count in ranked if count == 1),
    }


# --- colour hallucination ----------------------------------------------------------

# Plumage colour words that occur in CUB captions; synonyms map to one name.
COLOUR_WORDS = {
    "black": "black", "white": "white", "red": "red", "yellow": "yellow", "blue": "blue",
    "brown": "brown", "grey": "grey", "gray": "grey", "orange": "orange", "green": "green",
    "purple": "purple", "pink": "pink", "olive": "olive", "tan": "tan", "buff": "buff",
    "rufous": "rufous", "chestnut": "chestnut", "golden": "gold", "gold": "gold",
    "cream": "cream", "beige": "beige", "teal": "teal", "maroon": "maroon", "crimson": "crimson",
    "iridescent": "iridescent", "silver": "silver", "rust": "rust", "rusty": "rust",
}


def _colours(text: str) -> set[str]:
    return {COLOUR_WORDS[token] for token in tokenize_caption(text) if token in COLOUR_WORDS}


def colour_report(
    hypotheses: Sequence[str], references: Sequence[Sequence[str]], *, consensus: int = 3,
) -> dict[str, Any]:
    """Colour hallucination and omission rates of generated captions.

    A colour in a caption is *hallucinated* when none of the image's references
    names it. A colour is a *consensus colour* when at least ``consensus``
    references name it; it is *missed* when the caption does not. Rates are per
    colour mention, plus the share of images with at least one hallucinated colour.
    """
    if len(hypotheses) != len(references) or not hypotheses:
        raise ValueError("hypotheses and references must be non-empty and the same length")
    mentions = hallucinated = consensus_total = consensus_found = images_with_error = 0
    per_colour: dict[str, dict[str, int]] = {}
    for hyp, refs in zip(hypotheses, references):
        said = _colours(hyp)
        ref_sets = [_colours(ref) for ref in refs]
        seen = set().union(*ref_sets) if ref_sets else set()
        agreed = {c for c in seen if sum(c in r for r in ref_sets) >= consensus}
        wrong = said - seen
        mentions += len(said)
        hallucinated += len(wrong)
        images_with_error += bool(wrong)
        consensus_total += len(agreed)
        consensus_found += len(agreed & said)
        for colour in said:
            row = per_colour.setdefault(colour, {"mentions": 0, "hallucinated": 0})
            row["mentions"] += 1
            row["hallucinated"] += colour in wrong
    return {
        "num_images": len(hypotheses),
        "colour_mentions": mentions,
        "hallucinated_mentions": hallucinated,
        "hallucination_rate_pct": 100.0 * hallucinated / mentions if mentions else 0.0,
        "images_with_hallucinated_colour_pct": 100.0 * images_with_error / len(hypotheses),
        "consensus_colours": consensus_total,
        "consensus_recall_pct": 100.0 * consensus_found / consensus_total if consensus_total else 0.0,
        "per_colour": dict(sorted(per_colour.items(), key=lambda item: -item[1]["mentions"])),
    }


# --- paired bootstrap ----------------------------------------------------------------


def _image_stats(hyp: str, refs: Sequence[str]) -> list[float]:
    tokens = tokenize_caption(hyp)
    ref_tokens = [tokenize_caption(ref) for ref in refs]
    row = [float(len(tokens))]
    row.append(float(min((len(ref) for ref in ref_tokens), key=lambda length: (abs(length - len(tokens)), length))))
    for n in _N:
        grams = _ngrams(tokens, n)
        best: dict[tuple[str, ...], int] = {}
        for ref in ref_tokens:
            for gram, count in _ngrams(ref, n).items():
                if gram in grams and count > best.get(gram, 0):
                    best[gram] = count
        row.append(float(sum(min(count, best.get(gram, 0)) for gram, count in grams.items())))
        row.append(float(sum(grams.values())))
    row.append(sentence_rouge_l(hyp, list(refs))["rouge_l"])
    return row


def _bleu_4_from_sums(sums: torch.Tensor, epsilon: float = 0.1) -> torch.Tensor:
    """Corpus BLEU-4 from summed per-image stats; ``sums`` is ``[R, 11]``."""
    hyp_len, ref_len = sums[:, 0], sums[:, 1]
    log_sum = torch.zeros_like(hyp_len)
    for k, n in enumerate(_N):
        clipped, total = sums[:, 2 + 2 * k], sums[:, 3 + 2 * k]
        precision = torch.where(clipped > 0, clipped / total.clamp(min=1), epsilon / total.clamp(min=1))
        log_sum = log_sum + precision.log()
    penalty = torch.where(hyp_len >= ref_len, torch.ones_like(hyp_len), torch.exp(1 - ref_len / hyp_len.clamp(min=1)))
    return penalty * torch.exp(log_sum / 4)


def paired_bootstrap(
    hyps_a: Sequence[str],
    hyps_b: Sequence[str],
    references: Sequence[Sequence[str]],
    *,
    samples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap over images for ``A - B`` corpus BLEU-4 and mean ROUGE-L.

    Both systems are scored on the same resampled images each round. Returns the
    observed gaps, 95% percentile intervals, and the share of rounds where A wins.
    """
    if not (len(hyps_a) == len(hyps_b) == len(references)) or not references:
        raise ValueError("hyps_a, hyps_b and references must be non-empty and the same length")
    stats_a = torch.tensor([_image_stats(h, r) for h, r in zip(hyps_a, references)], dtype=torch.float64)
    stats_b = torch.tensor([_image_stats(h, r) for h, r in zip(hyps_b, references)], dtype=torch.float64)
    count = stats_a.shape[0]
    generator = torch.Generator().manual_seed(seed)
    index = torch.randint(0, count, (samples, count), generator=generator)
    weights = torch.zeros(samples, count, dtype=torch.float64)
    weights.scatter_add_(1, index, torch.ones_like(index, dtype=torch.float64))

    def scores(stats: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sums = w @ stats[:, :10]
        return _bleu_4_from_sums(sums), (w @ stats[:, 10]) / count

    full = torch.ones(1, count, dtype=torch.float64)
    observed_bleu = float(scores(stats_a, full)[0] - scores(stats_b, full)[0])
    observed_rouge = float(scores(stats_a, full)[1] - scores(stats_b, full)[1])
    bleu_a, rouge_a = scores(stats_a, weights)
    bleu_b, rouge_b = scores(stats_b, weights)
    result: dict[str, Any] = {"num_images": count, "samples": samples, "seed": seed}
    for name, observed, diff in (
        ("bleu_4", observed_bleu, bleu_a - bleu_b),
        ("rouge_l", observed_rouge, rouge_a - rouge_b),
    ):
        low, high = torch.quantile(diff, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        result[name] = {
            "a_minus_b": observed,
            "ci95": [low, high],
            "a_wins_pct": 100.0 * float((diff > 0).double().mean()),
            "significant": not (low <= 0.0 <= high),
        }
    return result


# --- CLI ------------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_split(run_config: Mapping[str, Any], prepared_dir: Path, partition: str) -> tuple[Any, Any]:
    path = Path(run_config["cache_dir"]) / f"spatial_{partition}_{run_config['image_size']}.pt"
    cache = load_spatial_cache(path, split=partition, size=run_config["image_size"],
                               expected_sha256=run_config["cache_sha256"][partition])
    return cache, load_split_captions(prepared_dir, partition)


def _cmd_baselines(args: argparse.Namespace) -> int:
    from src.cli_tasks import enforce_official_test_guard
    from src.training.caption_trainer import load_caption_run_config

    for partition in args.partitions:
        enforce_official_test_guard(partition, args.allow_official_test)
    run_config = load_caption_run_config(args.config).to_dict()
    prepared_dir = Path(args.prepared_dir or run_config["prepared_dir"])
    output_dir = Path(args.output_dir)

    train_cache, train_captions = _load_split(run_config, prepared_dir, "train")
    train_refs = [train_captions.captions[image_id] for image_id in train_cache["image_ids"]]
    train_features = pool_features(train_cache)

    val_cache, val_captions = _load_split(run_config, prepared_dir, "val")
    val_refs = [val_captions.captions[image_id] for image_id in val_cache["image_ids"]]
    frequent = most_frequent_caption(train_captions.captions)
    best, best_val = best_constant_caption(train_captions.captions, val_refs, max_candidates=args.max_candidates)
    print(f"most frequent train caption: {frequent!r}", flush=True)
    print(f"best constant caption on val (BLEU-4 {best_val:.4f}): {best!r}", flush=True)

    summary: dict[str, Any] = {
        "constant_most_frequent": frequent,
        "constant_best_on_val": best,
        "constant_candidates": args.max_candidates,
        "nearest_neighbour": "consensus caption of the nearest train image (cosine, mean-pooled tiny.pt tokens)",
        "results": {},
    }
    for partition in args.partitions:
        cache, captions = (val_cache, val_captions) if partition == "val" else _load_split(run_config, prepared_dir, partition)
        image_ids = cache["image_ids"]
        refs = [list(captions.captions[image_id]) for image_id in image_ids]
        nn_captions, neighbours = nearest_neighbour_captions(pool_features(cache), train_features, train_refs)
        systems = {
            "constant_most_frequent": [frequent] * len(refs),
            "constant_best_on_val": [best] * len(refs),
            "nearest_neighbour": nn_captions,
        }
        summary["results"][partition] = {}
        for name, hyps in systems.items():
            metrics = evaluate_captions(hyps, refs)
            summary["results"][partition][name] = metrics
            print(f"{partition} {name}: BLEU-4 {metrics['bleu_4']:.4f} ROUGE-L {metrics['rouge_l']:.4f}", flush=True)
        rows = [
            {"source_row": image_id, "partition": partition, "hypothesis": hyp,
             "nearest_train_row": train_cache["image_ids"][neighbour], "references": ref}
            for image_id, hyp, neighbour, ref in zip(image_ids, nn_captions, neighbours, refs)
        ]
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"nn_{partition}_predictions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _write_json(output_dir / "baselines_metrics.json", summary)
    return 0


def _report_labels(paths: list[Path]) -> list[str]:
    """Name each predictions file by its stem, adding parent folders when stems collide.

    Runs often write ``predictions_test.jsonl`` into several output folders; keying the
    reports by stem alone would let the later file overwrite the earlier one.
    """
    labels = [path.stem for path in paths]
    depth = 1
    while len(set(labels)) < len(labels) and depth <= max(len(path.parts) for path in paths):
        counts = {label: labels.count(label) for label in labels}
        labels = [
            "/".join(path.with_suffix("").parts[-(depth + 1):]) if counts[label] > 1 else label
            for path, label in zip(paths, labels)
        ]
        depth += 1
    return labels


def _cmd_collapse(args: argparse.Namespace) -> int:
    reports = {}
    paths = [Path(p) for p in args.predictions]
    for path, label in zip(paths, _report_labels(paths)):
        rows = _read_jsonl(path)
        reports[label] = collapse_report([row["hypothesis"] for row in rows],
                                         [row["references"] for row in rows], top=args.top)
        report = reports[label]
        print(f"{label}: {report['model']['unique_caption_pct']:.2f}% unique, "
              f"{int(report['model']['vocab_used'])} words, top-10 captions cover "
              f"{report['top_10_share_pct']:.1f}% of images", flush=True)
    _write_json(Path(args.output_dir) / "collapse_report.json", reports)
    return 0


def _cmd_colours(args: argparse.Namespace) -> int:
    reports = {}
    paths = [Path(p) for p in args.predictions]
    for path, label in zip(paths, _report_labels(paths)):
        rows = _read_jsonl(path)
        hyps = [row.get("hypothesis", row.get("caption", row.get("prediction"))) for row in rows]
        refs = [row.get("references") for row in rows]
        if not rows or any(not isinstance(h, str) for h in hyps) or any(not r for r in refs):
            print(f"skipping {path}: rows need a hypothesis and references", file=sys.stderr)
            continue
        report = colour_report(hyps, refs, consensus=args.consensus)
        reports[label] = report
        print(f"{label}: {report['hallucination_rate_pct']:.2f}% of colour mentions hallucinated, "
              f"{report['images_with_hallucinated_colour_pct']:.2f}% of images, consensus recall "
              f"{report['consensus_recall_pct']:.2f}%", flush=True)
    _write_json(Path(args.output_dir) / "colour_report.json", reports)
    return 0


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    rows_a, rows_b = _read_jsonl(Path(args.a)), _read_jsonl(Path(args.b))
    by_row_b = {row["source_row"]: row for row in rows_b}
    if set(by_row_b) != {row["source_row"] for row in rows_a}:
        raise ValueError("the two prediction files must cover the same images")
    result = paired_bootstrap(
        [row["hypothesis"] for row in rows_a],
        [by_row_b[row["source_row"]]["hypothesis"] for row in rows_a],
        [row["references"] for row in rows_a],
        samples=args.samples, seed=args.seed,
    )
    result.update(a=str(args.a), b=str(args.b))
    print(json.dumps(result), flush=True)
    label_a, label_b = (label.replace("/", "__") for label in _report_labels([Path(args.a), Path(args.b)]))
    _write_json(Path(args.output_dir) / f"bootstrap_{label_a}_vs_{label_b}.json", result)
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    from src.cli_tasks import enforce_official_test_guard
    from src.data.captioning import CaptionFeatureDataset
    from src.training.caption_trainer import generate_captions, load_caption_checkpoint

    enforce_official_test_guard(args.partition, args.allow_official_test)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    decoder, vocabulary, payload = load_caption_checkpoint(args.checkpoint, device=device)
    run_config = payload["run_config"]
    if run_config is None:  # same fallback as ``evaluate --task caption``
        from src.training.caption_trainer import load_caption_run_config

        config_path = Path("configs") / f"caption_{payload['decoder']['name']}.yaml"
        print(f"checkpoint has no run settings; using data and decoding from {config_path}", file=sys.stderr)
        run_config = {**load_caption_run_config(config_path).to_dict(), "max_len": decoder.config.max_len}
    if args.cache_dir:
        run_config = {**run_config, "cache_dir": args.cache_dir}
    prepared_dir = Path(args.prepared_dir or run_config["prepared_dir"])
    cache, captions = _load_split(run_config, prepared_dir, args.partition)
    dataset = CaptionFeatureDataset(cache, captions, vocabulary, mode="images")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = []
    for beam_size in args.beam_sizes:
        for length_penalty in args.length_penalties:
            decoding = {"beam_size": beam_size, "max_len": run_config["max_len"],
                        "length_penalty": length_penalty, "no_repeat_ngram": run_config["no_repeat_ngram"]}
            predictions = generate_captions(decoder, dataset, vocabulary, batch_size=args.batch_size,
                                            device=device, **decoding)
            metrics = evaluate_captions([row["caption"] for row in predictions],
                                        [row["references"] for row in predictions])
            table.append({"partition": args.partition, **decoding, **metrics})
            print(f"{args.partition} k={beam_size} lp={length_penalty}: BLEU-4 {metrics['bleu_4']:.4f} "
                  f"ROUGE-L {metrics['rouge_l']:.4f} unique {metrics['unique_caption_pct']:.2f}% "
                  f"vocab {int(metrics['vocab_used'])}", flush=True)
            name = f"sweep_{args.partition}_beam{beam_size}_lp{length_penalty:g}_predictions.jsonl"
            (output_dir / name).write_text("".join(
                json.dumps({"source_row": row["image_id"], "partition": args.partition, "beam_size": beam_size,
                            "length_penalty": length_penalty, "hypothesis": row["caption"],
                            "references": row["references"]}) + "\n"
                for row in predictions), encoding="utf-8")
    best = max(table, key=lambda row: (row["bleu_4"], row["rouge_l"]))
    _write_json(output_dir / f"sweep_{args.partition}.json", {"checkpoint": str(args.checkpoint), "rows": table,
                                                              "best_by_bleu_4": best})
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.evaluation.caption_analysis", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    baselines = commands.add_parser("baselines", help="constant-caption and nearest-neighbour baselines")
    baselines.add_argument("--config", default="configs/caption_transformer.yaml")
    baselines.add_argument("--prepared-dir")
    baselines.add_argument("--partitions", nargs="+", default=["val"], choices=["val", "test"])
    baselines.add_argument("--allow-official-test", action="store_true")
    baselines.add_argument("--max-candidates", type=int, default=2000)
    baselines.add_argument("--output-dir", default="outputs/caption_analysis")
    baselines.set_defaults(handler=_cmd_baselines)

    collapse = commands.add_parser("collapse", help="caption collapse report for prediction files")
    collapse.add_argument("predictions", nargs="+")
    collapse.add_argument("--top", type=int, default=10)
    collapse.add_argument("--output-dir", default="outputs/caption_analysis")
    collapse.set_defaults(handler=_cmd_collapse)

    colours = commands.add_parser("colours", help="colour hallucination report for prediction files")
    colours.add_argument("predictions", nargs="+")
    colours.add_argument("--consensus", type=int, default=3)
    colours.add_argument("--output-dir", default="outputs/caption_analysis")
    colours.set_defaults(handler=_cmd_colours)

    bootstrap = commands.add_parser("bootstrap", help="paired bootstrap between two prediction files")
    bootstrap.add_argument("a")
    bootstrap.add_argument("b")
    bootstrap.add_argument("--samples", type=int, default=1000)
    bootstrap.add_argument("--seed", type=int, default=0)
    bootstrap.add_argument("--output-dir", default="outputs/caption_analysis")
    bootstrap.set_defaults(handler=_cmd_bootstrap)

    sweep = commands.add_parser("sweep", help="beam size x length penalty grid")
    sweep.add_argument("--checkpoint", required=True)
    sweep.add_argument("--prepared-dir")
    sweep.add_argument("--cache-dir", help="override the checkpoint's cache_dir (e.g. a run trained on Colab)")
    sweep.add_argument("--partition", default="val", choices=["val", "test"])
    sweep.add_argument("--allow-official-test", action="store_true")
    sweep.add_argument("--beam-sizes", type=int, nargs="+", default=[1, 3, 5])
    sweep.add_argument("--length-penalties", type=float, nargs="+", default=[0.0, 0.7, 1.0, 1.3])
    sweep.add_argument("--batch-size", type=int, default=128)
    sweep.add_argument("--device")
    sweep.add_argument("--output-dir", default="outputs/caption_analysis")
    sweep.set_defaults(handler=_cmd_sweep)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())

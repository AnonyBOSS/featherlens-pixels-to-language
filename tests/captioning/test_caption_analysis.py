"""Offline tests for src.evaluation.caption_analysis (baselines, collapse, bootstrap, CLI)."""
from __future__ import annotations

import json

import pytest
import torch

from src.evaluation.caption_analysis import (
    _ConstantScorer,
    _report_labels,
    best_constant_caption,
    collapse_report,
    colour_report,
    consensus_caption,
    main,
    most_frequent_caption,
    nearest_neighbour_captions,
    paired_bootstrap,
    pool_features,
)
from src.evaluation.caption_metrics import bleu_scores, evaluate_captions, rouge_l

TRAIN = {
    0: ("a bird with a white belly", "A bird with a white belly.", "a small brown bird"),
    1: ("a red bird with black wings", "a bird with a white belly", "this bird is red"),
    2: ("a yellow bird with a short beak", "a tiny yellow bird", "yellow bird short beak"),
}
VAL_REFS = [
    ["a red bird with black wings and a white belly", "this bird is red with black wings"],
    ["a yellow bird with a short pointed beak", "a small yellow bird with a short beak"],
    ["a brown bird with a white belly", "this small bird has a white belly"],
]


def test_most_frequent_caption_counts_after_tokenization():
    assert most_frequent_caption(TRAIN) == "a bird with a white belly"


@pytest.mark.parametrize("caption", ["a bird with a white belly", "a yellow bird", "red", "a red bird with black wings"])
def test_constant_scorer_matches_corpus_bleu(caption):
    expected = bleu_scores([caption] * len(VAL_REFS), VAL_REFS)["bleu_4"]
    assert _ConstantScorer(VAL_REFS).bleu_4(tuple(caption.split())) == pytest.approx(expected, abs=1e-12)


def test_best_constant_caption_is_the_best_candidate_on_val():
    caption, score = best_constant_caption(TRAIN, VAL_REFS)
    candidates = {" ".join(c.lower().strip(".").split()) for refs in TRAIN.values() for c in refs}
    scores = {c: bleu_scores([c] * 3, VAL_REFS)["bleu_4"] for c in candidates}
    assert score == pytest.approx(max(scores.values()))
    assert scores[caption] == pytest.approx(score)


def test_consensus_caption_picks_the_most_central_reference():
    refs = ["a red bird with black wings", "a red bird with dark wings", "an owl at night"]
    assert consensus_caption(refs) in refs[:2]
    assert consensus_caption(["only one"]) == "only one"


def test_nearest_neighbour_uses_cosine_on_pooled_features():
    train = {"features": torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=torch.float16)}
    query = {"features": torch.tensor([[[0.1, 0.9], [0.0, 1.0]], [[2.0, 0.1], [1.0, 0.0]]], dtype=torch.float16)}
    captions, neighbours = nearest_neighbour_captions(
        pool_features(query), pool_features(train), [["left caption"], ["up caption"]])
    assert neighbours == [1, 0]
    assert captions == ["up caption", "left caption"]


def test_collapse_report_counts_top_captions():
    hyps = ["a bird", "a bird", "A bird.", "a red bird"]
    refs = [["x y"], ["x z"], ["x y"], ["w"]]
    report = collapse_report(hyps, refs, top=1)
    assert report["top_captions"] == [{"caption": "a bird", "count": 3, "share_pct": 75.0}]
    assert report["model"]["unique_captions"] == 2.0
    assert report["human_first_reference"]["unique_captions"] == 3.0
    assert report["singleton_captions"] == 1 and report["top_1_share_pct"] == 75.0


def test_paired_bootstrap_matches_corpus_metrics_and_detects_a_clear_gap():
    refs = [["a red bird with black wings", "a red bird"], ["a yellow bird with a short beak"]] * 20
    good = [r[0] for r in refs]
    bad = ["an owl at night in a tree"] * len(refs)
    result = paired_bootstrap(good, bad, refs, samples=200)
    gap = bleu_scores(good, refs)["bleu_4"] - bleu_scores(bad, refs)["bleu_4"]
    assert result["bleu_4"]["a_minus_b"] == pytest.approx(gap)
    assert result["rouge_l"]["a_minus_b"] == pytest.approx(rouge_l(good, refs)["rouge_l"] - rouge_l(bad, refs)["rouge_l"])
    assert result["bleu_4"]["significant"] and result["bleu_4"]["a_wins_pct"] == 100.0

    same = paired_bootstrap(good, good, refs, samples=50)
    assert same["bleu_4"]["a_minus_b"] == 0.0 and not same["bleu_4"]["significant"]
    with pytest.raises(ValueError):
        paired_bootstrap(good, bad[:-1], refs)


def _write_predictions(path, hyps, refs):
    path.write_text("".join(json.dumps({"source_row": i, "hypothesis": h, "references": r}) + "\n"
                            for i, (h, r) in enumerate(zip(hyps, refs))), encoding="utf-8")


def test_collapse_and_bootstrap_cli(tmp_path):
    refs = [["a red bird"], ["a yellow bird"], ["a blue bird"]]
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write_predictions(a, ["a red bird", "a yellow bird", "a blue bird"], refs)
    _write_predictions(b, ["a bird", "a bird", "a bird"], refs)
    assert main(["collapse", str(a), str(b), "--output-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "collapse_report.json").read_text())
    assert report["b"]["model"]["unique_captions"] == 1.0
    assert main(["bootstrap", str(a), str(b), "--samples", "20", "--output-dir", str(tmp_path)]) == 0
    assert (tmp_path / "bootstrap_a_vs_b.json").is_file()


def test_official_test_needs_the_guard():
    with pytest.raises(ValueError, match="allow-official-test"):
        main(["baselines", "--partitions", "test"])
    with pytest.raises(ValueError, match="allow-official-test"):
        main(["sweep", "--checkpoint", "x.pt", "--partition", "test"])


def test_colour_report_counts_hallucinated_and_missed_colours():
    hyps = ["a grey bird with a red crown", "a yellow bird"]
    refs = [
        ["a gray bird with a black crown", "grey bird", "a gray and black bird"],
        ["a blue bird", "a blue bird with yellow belly", "blue wings"],
    ]
    report = colour_report(hyps, refs, consensus=3)
    # mentions: grey, red | yellow -> red is hallucinated (grey == gray)
    assert report["colour_mentions"] == 3 and report["hallucinated_mentions"] == 1
    assert report["hallucination_rate_pct"] == pytest.approx(100 / 3)
    assert report["images_with_hallucinated_colour_pct"] == 50.0
    # consensus colours: grey (3 refs) in image 1, blue (3 refs) in image 2 -> only grey found
    assert report["consensus_colours"] == 2 and report["consensus_recall_pct"] == 50.0
    assert report["per_colour"]["red"] == {"mentions": 1, "hallucinated": 1}


def test_colours_cli(tmp_path):
    path = tmp_path / "p.jsonl"
    _write_predictions(path, ["a red bird"], [["a red bird"]])
    assert main(["colours", str(path), "--output-dir", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "colour_report.json").read_text())["p"]["hallucinated_mentions"] == 0


def test_reports_keep_files_that_share_a_name(tmp_path):
    refs = [["a red bird"], ["a blue bird"]]
    lstm, transformer = tmp_path / "lstm" / "predictions_test.jsonl", tmp_path / "transformer" / "predictions_test.jsonl"
    for path in (lstm, transformer):
        path.parent.mkdir()
    _write_predictions(lstm, ["a red bird", "a blue bird"], refs)
    _write_predictions(transformer, ["a green bird", "a green bird"], refs)
    assert _report_labels([lstm, transformer]) == ["lstm/predictions_test", "transformer/predictions_test"]
    assert _report_labels([tmp_path / "a.jsonl", tmp_path / "b.jsonl"]) == ["a", "b"]

    assert main(["colours", str(lstm), str(transformer), "--output-dir", str(tmp_path)]) == 0
    colours = json.loads((tmp_path / "colour_report.json").read_text())
    assert colours["lstm/predictions_test"]["hallucinated_mentions"] == 0
    assert colours["transformer/predictions_test"]["hallucinated_mentions"] == 2

    assert main(["collapse", str(lstm), str(transformer), "--output-dir", str(tmp_path)]) == 0
    collapse = json.loads((tmp_path / "collapse_report.json").read_text())
    assert collapse["lstm/predictions_test"]["model"]["unique_captions"] == 2.0
    assert collapse["transformer/predictions_test"]["model"]["unique_captions"] == 1.0

    assert main(["bootstrap", str(lstm), str(transformer), "--samples", "20", "--output-dir", str(tmp_path)]) == 0
    assert (tmp_path / "bootstrap_lstm__predictions_test_vs_transformer__predictions_test.json").is_file()

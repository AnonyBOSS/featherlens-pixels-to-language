"""Offline tests for Task 3 caption metrics (Stage 1; RNN model tests in Stage 2)."""
from __future__ import annotations

import math
import time

import pytest

from src.evaluation.caption_metrics import (
    bleu_scores,
    evaluate_captions,
    rouge_l,
    sentence_rouge_l,
)


# --- BLEU -------------------------------------------------------------------------


def test_bleu_perfect_match_is_one():
    scores = bleu_scores(
        ["a small red bird sits on a branch"],
        [["a small red bird sits on a branch", "another bird caption"]],
    )
    assert set(scores) == {
        "bleu_1",
        "bleu_2",
        "bleu_3",
        "bleu_4",
        "brevity_penalty",
        "length_ratio",
    }
    for key in ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "brevity_penalty", "length_ratio"):
        assert scores[key] == pytest.approx(1.0)


def test_bleu_matches_hand_calculated_partial_match():
    # hyp: "the red bird sits on the branch" (7 tokens)
    # ref: "the red bird sits on a branch"   (7 tokens)
    # c1=6/7 ("the" clipped from 2 to 1), c2=4/6, c3=3/5, c4=2/4, c=r=7 -> bp=1.0
    scores = bleu_scores(
        ["the red bird sits on the branch"],
        [["the red bird sits on a branch"]],
    )
    p1, p2, p3, p4 = 6 / 7, 4 / 6, 3 / 5, 2 / 4
    assert scores["length_ratio"] == pytest.approx(1.0)
    assert scores["brevity_penalty"] == pytest.approx(1.0)
    assert scores["bleu_1"] == pytest.approx(p1)
    assert scores["bleu_2"] == pytest.approx((p1 * p2) ** (1 / 2))
    assert scores["bleu_3"] == pytest.approx((p1 * p2 * p3) ** (1 / 3))
    assert scores["bleu_4"] == pytest.approx((p1 * p2 * p3 * p4) ** (1 / 4))


def test_bleu_clips_repeated_ngrams_and_applies_brevity_penalty():
    # hyp: "the the the the" (c=4), ref: "the cat is on the mat" (r=6, "the" appears twice)
    # c1=2, t1=4, c2=c3=c4=0; bp = exp(1 - 6/4) = exp(-0.5)
    scores = bleu_scores(
        ["the the the the"],
        [["the cat is on the mat"]],
        smooth_epsilon=0.1,
    )
    bp = math.exp(1.0 - 6 / 4)
    p1 = 2 / 4
    p2, p3, p4 = 0.1 / 3, 0.1 / 2, 0.1 / 1
    assert scores["length_ratio"] == pytest.approx(4 / 6)
    assert scores["brevity_penalty"] == pytest.approx(bp)
    assert scores["bleu_1"] == pytest.approx(bp * p1)
    assert scores["bleu_2"] == pytest.approx(bp * math.exp((math.log(p1) + math.log(p2)) / 2))
    assert scores["bleu_3"] == pytest.approx(bp * math.exp((math.log(p1) + math.log(p2) + math.log(p3)) / 3))
    assert scores["bleu_4"] == pytest.approx(bp * math.exp((math.log(p1) + math.log(p2) + math.log(p3) + math.log(p4)) / 4))


def test_bleu_brevity_penalty_is_one_when_longer_than_ref_and_tiebreaks_shorter():
    # hyp length 4; refs have lengths 3 and 5 -> equidistant (diff=1), tie-break picks r=3.
    scores = bleu_scores(
        ["a b c d"],
        [["a b c", "a b c d e"]],
    )
    assert scores["length_ratio"] == pytest.approx(4 / 3)
    assert scores["brevity_penalty"] == pytest.approx(1.0)


def test_bleu_multi_reference_clipping_across_ten_references():
    # Target 4-gram "a red bird sits" is split across references (never summed across refs):
    # ref0 has "a red" + "bird", ref1 has "red bird sits", ref2 has "a red bird sits",
    # refs 3..9 are distractors. Repeated "red" in hyp ("red red a bird sits") is clipped
    # to the single-reference max count of "red" (2 in ref3, not 10 across all refs).
    refs = [
        "a red feather and bird",
        "one red bird sits here",
        "a red bird sits quietly",
        "red and red wings only",
        "brown sparrow on wood",
        "yellow belly and black tail",
        "small beak with grey crown",
        "white throat and dark eye",
        "long tail with dark spots",
        "grey wings and pale breast",
    ]
    hyp = "red red a red bird sits"  # 6 tokens: red appears 3 times; max in any single ref is 2
    scores = bleu_scores([hyp], [refs])
    # c1: "red" clipped to 2 (from ref3), "a"(1), "bird"(1), "sits"(1) -> 5 / 6
    # bigrams in hyp: (red,red)[0], (red,a)[0], (a,red)[1 in ref0/ref2], (red,bird)[1], (bird,sits)[1] -> 3 / 5
    # trigrams in hyp: (red,red,a)[0], (red,a,red)[0], (a,red,bird)[1 in ref2], (red,bird,sits)[1] -> 2 / 4
    # 4-grams in hyp: (red,red,a,red)[0], (red,a,red,bird)[0], (a,red,bird,sits)[1 in ref2] -> 1 / 3
    # Closest ref length to hyp(6): 5 (refs of len 4 and 5 -> diff 2 vs 1 -> picks 5), bp=1.0
    p1, p2, p3, p4 = 5 / 6, 3 / 5, 2 / 4, 1 / 3
    assert scores["length_ratio"] == pytest.approx(6 / 5)
    assert scores["brevity_penalty"] == pytest.approx(1.0)
    assert scores["bleu_1"] == pytest.approx(p1)
    assert scores["bleu_4"] == pytest.approx((p1 * p2 * p3 * p4) ** 0.25)


def test_bleu_smoothing_and_zero_edge_cases():
    # 1) c_4 == 0 with c_1 > 0 -> smoothed BLEU-4 > 0 and scales with smooth_epsilon
    low = bleu_scores(["a b c d"], [["a e f g"]], smooth_epsilon=0.05)
    high = bleu_scores(["a b c d"], [["a e f g"]], smooth_epsilon=0.5)
    assert 0.0 < low["bleu_4"] < high["bleu_4"]

    # 2) Zero unigram overlap -> all BLEU scores are 0.0, length stats still valid
    disjoint = bleu_scores(["alpha beta"], [["gamma delta epsilon"]])
    assert (disjoint["bleu_1"], disjoint["bleu_2"], disjoint["bleu_3"], disjoint["bleu_4"]) == (0.0, 0.0, 0.0, 0.0)
    assert disjoint["length_ratio"] == pytest.approx(2 / 3)
    assert disjoint["brevity_penalty"] == pytest.approx(math.exp(1.0 - 3 / 2))

    # 3) Short hypothesis (< 4 tokens, so t_4 == 0) -> bleu_1..3 > 0, bleu_4 == 0.0
    short = bleu_scores(["a red bird"], [["a red bird"]])
    assert short["bleu_1"] == pytest.approx(1.0)
    assert short["bleu_2"] == pytest.approx(1.0)
    assert short["bleu_3"] == pytest.approx(1.0)
    assert short["bleu_4"] == 0.0

    # 4) Empty hypothesis (c == 0) -> all 0.0
    empty_hyp = bleu_scores(["--- 123 ..."], [["a red bird"]])
    assert all(value == 0.0 for value in empty_hyp.values())

    # 5) Empty references (r == 0) -> no ZeroDivisionError
    empty_ref_pos = bleu_scores(["a red bird"], [["---"]])
    assert empty_ref_pos["length_ratio"] == 0.0
    assert empty_ref_pos["brevity_penalty"] == 1.0
    assert (empty_ref_pos["bleu_1"], empty_ref_pos["bleu_4"]) == (0.0, 0.0)

    empty_both = bleu_scores([""], [[""]])
    assert all(value == 0.0 for value in empty_both.values())


# --- ROUGE-L ----------------------------------------------------------------------


def test_rouge_l_matches_hand_calculated_lcs_and_beta():
    # hyp: "a x b y c" (5 tokens), ref: "a b c z" (4 tokens) -> LCS "a b c" (len 3)
    # prec = 3/5 = 0.6, rec = 3/4 = 0.75
    s1 = sentence_rouge_l("a x b y c", ["a b c z"], beta=1.0)
    assert s1["rouge_l_precision"] == pytest.approx(0.6)
    assert s1["rouge_l_recall"] == pytest.approx(0.75)
    assert s1["rouge_l"] == pytest.approx(2 * 0.6 * 0.75 / (0.6 + 0.75))

    # Reversed order: LCS length is 1, not 3
    reversed_order = sentence_rouge_l("c b a", ["a b c"])
    assert reversed_order["rouge_l"] == pytest.approx(1 / 3)

    # Custom beta=2.0 weights recall higher: (1 + 4) * P * R / (4 * P + R) = 2.25 / 3.15 = 5/7
    s2 = sentence_rouge_l("a x b y c", ["a b c z"], beta=2.0)
    assert s2["rouge_l"] == pytest.approx(5 / 7)


def test_rouge_l_multi_reference_max_selection_and_corpus_average():
    # Image 1: ref1 gives LCS=3/3 (F1=1.0), ref0 gives F1=0.5 -> picks ref1 (1.0)
    # Image 2: empty hyp -> 0.0
    corpus = rouge_l(
        ["a b c", "---"],
        [["a x y", "a b c"], ["a b c"]],
    )
    assert corpus["rouge_l"] == pytest.approx(0.5)
    assert corpus["rouge_l_precision"] == pytest.approx(0.5)
    assert corpus["rouge_l_recall"] == pytest.approx(0.5)

    # Multi-ref tie-break on F1 prefers higher recall
    # hyp="a b" (2). ref0="a b c d" (4): LCS=2, P=1.0, R=0.5, F1=2/3.
    # ref1="a" (1): LCS=1, P=0.5, R=1.0, F1=2/3 -> tie on F1, max (f1, recall, precision) picks ref1 (R=1.0)
    tied = sentence_rouge_l("a b", ["a b c d", "a"], beta=1.0)
    assert tied["rouge_l"] == pytest.approx(2 / 3)
    assert tied["rouge_l_recall"] == pytest.approx(1.0)
    assert tied["rouge_l_precision"] == pytest.approx(0.5)


# --- Tokenizer parity & combined evaluate_captions --------------------------------


def test_metrics_share_caption_tokenizer_normalization():
    raw_hyp = "A Red-Winged bird with 2 wingbars!!"
    clean_ref = "a red winged bird with two wingbars"

    b = bleu_scores([raw_hyp], [[clean_ref]])
    r = rouge_l([raw_hyp], [[clean_ref]])
    for key in ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "brevity_penalty", "length_ratio"):
        assert b[key] == pytest.approx(1.0)
    for key in ("rouge_l", "rouge_l_precision", "rouge_l_recall"):
        assert r[key] == pytest.approx(1.0)


def test_evaluate_captions_combines_metrics_and_length_stats():
    hyps = ["a red bird sits on a branch", "blue wings"]
    refs = [
        ["a red bird sits on a branch", "small bird"],
        ["blue wings and white tail"],
    ]
    report = evaluate_captions(hyps, refs)
    expected_keys = {
        "bleu_1",
        "bleu_2",
        "bleu_3",
        "bleu_4",
        "brevity_penalty",
        "length_ratio",
        "rouge_l",
        "rouge_l_precision",
        "rouge_l_recall",
        "num_samples",
        "avg_hyp_len",
    }
    assert set(report) == expected_keys
    assert report["num_samples"] == 2.0
    assert report["avg_hyp_len"] == pytest.approx((7 + 2) / 2)
    assert report["bleu_4"] == pytest.approx(bleu_scores(hyps, refs)["bleu_4"])
    assert report["rouge_l"] == pytest.approx(rouge_l(hyps, refs)["rouge_l"])


# --- Validation -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hyps", "refs", "kwargs", "error"),
    [
        ("a red bird", [["a red bird"]], {}, TypeError),
        (b"a red bird", [["a red bird"]], {}, TypeError),
        (["a red bird"], "a red bird", {}, TypeError),
        (["a red bird"], ["a red bird"], {}, TypeError),
        ([], [], {}, ValueError),
        (["a"], [["a"], ["b"]], {}, ValueError),
        (["a"], [[]], {}, ValueError),
        ([123], [["a"]], {}, TypeError),
        (["a"], [[123]], {}, TypeError),
        (["a"], [["a"]], {"smooth_epsilon": 0.0}, ValueError),
        (["a"], [["a"]], {"smooth_epsilon": -0.1}, ValueError),
        (["a"], [["a"]], {"smooth_epsilon": float("nan")}, ValueError),
        (["a"], [["a"]], {"smooth_epsilon": True}, TypeError),
        (["a"], [["a"]], {"beta": 0.0}, ValueError),
        (["a"], [["a"]], {"beta": float("inf")}, ValueError),
        (["a"], [["a"]], {"beta": False}, TypeError),
    ],
)
def test_caption_metrics_reject_invalid_inputs(hyps, refs, kwargs, error):
    if "beta" in kwargs:
        with pytest.raises(error):
            rouge_l(hyps, refs, **kwargs)
    elif "smooth_epsilon" in kwargs:
        with pytest.raises(error):
            bleu_scores(hyps, refs, **kwargs)
    else:
        with pytest.raises(error):
            evaluate_captions(hyps, refs)


@pytest.mark.parametrize(
    ("hyp", "refs", "kwargs", "error"),
    [
        (123, ["a"], {}, TypeError),
        ("a", "abc", {}, TypeError),
        ("a", [], {}, ValueError),
        ("a", [None], {}, TypeError),
        ("a", ["a"], {"beta": -1.0}, ValueError),
        ("a", ["a"], {"beta": True}, TypeError),
    ],
)
def test_sentence_rouge_l_rejects_invalid_inputs(hyp, refs, kwargs, error):
    with pytest.raises(error):
        sentence_rouge_l(hyp, refs, **kwargs)


# --- Performance sanity -----------------------------------------------------------


def test_evaluate_captions_200_images_by_10_refs_runs_under_one_second():
    hyps = [
        f"a small brown and white bird with a short beak number {i % 20}"
        for i in range(200)
    ]
    refs = [
        [
            f"a small bird with brown wings white belly and dark beak {j}"
            for j in range(10)
        ]
        for _ in range(200)
    ]
    started = time.perf_counter()
    report = evaluate_captions(hyps, refs)
    elapsed = time.perf_counter() - started

    assert report["num_samples"] == 200.0
    assert elapsed < 1.0

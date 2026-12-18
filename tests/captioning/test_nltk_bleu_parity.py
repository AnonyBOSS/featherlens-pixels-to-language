"""Cross-check our pure-Python corpus BLEU against nltk (skipped if nltk is not installed).

This backs the "0.0 discrepancy vs nltk" claim in docs/models.md with a test.
"""
from __future__ import annotations

import random

import pytest

from src.data.captioning import tokenize_caption
from src.evaluation.caption_metrics import bleu_scores

bleu_score = pytest.importorskip("nltk.translate.bleu_score")

WORDS = "a the this bird has small white black red brown belly wings crown beak long short tail and with is".split()


def _sentence(rng: random.Random) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(4, 16)))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bleu_matches_nltk_corpus_bleu(seed):
    rng = random.Random(seed)
    refs = [[_sentence(rng) for _ in range(10)] for _ in range(60)]
    hyps = [_sentence(rng) for _ in range(60)]
    hyps[0] = refs[0][3]  # one exact match
    # nltk counts a hypothesis shorter than n as one n-gram in the denominator,
    # while ours skips it, so keep every hypothesis >= 4 words (true for all
    # decoded captions in docs/models.md, which average 12 words).

    ours = bleu_scores(hyps, refs, smooth_epsilon=0.1)
    tokenized_refs = [[list(tokenize_caption(ref)) for ref in group] for group in refs]
    tokenized_hyps = [list(tokenize_caption(hyp)) for hyp in hyps]
    smoothing = bleu_score.SmoothingFunction(epsilon=0.1).method1
    for n in (1, 2, 3, 4):
        weights = tuple([1.0 / n] * n)
        theirs = bleu_score.corpus_bleu(tokenized_refs, tokenized_hyps, weights=weights, smoothing_function=smoothing)
        assert ours[f"bleu_{n}"] == pytest.approx(theirs, abs=1e-12)

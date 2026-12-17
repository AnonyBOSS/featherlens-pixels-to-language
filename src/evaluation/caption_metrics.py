"""Pure-Python caption evaluation metrics (corpus BLEU-1..4 and ROUGE-L).

Inputs are validated upfront and tokenized with :func:`src.data.captioning.tokenize_caption`
so punctuation, casing, hyphens, and spelled-out numbers match training and decoding.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math
from typing import Any

from src.data.captioning import tokenize_caption

__all__ = [
    "bleu_scores",
    "caption_diversity",
    "evaluate_captions",
    "rouge_l",
    "sentence_rouge_l",
]


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive finite number")
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _validate_ref_group(refs: Any, location: str) -> list[tuple[str, ...]]:
    if isinstance(refs, (str, bytes)) or not isinstance(refs, Sequence):
        raise TypeError(f"{location} must be a sequence of strings")
    if len(refs) == 0:
        raise ValueError(f"{location} must not be empty")
    tokenized: list[tuple[str, ...]] = []
    for index, ref in enumerate(refs):
        if not isinstance(ref, str):
            raise TypeError(f"{location}[{index}] must be a str")
        tokenized.append(tokenize_caption(ref))
    return tokenized


def _validate_and_tokenize_corpus(
    hyps: Sequence[str],
    refs: Sequence[Sequence[str]],
) -> tuple[list[tuple[str, ...]], list[list[tuple[str, ...]]]]:
    if isinstance(hyps, (str, bytes)) or not isinstance(hyps, Sequence):
        raise TypeError("hyps must be a sequence of strings")
    if isinstance(refs, (str, bytes)) or not isinstance(refs, Sequence):
        raise TypeError("refs must be a sequence of reference sequences")
    if len(hyps) == 0:
        raise ValueError("hyps must not be empty")
    if len(hyps) != len(refs):
        raise ValueError("hyps and refs must have identical lengths")

    tokenized_hyps: list[tuple[str, ...]] = []
    for index, hyp in enumerate(hyps):
        if not isinstance(hyp, str):
            raise TypeError(f"hyps[{index}] must be a str")
        tokenized_hyps.append(tokenize_caption(hyp))

    tokenized_refs = [
        _validate_ref_group(ref_group, f"refs[{index}]")
        for index, ref_group in enumerate(refs)
    ]
    return tokenized_hyps, tokenized_refs


def _ngrams(tokens: tuple[str, ...], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tokens[i : i + n] for i in range(len(tokens) - n + 1))


def _compute_bleu_from_tokens(
    tokenized_hyps: list[tuple[str, ...]],
    tokenized_refs: list[list[tuple[str, ...]]],
    smooth_epsilon: float,
) -> dict[str, float]:
    clipped = {1: 0, 2: 0, 3: 0, 4: 0}
    total = {1: 0, 2: 0, 3: 0, 4: 0}
    hyp_length_sum = 0
    ref_length_sum = 0

    for hyp_tokens, ref_tokens_list in zip(tokenized_hyps, tokenized_refs):
        hyp_len = len(hyp_tokens)
        hyp_length_sum += hyp_len
        ref_length_sum += min(
            (len(ref_tokens) for ref_tokens in ref_tokens_list),
            key=lambda ref_len: (abs(ref_len - hyp_len), ref_len),
        )
        for n in (1, 2, 3, 4):
            hyp_counts = _ngrams(hyp_tokens, n)
            if not hyp_counts:
                continue
            total[n] += sum(hyp_counts.values())
            max_ref_counts: dict[tuple[str, ...], int] = {}
            for ref_tokens in ref_tokens_list:
                if len(ref_tokens) < n:
                    continue
                ref_counts = _ngrams(ref_tokens, n)
                for gram in hyp_counts:
                    count = ref_counts.get(gram, 0)
                    if count > max_ref_counts.get(gram, 0):
                        max_ref_counts[gram] = count
            clipped[n] += sum(
                min(count, max_ref_counts.get(gram, 0))
                for gram, count in hyp_counts.items()
            )

    if ref_length_sum == 0:
        length_ratio = 0.0
        brevity_penalty = 1.0 if hyp_length_sum > 0 else 0.0
    else:
        length_ratio = hyp_length_sum / ref_length_sum
        if hyp_length_sum == 0:
            brevity_penalty = 0.0
        elif hyp_length_sum >= ref_length_sum:
            brevity_penalty = 1.0
        else:
            brevity_penalty = math.exp(1.0 - ref_length_sum / hyp_length_sum)

    if clipped[1] == 0 or total[1] == 0:
        return {
            "bleu_1": 0.0,
            "bleu_2": 0.0,
            "bleu_3": 0.0,
            "bleu_4": 0.0,
            "brevity_penalty": float(brevity_penalty),
            "length_ratio": float(length_ratio),
        }

    precisions: dict[int, float] = {1: clipped[1] / total[1]}
    for n in (2, 3, 4):
        if total[n] == 0:
            precisions[n] = 0.0
        elif clipped[n] > 0:
            precisions[n] = clipped[n] / total[n]
        else:
            precisions[n] = smooth_epsilon / total[n]

    result: dict[str, float] = {}
    log_sum = 0.0
    zero_out = False
    for k in (1, 2, 3, 4):
        p_k = precisions[k]
        if p_k == 0.0:
            zero_out = True
        if zero_out:
            result[f"bleu_{k}"] = 0.0
        else:
            log_sum += math.log(p_k)
            result[f"bleu_{k}"] = float(brevity_penalty * math.exp(log_sum / k))

    result["brevity_penalty"] = float(brevity_penalty)
    result["length_ratio"] = float(length_ratio)
    return result


def bleu_scores(
    hyps: Sequence[str],
    refs: Sequence[Sequence[str]],
    *,
    smooth_epsilon: float = 0.1,
) -> dict[str, float]:
    """Compute corpus-level multi-reference BLEU-1..4 with Chen & Cherry Method 1 smoothing."""
    epsilon = _validate_positive_float(smooth_epsilon, "smooth_epsilon")
    tokenized_hyps, tokenized_refs = _validate_and_tokenize_corpus(hyps, refs)
    return _compute_bleu_from_tokens(tokenized_hyps, tokenized_refs, epsilon)


def _lcs_length(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    """Space-optimized O(min(m, n)) longest common subsequence length."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        short, long = a, b
    else:
        short, long = b, a
    prev = [0] * (len(short) + 1)
    curr = [0] * (len(short) + 1)
    for token_long in long:
        for j, token_short in enumerate(short, start=1):
            if token_long == token_short:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev, curr = curr, prev
    return prev[-1]


def _pair_rouge_l(
    hyp_tokens: tuple[str, ...],
    ref_tokens: tuple[str, ...],
    beta_sq: float,
) -> tuple[float, float, float]:
    if not hyp_tokens or not ref_tokens:
        return (0.0, 0.0, 0.0)
    lcs = _lcs_length(hyp_tokens, ref_tokens)
    if lcs == 0:
        return (0.0, 0.0, 0.0)
    prec = lcs / len(hyp_tokens)
    rec = lcs / len(ref_tokens)
    f1 = ((1.0 + beta_sq) * prec * rec) / (beta_sq * prec + rec)
    return (f1, rec, prec)


def _best_sentence_rouge_l(
    hyp_tokens: tuple[str, ...],
    ref_tokens_list: list[tuple[str, ...]],
    beta_sq: float,
) -> tuple[float, float, float]:
    return max(_pair_rouge_l(hyp_tokens, ref_tokens, beta_sq) for ref_tokens in ref_tokens_list)


def sentence_rouge_l(
    hyp: str,
    refs: Sequence[str],
    *,
    beta: float = 1.0,
) -> dict[str, float]:
    """Compute multi-reference ROUGE-L F1/precision/recall for one hypothesis."""
    beta_val = _validate_positive_float(beta, "beta")
    if not isinstance(hyp, str):
        raise TypeError("hyp must be a str")
    ref_tokens_list = _validate_ref_group(refs, "refs")
    f1, rec, prec = _best_sentence_rouge_l(tokenize_caption(hyp), ref_tokens_list, beta_val * beta_val)
    return {
        "rouge_l": float(f1),
        "rouge_l_precision": float(prec),
        "rouge_l_recall": float(rec),
    }


def _compute_rouge_l_from_tokens(
    tokenized_hyps: list[tuple[str, ...]],
    tokenized_refs: list[list[tuple[str, ...]]],
    beta: float,
) -> dict[str, float]:
    beta_sq = beta * beta
    f1_sum = 0.0
    prec_sum = 0.0
    rec_sum = 0.0
    for hyp_tokens, ref_tokens_list in zip(tokenized_hyps, tokenized_refs):
        f1, rec, prec = _best_sentence_rouge_l(hyp_tokens, ref_tokens_list, beta_sq)
        f1_sum += f1
        prec_sum += prec
        rec_sum += rec
    count = len(tokenized_hyps)
    return {
        "rouge_l": float(f1_sum / count),
        "rouge_l_precision": float(prec_sum / count),
        "rouge_l_recall": float(rec_sum / count),
    }


def rouge_l(
    hyps: Sequence[str],
    refs: Sequence[Sequence[str]],
    *,
    beta: float = 1.0,
) -> dict[str, float]:
    """Compute corpus-averaged multi-reference ROUGE-L F1, precision, and recall."""
    beta_val = _validate_positive_float(beta, "beta")
    tokenized_hyps, tokenized_refs = _validate_and_tokenize_corpus(hyps, refs)
    return _compute_rouge_l_from_tokens(tokenized_hyps, tokenized_refs, beta_val)


def _diversity_from_tokens(tokenized_hyps: list[tuple[str, ...]]) -> dict[str, float]:
    count = len(tokenized_hyps)
    unique = len(set(tokenized_hyps))
    words = {token for tokens in tokenized_hyps for token in tokens}
    return {
        "unique_captions": float(unique),
        "unique_caption_pct": float(100.0 * unique / count),
        "vocab_used": float(len(words)),
    }


def caption_diversity(hyps: Sequence[str]) -> dict[str, float]:
    """Count distinct captions and distinct words in generated captions.

    Captions are compared after :func:`tokenize_caption`, so two captions that
    differ only in case or punctuation count once. ``unique_caption_pct`` is
    ``100 * unique_captions / len(hyps)``; ``vocab_used`` is the number of
    distinct words across all captions. These are the "Unique %" and
    "Vocab used" columns of the caption results tables.
    """
    if isinstance(hyps, (str, bytes)) or not isinstance(hyps, Sequence):
        raise TypeError("hyps must be a sequence of strings")
    if len(hyps) == 0:
        raise ValueError("hyps must not be empty")
    tokenized: list[tuple[str, ...]] = []
    for index, hyp in enumerate(hyps):
        if not isinstance(hyp, str):
            raise TypeError(f"hyps[{index}] must be a str")
        tokenized.append(tokenize_caption(hyp))
    return _diversity_from_tokens(tokenized)


def evaluate_captions(
    hyps: Sequence[str],
    refs: Sequence[Sequence[str]],
    *,
    smooth_epsilon: float = 0.1,
    beta: float = 1.0,
) -> dict[str, float]:
    """Compute corpus BLEU-1..4, ROUGE-L, sample count, average hypothesis length,
    and the diversity stats of :func:`caption_diversity`."""
    epsilon = _validate_positive_float(smooth_epsilon, "smooth_epsilon")
    beta_val = _validate_positive_float(beta, "beta")
    tokenized_hyps, tokenized_refs = _validate_and_tokenize_corpus(hyps, refs)
    bleu = _compute_bleu_from_tokens(tokenized_hyps, tokenized_refs, epsilon)
    rouge = _compute_rouge_l_from_tokens(tokenized_hyps, tokenized_refs, beta_val)
    num_samples = float(len(tokenized_hyps))
    avg_hyp_len = sum(len(tokens) for tokens in tokenized_hyps) / num_samples
    return {
        **bleu,
        **rouge,
        "num_samples": num_samples,
        "avg_hyp_len": float(avg_hyp_len),
        **_diversity_from_tokens(tokenized_hyps),
    }

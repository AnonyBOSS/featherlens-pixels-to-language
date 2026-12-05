"""Shared Task 3 caption decoding and training for the Transformer and LSTM decoders.

Decoding only calls ``decoder(feats, tokens)``, the frozen ``BaseCaptionDecoder``
``forward``, so the same greedy and beam search serve every caption decoder.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.data.captioning import BOS_ID, EOS_ID, MAX_CAPTION_LEN, PAD_ID

__all__ = ["beam_search"]


def _check_decoding_options(beam_size: Any, max_len: Any, length_penalty: Any, no_repeat_ngram: Any) -> None:
    if isinstance(beam_size, bool) or not isinstance(beam_size, int) or beam_size < 1:
        raise ValueError("beam_size must be a positive integer")
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 3:
        raise ValueError("max_len must be an integer >= 3 (<bos>, one word, <eos>)")
    if isinstance(length_penalty, bool) or not isinstance(length_penalty, (int, float)) or length_penalty < 0:
        raise ValueError("length_penalty must be a number >= 0")
    if isinstance(no_repeat_ngram, bool) or not isinstance(no_repeat_ngram, int) or no_repeat_ngram < 0:
        raise ValueError("no_repeat_ngram must be an integer >= 0 (0 disables it)")


def _repeated_ngram_tokens(sequence: list[int], n: int) -> set[int]:
    """Tokens that would complete an n-gram already present in ``sequence``."""
    if n == 1:
        return set(sequence)
    if len(sequence) < n:
        return set()
    prefix = sequence[-(n - 1):]
    return {sequence[i + n - 1] for i in range(len(sequence) - n + 1) if sequence[i:i + n - 1] == prefix}


def beam_search(
    decoder: nn.Module,
    feats: torch.Tensor,
    *,
    beam_size: int = 1,
    max_len: int = MAX_CAPTION_LEN,
    length_penalty: float = 0.7,
    no_repeat_ngram: int = 3,
) -> torch.Tensor:
    """Decode captions for ``feats`` ``[B, L, D]`` and return token IDs ``[B, T]``.

    ``beam_size=1`` keeps one hypothesis per image (greedy). The n-gram block
    still applies there, so the default ``beam_size=1`` is greedy decoding with
    3-gram blocking; pass ``no_repeat_ngram=0`` for plain argmax decoding.

    Each row starts with ``<bos>``, holds at least one word, ends with exactly
    one ``<eos>`` (forced at ``max_len``), and is right-padded with ``<pad>``.
    Finished beams are ranked by ``log_prob / length ** length_penalty``, where
    length counts the words plus ``<eos>``. ``no_repeat_ngram=n`` forbids
    repeating any n-gram in a caption.

    The decoder runs in eval mode (no dropout) and its previous train/eval mode
    is restored afterwards, even if decoding fails.
    """
    _check_decoding_options(beam_size, max_len, length_penalty, no_repeat_ngram)
    if not isinstance(feats, torch.Tensor) or feats.ndim != 3 or feats.shape[0] < 1:
        raise ValueError("feats must have shape [B, L, D]")

    was_training = decoder.training
    decoder.eval()
    try:
        return _run_beam_search(decoder, feats, beam_size, max_len, length_penalty, no_repeat_ngram)
    finally:
        decoder.train(was_training)


@torch.no_grad()
def _run_beam_search(
    decoder: nn.Module,
    feats: torch.Tensor,
    beam_size: int,
    max_len: int,
    length_penalty: float,
    no_repeat_ngram: int,
) -> torch.Tensor:
    batch, beams, device = feats.shape[0], beam_size, feats.device
    beam_feats = feats.repeat_interleave(beams, dim=0)
    sequences = torch.full((batch * beams, 1), BOS_ID, dtype=torch.int64, device=device)
    # Only beam 0 is live at the start, so the first step cannot pick duplicates.
    scores = torch.full((batch, beams), float("-inf"), device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros(batch * beams, dtype=torch.bool, device=device)

    for step in range(max_len - 1):
        # Every decoder sees the full frozen signature. Live beams hold no <pad>;
        # a finished beam's trailing <pad> outputs are discarded below.
        pad_mask = torch.zeros_like(sequences, dtype=torch.bool)
        logits = decoder(beam_feats, sequences, pad_mask)[:, -1].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        log_probs[:, PAD_ID] = float("-inf")
        log_probs[:, BOS_ID] = float("-inf")
        if step == 0:
            log_probs[:, EOS_ID] = float("-inf")  # no empty captions
        if step == max_len - 2:
            eos = log_probs[:, EOS_ID].clone()
            log_probs.fill_(float("-inf"))
            log_probs[:, EOS_ID] = eos  # the last slot must close the caption
        if no_repeat_ngram:
            for row, sequence in enumerate(sequences.tolist()):
                banned = _repeated_ngram_tokens(sequence, no_repeat_ngram)
                if banned:
                    log_probs[row, list(banned)] = float("-inf")
        # A finished beam can only append <pad>, which keeps its score unchanged.
        log_probs[finished] = float("-inf")
        log_probs[finished, PAD_ID] = 0.0

        vocab_size = log_probs.shape[-1]
        candidates = (scores.reshape(-1, 1) + log_probs).reshape(batch, beams * vocab_size)
        scores, flat_index = candidates.topk(beams, dim=-1)
        source_beam = flat_index // vocab_size
        next_token = (flat_index % vocab_size).reshape(-1, 1)
        rows = (torch.arange(batch, device=device).unsqueeze(1) * beams + source_beam).reshape(-1)
        sequences = torch.cat([sequences[rows], next_token], dim=1)
        finished = finished[rows] | next_token.squeeze(1).eq(EOS_ID)
        if finished.all():
            break

    lengths = sequences[:, 1:].ne(PAD_ID).sum(dim=1).clamp(min=1).float().reshape(batch, beams)
    best = (scores / lengths.pow(length_penalty)).argmax(dim=-1)
    chosen = sequences.reshape(batch, beams, -1)[torch.arange(batch, device=device), best]
    width = int(chosen.ne(PAD_ID).sum(dim=1).max())
    return chosen[:, :width]

"""Shared Task 3 caption decoding and training for the Transformer and LSTM decoders.

Decoding and the loss only call ``decoder(feats, tokens, pad_mask)``, the frozen
``BaseCaptionDecoder`` ``forward``, so the same greedy and beam search, loss, and
checkpoints serve every caption decoder registered in ``DECODERS``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import tempfile
import time
from typing import Any
import warnings

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data.captioning import (
    BOS_ID,
    EOS_ID,
    MAX_CAPTION_LEN,
    PAD_ID,
    SPECIAL_TOKENS,
    TOKENIZER_VERSION,
    CaptionFeatureDataset,
    CaptionVocabulary,
    collate_captions,
)

__all__ = [
    "CAPTION_EXPERIMENT",
    "CHECKPOINT_SCHEMA_VERSION",
    "DECODERS",
    "TRACKING_MODES",
    "CaptionRunConfig",
    "CaptionTrainingConfig",
    "beam_search",
    "build_caption_decoder",
    "caption_loss",
    "evaluate_caption_loss",
    "generate_captions",
    "load_caption_checkpoint",
    "load_caption_run_config",
    "read_caption_checkpoint",
    "save_caption_checkpoint",
    "train_caption_decoder",
]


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
    Finished captions leave the beam and go into a per-image pool, so the search
    keeps ``beam_size`` live beams to the end; pooled captions are ranked by
    ``log_prob / length ** length_penalty``, where length counts the words plus
    ``<eos>``. ``no_repeat_ngram=n`` forbids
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
    """Beam search that keeps ``beam_size`` live beams and a separate finished pool.

    A beam that emits ``<eos>`` leaves the live set and goes into its image's
    pool, scored by ``log_prob / length ** length_penalty``; the freed slot is
    refilled by the next best live candidate, so the search never narrows just
    because a short generic caption finished early. Live beams are pruned on raw
    log-prob, which is the same as pruning on the normalized score because every
    live beam of an image has the same length at a given step. An image stops
    once its pool holds ``beam_size`` captions and no live beam can still beat
    the worst of them (live scores only fall, and the best a live beam can be
    normalized to is at the longest possible length). The best pooled caption
    is returned.
    """
    batch, beams, device = feats.shape[0], beam_size, feats.device
    beam_feats = feats.repeat_interleave(beams, dim=0)
    sequences = torch.full((batch * beams, 1), BOS_ID, dtype=torch.int64, device=device)
    # Only beam 0 is live at the start, so the first step cannot pick duplicates.
    scores = torch.full((batch, beams), float("-inf"), device=device)
    scores[:, 0] = 0.0
    pools: list[list[tuple[float, list[int]]]] = [[] for _ in range(batch)]
    done = [False] * batch
    longest = float(max_len - 1)  # words + <eos>

    def normalize(score: float, length: int | float) -> float:
        return score / (float(length) ** length_penalty)

    for step in range(max_len - 1):
        # Every decoder sees the full frozen signature. Live beams hold no <pad>.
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

        vocab_size = log_probs.shape[-1]
        candidates = (scores.reshape(-1, 1) + log_probs).reshape(batch, beams * vocab_size)
        # 2k candidates always hold k that are not <eos>: each beam adds at most one <eos>.
        top_scores, top_index = candidates.topk(min(2 * beams, candidates.shape[1]), dim=-1)
        top_scores, top_index = top_scores.tolist(), top_index.tolist()
        prefixes = sequences.tolist()
        length = step + 1  # words + <eos> if a beam closes now

        next_rows: list[int] = []
        next_tokens: list[int] = []
        next_scores: list[float] = []
        for image in range(batch):
            live: list[tuple[int, int, float]] = []
            for rank, (score, flat) in enumerate(zip(top_scores[image], top_index[image])):
                if len(live) == beams:
                    break
                row, token = image * beams + flat // vocab_size, flat % vocab_size
                if done[image] or score == float("-inf"):
                    live.append((row, PAD_ID if done[image] else token, float("-inf")))
                    continue
                if token == EOS_ID:
                    if rank < beams:
                        pools[image].append((normalize(score, length), prefixes[row][1:]))
                    continue
                live.append((row, token, score))
            while len(live) < beams:  # nothing left to extend: keep dead slots
                live.append((image * beams, PAD_ID, float("-inf")))
            for row, token, score in live:
                next_rows.append(row)
                next_tokens.append(token)
                next_scores.append(score)

            pool = pools[image]
            if not done[image] and pool:
                pool.sort(key=lambda item: item[0], reverse=True)
                del pool[beams:]
                best_live = max(score for _, _, score in live)
                if best_live == float("-inf"):
                    done[image] = True
                elif len(pool) == beams and normalize(best_live, longest) <= pool[-1][0]:
                    done[image] = True

        rows = torch.tensor(next_rows, dtype=torch.int64, device=device)
        next_token = torch.tensor(next_tokens, dtype=torch.int64, device=device).reshape(-1, 1)
        sequences = torch.cat([sequences[rows], next_token], dim=1)
        scores = torch.tensor(next_scores, device=device).reshape(batch, beams)
        if all(done):
            break

    chosen: list[list[int]] = []
    for image in range(batch):
        if pools[image]:
            words = max(pools[image], key=lambda item: item[0])[1]
        else:  # unreachable: the last step closes every live beam
            words = sequences[image * beams, 1:].tolist()[: max_len - 2]
        chosen.append([BOS_ID, *words, EOS_ID])
    width = max(len(tokens) for tokens in chosen)
    output = torch.full((batch, width), PAD_ID, dtype=torch.int64, device=device)
    for image, tokens in enumerate(chosen):
        output[image, : len(tokens)] = torch.tensor(tokens, dtype=torch.int64, device=device)
    return output


# --- decoder factory and loss ------------------------------------------------------

# name -> (module, decoder class, config class). Modules are imported on first
# use, so one decoder works even while the other one is not written yet.
DECODERS: dict[str, tuple[str, str, str]] = {
    "transformer": ("src.models.caption_transformer", "CaptionTransformerDecoder", "CaptionTransformerConfig"),
    "lstm": ("src.models.caption_rnn", "CaptionLSTMDecoder", "CaptionLSTMConfig"),
}


def _decoder_classes(name: Any) -> tuple[type, type]:
    if name not in DECODERS:
        raise ValueError(f"decoder must be one of {tuple(DECODERS)}")
    module_name, decoder_class, config_class = DECODERS[name]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        raise ValueError(f"decoder {name!r} is not available: {module_name} does not exist yet") from error
    return getattr(module, decoder_class), getattr(module, config_class)


def build_caption_decoder(name: str, config: Mapping[str, Any]) -> nn.Module:
    """Build the decoder registered as ``name`` from its config dictionary."""
    decoder_class, config_class = _decoder_classes(name)
    if not isinstance(config, Mapping):
        raise TypeError("decoder config must be a mapping")
    return decoder_class(config_class(**config))


def caption_loss(
    decoder: nn.Module,
    batch: Mapping[str, Any],
    *,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, int]:
    """Teacher-forced cross-entropy, summed over the real target tokens.

    The decoder reads ``<bos> w1 .. wn`` and predicts ``w1 .. wn <eos>``.
    Padding is masked in attention and ignored by the loss. Returns
    ``(loss_sum, token_count)`` so callers can average per token over an epoch.
    """
    tokens = batch["tokens"]
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.shape[1] < 2:
        raise ValueError("batch tokens must have shape [B, T] with T >= 2")
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    logits = decoder(batch["features"], inputs, inputs.eq(PAD_ID))
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        targets.reshape(-1),
        ignore_index=PAD_ID,
        label_smoothing=label_smoothing,
        reduction="sum",
    )
    return loss, int(targets.ne(PAD_ID).sum())


# --- training config ---------------------------------------------------------------


def _is_int(value: Any, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class CaptionTrainingConfig:
    """Validated optimization settings shared by both caption decoders.

    AdamW with a linear warmup over ``warmup_epochs``, then cosine decay to zero.
    ``patience`` stops training after that many epochs without a lower val loss
    (``None`` disables early stopping), and ``grad_clip`` caps the gradient norm
    (``None`` disables it). ``amp`` uses float16 autocast on CUDA only.
    """

    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_epochs: float = 1.0
    label_smoothing: float = 0.1
    grad_clip: float | None = 1.0
    patience: int | None = 5
    amp: bool = True
    num_workers: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        if not _is_int(self.epochs, 1):
            raise ValueError("epochs must be an integer >= 1")
        if not _is_int(self.batch_size, 1):
            raise ValueError("batch_size must be an integer >= 1")
        if not _is_number(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a finite number > 0")
        if not _is_number(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be a finite number >= 0")
        if not _is_number(self.warmup_epochs) or self.warmup_epochs < 0:
            raise ValueError("warmup_epochs must be a finite number >= 0")
        if not _is_number(self.label_smoothing) or not 0 <= self.label_smoothing < 1:
            raise ValueError("label_smoothing must be a finite number in [0, 1)")
        if self.grad_clip is not None and (not _is_number(self.grad_clip) or self.grad_clip <= 0):
            raise ValueError("grad_clip must be a finite number > 0 or None")
        if self.patience is not None and not _is_int(self.patience, 1):
            raise ValueError("patience must be an integer >= 1 or None")
        if type(self.amp) is not bool:
            raise ValueError("amp must be a bool")
        if not _is_int(self.num_workers, 0):
            raise ValueError("num_workers must be an integer >= 0")
        if not _is_int(self.seed, 0) or self.seed >= 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- config file -------------------------------------------------------------------

_CONFIG_KEYS = {"task", "data", "model", "training", "decoding", "output_dir"}
_DATA_KEYS = {"prepared_dir", "cache_dir", "image_size", "min_freq", "max_len", "cache_sha256"}
_DECODING_KEYS = {"beam_size", "length_penalty", "no_repeat_ngram"}
_CACHE_PARTITIONS = ("train", "val", "test")


@dataclass(frozen=True)
class CaptionRunConfig:
    """A checked caption config file such as ``configs/caption_transformer.yaml``.

    ``model`` holds the decoder settings except ``vocab_size`` and ``max_len``,
    which :meth:`decoder_config` fills in from the vocabulary and ``max_len``,
    so both decoders share one file layout.
    """

    decoder: str
    model: dict[str, Any]
    training: CaptionTrainingConfig
    prepared_dir: str
    cache_dir: str
    image_size: int
    min_freq: int
    max_len: int
    cache_sha256: dict[str, str | None]
    beam_size: int
    length_penalty: float
    no_repeat_ngram: int
    output_dir: str

    def decoder_config(self, vocab_size: int) -> dict[str, Any]:
        """Settings for :func:`build_caption_decoder` once the vocabulary is known."""
        return {**self.model, "vocab_size": vocab_size, "max_len": self.max_len}

    def cache_path(self, partition: str) -> Path:
        return Path(self.cache_dir) / f"spatial_{partition}_{self.image_size}.pt"

    def decoding_options(self) -> dict[str, Any]:
        """Keyword arguments for :func:`beam_search`."""
        return {"beam_size": self.beam_size, "max_len": self.max_len,
                "length_penalty": self.length_penalty, "no_repeat_ngram": self.no_repeat_ngram}

    def to_dict(self) -> dict[str, Any]:
        """Plain values only (the training config becomes a dict), safe to store in a checkpoint."""
        return asdict(self)


def _config_section(raw: Mapping[str, Any], name: str, keys: set[str] | None) -> dict[str, Any]:
    section = raw[name]
    if not isinstance(section, dict):
        raise ValueError(f"config section '{name}' must be a mapping")
    if keys is not None and set(section) != keys:
        missing, unknown = sorted(keys - set(section)), sorted(set(section) - keys)
        raise ValueError(f"config section '{name}' has missing keys {missing} and unknown keys {unknown}")
    return dict(section)


def _non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def load_caption_run_config(path: str | Path) -> CaptionRunConfig:
    """Read a caption YAML config and check every value before any data or model is loaded.

    Every setting must be written out: unknown or missing keys are errors, so
    a typo or a deleted line can never silently fall back to a code default.
    The ``model`` keys must be exactly the decoder config dataclass fields
    (minus ``vocab_size`` and ``max_len``) and are checked by building that
    class; the ``training`` keys are checked by :class:`CaptionTrainingConfig`.
    """
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != _CONFIG_KEYS:
        raise ValueError(f"caption config must have exactly the sections {sorted(_CONFIG_KEYS)}")
    if raw["task"] != "caption":
        raise ValueError("caption config must set task: caption")
    data = _config_section(raw, "data", _DATA_KEYS)
    model = _config_section(raw, "model", None)
    # Every training setting must be written out: nothing falls back to a code default.
    training = _config_section(raw, "training", {field.name for field in fields(CaptionTrainingConfig)})
    decoding = _config_section(raw, "decoding", _DECODING_KEYS)

    if not _is_int(data["image_size"], 32) or data["image_size"] % 32:
        raise ValueError("data.image_size must be a positive multiple of 32")
    if not _is_int(data["min_freq"], 1):
        raise ValueError("data.min_freq must be an integer >= 1")
    if not _is_int(data["max_len"], 3):
        raise ValueError("data.max_len must be an integer >= 3 (<bos>, one word, <eos>)")
    hashes = data["cache_sha256"]
    if (not isinstance(hashes, dict) or set(hashes) != set(_CACHE_PARTITIONS)
            or any(value is not None and (not isinstance(value, str) or len(value) != 64
                                          or set(value) - set("0123456789abcdef"))
                   for value in hashes.values())):
        raise ValueError("data.cache_sha256 must map train, val and test to a lowercase SHA-256 or null")

    decoder = model.pop("decoder", None)
    _, config_class = _decoder_classes(decoder)
    if {"vocab_size", "max_len"} & set(model):
        raise ValueError("model must not set vocab_size or max_len; they come from the vocabulary and data.max_len")
    # Likewise every decoder setting except the two filled in above.
    _config_section({"model": model}, "model",
                    {field.name for field in fields(config_class)} - {"vocab_size", "max_len"})
    try:
        config_class(**model, vocab_size=len(SPECIAL_TOKENS) + 1, max_len=data["max_len"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"model: {error}") from error
    try:
        training_config = CaptionTrainingConfig(**training)
    except (TypeError, ValueError) as error:
        raise ValueError(f"training: {error}") from error
    _check_decoding_options(decoding["beam_size"], data["max_len"],
                            decoding["length_penalty"], decoding["no_repeat_ngram"])

    return CaptionRunConfig(
        decoder=decoder,
        model=model,
        training=training_config,
        prepared_dir=_non_empty_string(data["prepared_dir"], "data.prepared_dir"),
        cache_dir=_non_empty_string(data["cache_dir"], "data.cache_dir"),
        image_size=data["image_size"],
        min_freq=data["min_freq"],
        max_len=data["max_len"],
        cache_sha256=dict(hashes),
        beam_size=decoding["beam_size"],
        length_penalty=decoding["length_penalty"],
        no_repeat_ngram=decoding["no_repeat_ngram"],
        output_dir=_non_empty_string(raw["output_dir"], "output_dir"),
    )


# --- checkpoints -------------------------------------------------------------------

CHECKPOINT_SCHEMA_VERSION = 1
_CHECKPOINT_KEYS = {
    "schema_version", "tokenizer_version", "decoder", "vocabulary", "vocabulary_sha256",
    "training_config", "epoch", "history", "model_state", "training_state", "run_config",
}


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def _validate_checkpoint(payload: Any) -> CaptionVocabulary:
    """Check the checkpoint format before any model is built; return its vocabulary."""
    if not isinstance(payload, dict) or set(payload) != _CHECKPOINT_KEYS:
        raise ValueError("Caption checkpoint has missing or unexpected fields")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Unsupported caption checkpoint schema version")
    if type(payload["tokenizer_version"]) is not int or payload["tokenizer_version"] != TOKENIZER_VERSION:
        raise ValueError(
            f"Caption checkpoint tokenizer_version {payload['tokenizer_version']!r} differs from the "
            f"current tokenizer ({TOKENIZER_VERSION}); its vocabulary would encode captions differently"
        )
    decoder = payload["decoder"]
    if (not isinstance(decoder, dict) or set(decoder) != {"name", "config"}
            or decoder["name"] not in DECODERS or not isinstance(decoder["config"], dict)):
        raise ValueError("Invalid caption checkpoint decoder entry")
    vocabulary = CaptionVocabulary.from_dict(payload["vocabulary"])
    if vocabulary.sha256 != payload["vocabulary_sha256"]:
        raise ValueError("Caption checkpoint vocabulary SHA-256 mismatch")
    if decoder["config"].get("vocab_size") != len(vocabulary):
        raise ValueError("Caption checkpoint decoder vocab_size differs from its vocabulary")
    try:
        CaptionTrainingConfig(**payload["training_config"])
    except TypeError as error:
        raise ValueError("Invalid caption checkpoint training config") from error
    history = payload["history"]
    if (not _is_int(payload["epoch"], 1) or not isinstance(history, list)
            or [row.get("epoch") if isinstance(row, dict) else None for row in history]
            != list(range(1, payload["epoch"] + 1))):
        raise ValueError("Caption checkpoint history must hold one row per completed epoch")
    state = payload["model_state"]
    if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Invalid caption checkpoint model state")
    if payload["training_state"] is not None and not isinstance(payload["training_state"], dict):
        raise ValueError("Invalid caption checkpoint training state")
    if payload["run_config"] is not None and not isinstance(payload["run_config"], dict):
        raise ValueError("Invalid caption checkpoint run config")
    return vocabulary


def save_caption_checkpoint(
    path: str | Path,
    *,
    decoder_name: str,
    decoder: nn.Module,
    vocabulary: CaptionVocabulary,
    training_config: CaptionTrainingConfig,
    history: Sequence[Mapping[str, Any]],
    training_state: Mapping[str, Any] | None = None,
    run_config: Mapping[str, Any] | None = None,
) -> str:
    """Atomically write a decoder checkpoint and its ``.sha256`` sidecar.

    ``history`` holds one row per completed epoch, each with an ``epoch`` key
    counting from 1. ``training_state`` (optimizer, scheduler, RNG, ...) is only
    needed to resume training. ``run_config`` (``CaptionRunConfig.to_dict()``)
    records where the data lives and how to decode, so evaluation needs only
    the checkpoint. Returns the checkpoint file's SHA-256.
    """
    decoder_class, _ = _decoder_classes(decoder_name)
    if type(decoder) is not decoder_class:
        raise ValueError(f"decoder is not a {decoder_class.__name__}")
    if not isinstance(vocabulary, CaptionVocabulary):
        raise TypeError("vocabulary must be a CaptionVocabulary")
    if not isinstance(training_config, CaptionTrainingConfig):
        raise TypeError("training_config must be a CaptionTrainingConfig")
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "tokenizer_version": TOKENIZER_VERSION,
        "decoder": {"name": decoder_name, "config": decoder.config.to_dict()},
        "vocabulary": vocabulary.to_dict(),
        "vocabulary_sha256": vocabulary.sha256,
        "training_config": training_config.to_dict(),
        "epoch": len(history),
        "history": [dict(row) for row in history],
        "model_state": {name: tensor.detach().cpu() for name, tensor in decoder.state_dict().items()},
        "training_state": dict(training_state) if isinstance(training_state, Mapping) else training_state,
        "run_config": dict(run_config) if isinstance(run_config, Mapping) else run_config,
    }
    _validate_checkpoint(payload)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = digest_temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        digest = _file_sha256(temporary)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                         mode="w", encoding="ascii", delete=False) as stream:
            digest_temporary = Path(stream.name)
            stream.write(digest + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        os.replace(digest_temporary, _sidecar(path))
    finally:
        for leftover in (temporary, digest_temporary):
            if leftover is not None:
                leftover.unlink(missing_ok=True)
    return digest


def read_caption_checkpoint(path: str | Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    """Verify a checkpoint against its sidecar (and ``expected_sha256``) and load it safely."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        recorded = _sidecar(path).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as error:
        raise ValueError("Caption checkpoint SHA-256 sidecar missing or unreadable") from error
    digest = _file_sha256(path)
    if digest != recorded:
        raise ValueError("Caption checkpoint SHA-256 does not match its sidecar")
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Caption checkpoint SHA-256 does not match the expected value")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ValueError, IndexError) as error:
        raise ValueError("Cannot read safe caption checkpoint payload") from error
    if isinstance(payload, dict):
        payload.setdefault("run_config", None)  # older checkpoints were saved before this field existed
    _validate_checkpoint(payload)
    return payload


def load_caption_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    expected_sha256: str | None = None,
) -> tuple[nn.Module, CaptionVocabulary, dict[str, Any]]:
    """Rebuild the saved decoder in eval mode; return ``(decoder, vocabulary, payload)``."""
    payload = read_caption_checkpoint(path, expected_sha256=expected_sha256)
    vocabulary = CaptionVocabulary.from_dict(payload["vocabulary"])
    decoder = build_caption_decoder(payload["decoder"]["name"], payload["decoder"]["config"])
    try:
        decoder.load_state_dict(payload["model_state"], strict=True)
    except RuntimeError as error:
        raise ValueError("Caption checkpoint weights do not fit the saved decoder config") from error
    return decoder.to(device).eval(), vocabulary, payload


# --- training loop -----------------------------------------------------------------

LAST_CHECKPOINT = "last.pt"
BEST_CHECKPOINT = "best.pt"
HISTORY_FILE = "history.json"
TRACKING_FILE = "tracking.json"
TRACKING_MODES = ("mlflow", "json")
CAPTION_EXPERIMENT = "featherlens-t3-caption"
_EPOCH_METRICS = ("train_loss", "val_loss", "learning_rate", "seconds")


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class _Tracker:
    """Local MLflow logging under ``run_dir/mlruns``; ``mode="json"`` logs nothing extra.

    Uses only a local ``MlflowClient`` (no server, active run or autologging).
    A tracking failure is recorded in ``tracking.json`` and warned about, but
    never stops training. A resumed run continues the same MLflow run and only
    logs the epochs that are missing.
    """

    def __init__(self, run_dir: Path, mode: str, *, resume: bool) -> None:
        self.run_dir, self.client = run_dir, None
        path = run_dir / TRACKING_FILE
        saved = json.loads(path.read_text(encoding="utf-8")) if resume and path.is_file() else None
        if saved is not None and saved["mode"] != mode:
            raise ValueError(f"cannot resume: the run was tracked with {saved['mode']!r}, not {mode!r}")
        self.state = saved or {
            "mode": mode,
            "experiment": CAPTION_EXPERIMENT,
            "run_id": None,
            "status": "disabled" if mode == "json" else "pending",
            "errors": [],
        }
        if mode == "mlflow":
            self._open()
        self._save()

    def _save(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _write_json(self.run_dir / TRACKING_FILE, self.state)

    def _open(self) -> None:
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
        except ImportError as error:
            raise ImportError("MLflow is not installed; install requirements.txt or use tracking='json'") from error
        try:
            client = MlflowClient(tracking_uri=(self.run_dir / "mlruns").resolve().as_uri())
            if self.state["run_id"]:
                client.get_run(self.state["run_id"])
                client.update_run(self.state["run_id"], status="RUNNING")
            else:
                experiment = client.get_experiment_by_name(CAPTION_EXPERIMENT)
                experiment_id = (experiment.experiment_id if experiment
                                 else client.create_experiment(CAPTION_EXPERIMENT))
                self.state["run_id"] = client.create_run(experiment_id).info.run_id
            self.state.update(status="running", version=mlflow.__version__)
            self.client = client
        except Exception as error:
            self._error(error)

    def _error(self, error: Exception) -> None:
        message = f"{type(error).__name__}: {error}"
        self.state["errors"].append(message)
        self.state["status"] = "error"
        warnings.warn(f"MLflow tracking stopped ({message}); training continues", stacklevel=3)
        if self.client is not None:
            try:
                self.client.set_terminated(self.state["run_id"], status="FAILED")
            except Exception as termination_error:
                self.state["errors"].append(f"{type(termination_error).__name__}: {termination_error}")
        self.client = None
        self._save()

    def sync(self, params: Mapping[str, Any], history: Sequence[Mapping[str, Any]], tags: Mapping[str, Any]) -> None:
        """Log params once, every epoch not logged yet, and the current tags."""
        if self.client is None:
            return
        try:
            run_id = self.state["run_id"]
            logged_params = self.client.get_run(run_id).data.params
            for key, value in params.items():
                if key not in logged_params:
                    self.client.log_param(run_id, key, value)
                elif logged_params[key] != str(value):
                    raise ValueError(f"MLflow parameter differs from the resumed run: {key}")
            for key in _EPOCH_METRICS:
                logged = {point.step: point.value for point in self.client.get_metric_history(run_id, key)}
                for row in history:
                    if row["epoch"] not in logged:
                        self.client.log_metric(run_id, key, row[key], step=row["epoch"])
                    elif logged[row["epoch"]] != row[key]:
                        raise ValueError(f"MLflow metric differs from the checkpoint history: {key}")
            for key, value in tags.items():
                self.client.set_tag(run_id, key, str(value))
        except Exception as error:
            self._error(error)

    def finish(self, succeeded: bool, artifacts: Sequence[Path] = ()) -> None:
        if self.client is not None:
            try:
                for path in artifacts:
                    self.client.log_artifact(self.state["run_id"], str(path))
                self.client.set_terminated(self.state["run_id"], status="FINISHED" if succeeded else "FAILED")
                self.state["status"] = "finished" if succeeded else "failed"
            except Exception as error:
                self._error(error)
        self._save()


def _warmup_cosine(total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    """Learning-rate factor: linear warmup up to 1, then cosine decay to 0 at ``total_steps``."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return factor


def _check_dataset(dataset: Any, partition: str) -> None:
    if not isinstance(dataset, CaptionFeatureDataset):
        raise TypeError(f"{partition} data must be a CaptionFeatureDataset")
    if dataset.mode != "pairs":
        raise ValueError(f"{partition} data must use mode='pairs' (one item per caption)")
    if dataset.partition != partition:
        raise ValueError(f"{partition} data comes from the {dataset.partition!r} partition")


def _capture_rng() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    cuda_states = state["torch_cuda"]
    if cuda_states:
        if torch.cuda.is_available() and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        else:
            warnings.warn("GPU count changed since the checkpoint; CUDA dropout will not replay exactly")


def _check_resume(
    payload: Mapping[str, Any],
    decoder_name: str,
    decoder: nn.Module,
    vocabulary: CaptionVocabulary,
    config: CaptionTrainingConfig,
) -> None:
    if payload["training_state"] is None:
        raise ValueError("checkpoint has no training state to resume from")
    if payload["decoder"] != {"name": decoder_name, "config": decoder.config.to_dict()}:
        raise ValueError("cannot resume: the decoder name or config differs from the checkpoint")
    if payload["vocabulary_sha256"] != vocabulary.sha256:
        raise ValueError("cannot resume: the vocabulary differs from the checkpoint")
    if payload["training_config"] != config.to_dict():
        raise ValueError("cannot resume: the training config differs from the checkpoint")


def _train_epoch(
    decoder: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    config: CaptionTrainingConfig,
    use_amp: bool,
) -> float:
    """One pass over the train loader; returns the label-smoothed loss per token."""
    decoder.train()
    loss_total, token_total = torch.zeros((), device=device), 0
    for batch in loader:
        batch = {key: batch[key].to(device, non_blocking=True) for key in ("features", "tokens")}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss_sum, tokens = caption_loss(decoder, batch, label_smoothing=config.label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss_sum / tokens).backward()
        if config.grad_clip is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(decoder.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()  # the schedule advances once per batch
        loss_total += loss_sum.detach()
        token_total += tokens
    return float(loss_total) / token_total


@torch.no_grad()
def _validation_loss(decoder: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> float:
    """Plain (unsmoothed) cross-entropy per token in eval mode."""
    decoder.eval()
    loss_total, token_total = torch.zeros((), device=device), 0
    for batch in loader:
        batch = {key: batch[key].to(device, non_blocking=True) for key in ("features", "tokens")}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss_sum, tokens = caption_loss(decoder, batch)
        loss_total += loss_sum
        token_total += tokens
    return float(loss_total) / token_total


def train_caption_decoder(
    decoder: nn.Module,
    *,
    decoder_name: str,
    train_data: CaptionFeatureDataset,
    val_data: CaptionFeatureDataset,
    vocabulary: CaptionVocabulary,
    config: CaptionTrainingConfig,
    run_dir: str | Path,
    device: str | torch.device = "cpu",
    resume: bool = False,
    tracking: str = "mlflow",
    on_epoch: Callable[[dict[str, Any]], None] | None = None,
    run_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a caption decoder with teacher forcing and keep the lowest-val-loss weights.

    After every epoch, ``run_dir`` gets ``last.pt`` (weights plus optimizer,
    scheduler, AMP scaler and RNG state, for ``resume=True``), ``best.pt`` when
    the val loss improves, and ``history.json``; the epoch is logged to the
    local MLflow experiment ``featherlens-t3-caption`` (``tracking="json"``
    skips MLflow), and then ``on_epoch(row)`` is called. The shuffle order
    depends only on ``seed`` and the epoch number, so a resumed run continues
    exactly as if it had never stopped. ``run_config`` is stored in both
    checkpoints for later evaluation. Returns the ``history.json`` summary
    plus the ``tracking`` state.
    """
    if tracking not in TRACKING_MODES:
        raise ValueError(f"tracking must be one of {TRACKING_MODES}")
    if not isinstance(config, CaptionTrainingConfig):
        raise TypeError("config must be a CaptionTrainingConfig")
    if not isinstance(vocabulary, CaptionVocabulary):
        raise TypeError("vocabulary must be a CaptionVocabulary")
    _check_dataset(train_data, "train")
    _check_dataset(val_data, "val")
    decoder_class, _ = _decoder_classes(decoder_name)
    if type(decoder) is not decoder_class:
        raise ValueError(f"decoder is not a {decoder_class.__name__}")
    if decoder.config.vocab_size != len(vocabulary):
        raise ValueError("decoder vocab_size differs from the vocabulary size")

    device = torch.device(device)
    run_dir = Path(run_dir)
    last_path, best_path = run_dir / LAST_CHECKPOINT, run_dir / BEST_CHECKPOINT
    if resume and not last_path.is_file():
        raise FileNotFoundError(f"cannot resume: {last_path} does not exist")
    if not resume and last_path.exists():
        raise FileExistsError(f"{last_path} already exists; pass resume=True or use a new run_dir")

    use_amp = config.amp and device.type == "cuda"
    decoder.to(device)
    train_generator, val_generator = torch.Generator(), torch.Generator()
    loader_options = dict(
        batch_size=config.batch_size,
        collate_fn=collate_captions,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.num_workers > 0,
    )
    train_loader = DataLoader(train_data, shuffle=True, generator=train_generator, **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, generator=val_generator, **loader_options)

    steps_per_epoch = len(train_loader)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _warmup_cosine(config.epochs * steps_per_epoch, round(config.warmup_epochs * steps_per_epoch))
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history: list[dict[str, Any]] = []
    best_epoch, best_val_loss, bad_epochs, stop_reason = 0, math.inf, 0, None
    if resume:
        payload = read_caption_checkpoint(last_path)
        _check_resume(payload, decoder_name, decoder, vocabulary, config)
        state = payload["training_state"]
        decoder.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        if scaler.is_enabled() and state["scaler_state"]:
            scaler.load_state_dict(state["scaler_state"])
        _restore_rng(state["rng_state"])
        history = payload["history"]
        best_epoch, best_val_loss = state["best_epoch"], state["best_val_loss"]
        bad_epochs, stop_reason = state["epochs_without_improvement"], state["stop_reason"]
    else:
        random.seed(config.seed)
        torch.manual_seed(config.seed)

    tracker = _Tracker(run_dir, tracking, resume=resume)
    params = {
        "decoder": decoder_name,
        **{f"decoder.{key}": value for key, value in decoder.config.to_dict().items()},
        **{f"training.{key}": value for key, value in config.to_dict().items()},
        "vocab_size": len(vocabulary),
        "vocabulary_sha256": vocabulary.sha256,
        "tokenizer_version": TOKENIZER_VERSION,
        "train_images": len(train_data.image_ids),
        "train_captions": len(train_data),
        "val_images": len(val_data.image_ids),
        "val_captions": len(val_data),
    }
    # Tags may change between resumed sessions (another GPU); params may not.
    runtime_tags = {"device": device.type, "amp_active": use_amp, "torch_version": torch.__version__}
    checkpoint_options = dict(decoder_name=decoder_name, decoder=decoder, vocabulary=vocabulary,
                              training_config=config, run_config=run_config)
    try:
        for epoch in range(len(history) + 1, config.epochs + 1):
            if stop_reason is not None:
                break
            started = time.perf_counter()
            train_generator.manual_seed(config.seed + epoch)
            train_loss = _train_epoch(decoder, train_loader, optimizer, scheduler, scaler, device, config, use_amp)
            val_loss = _validation_loss(decoder, val_loader, device, use_amp)
            if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
                raise FloatingPointError(
                    f"epoch {epoch} produced a non-finite loss (train {train_loss}, val {val_loss})"
                )
            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": scheduler.get_last_lr()[0],
                "seconds": round(time.perf_counter() - started, 3),
            })

            if val_loss < best_val_loss:
                best_epoch, best_val_loss, bad_epochs = epoch, val_loss, 0
                save_caption_checkpoint(best_path, history=history, **checkpoint_options)
            else:
                bad_epochs += 1
            if config.patience is not None and bad_epochs >= config.patience:
                stop_reason = "early_stopping"
            elif epoch == config.epochs:
                stop_reason = "completed"

            save_caption_checkpoint(last_path, history=history, training_state={
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "rng_state": _capture_rng(),
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "epochs_without_improvement": bad_epochs,
                "stop_reason": stop_reason,
            }, **checkpoint_options)
            summary = _summary(decoder_name, history, best_epoch, best_val_loss, stop_reason, best_path)
            _write_json(run_dir / HISTORY_FILE, summary)
            tracker.sync(params, history, {**runtime_tags, **_summary_tags(summary)})
            if on_epoch is not None:
                on_epoch(dict(history[-1]))
    except BaseException:
        tracker.finish(succeeded=False)  # a resumed run reopens the same MLflow run
        raise

    summary = _summary(decoder_name, history, best_epoch, best_val_loss, stop_reason, best_path)
    tracker.sync(params, history, {**runtime_tags, **_summary_tags(summary)})
    tracker.finish(succeeded=True, artifacts=[run_dir / HISTORY_FILE])
    decoder.eval()
    return {**summary, "tracking": dict(tracker.state)}


def _summary_tags(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {key: summary[key] for key in ("stop_reason", "best_epoch", "best_val_loss", "best_sha256")}


def _summary(
    decoder_name: str,
    history: list[dict[str, Any]],
    best_epoch: int,
    best_val_loss: float,
    stop_reason: str | None,
    best_path: Path,
) -> dict[str, Any]:
    return {
        "decoder": decoder_name,
        "epochs_completed": len(history),
        "stop_reason": stop_reason,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_checkpoint": best_path.name,
        "best_sha256": _sidecar(best_path).read_text(encoding="ascii").strip(),
        "history": [dict(row) for row in history],
    }


# --- evaluation --------------------------------------------------------------------


def evaluate_caption_loss(
    decoder: nn.Module,
    dataset: CaptionFeatureDataset,
    *,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> float:
    """Plain cross-entropy per caption token over a pairs-mode dataset, in fp32 eval mode."""
    if not isinstance(dataset, CaptionFeatureDataset) or dataset.mode != "pairs":
        raise ValueError("loss evaluation needs a pairs-mode CaptionFeatureDataset")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_captions)
    return _validation_loss(decoder, loader, torch.device(device), use_amp=False)


@torch.no_grad()
def generate_captions(
    decoder: nn.Module,
    dataset: CaptionFeatureDataset,
    vocabulary: CaptionVocabulary,
    *,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    **decoding: Any,
) -> list[dict[str, Any]]:
    """Caption every image of an images-mode dataset with ``decoder.generate``.

    ``decoding`` (``beam_size``, ``max_len``, ``length_penalty``,
    ``no_repeat_ngram``) is passed to ``generate``. Each result holds the
    ``image_id``, the generated ``caption`` text and the cleaned ``references``.
    """
    if not isinstance(dataset, CaptionFeatureDataset) or dataset.mode != "images":
        raise ValueError("caption generation needs an images-mode CaptionFeatureDataset")
    device = torch.device(device)
    decoder.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_captions)
    results: list[dict[str, Any]] = []
    for batch in loader:
        token_ids = decoder.generate(batch["features"].to(device), **decoding)
        for image_id, ids, references in zip(batch["image_ids"].tolist(), token_ids.cpu(), batch["references"]):
            results.append({"image_id": image_id, "caption": vocabulary.decode(ids), "references": list(references)})
    return results

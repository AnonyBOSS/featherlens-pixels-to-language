"""Shared Task 3 caption decoding and training for the Transformer and LSTM decoders.

Decoding and the loss only call ``decoder(feats, tokens, pad_mask)``, the frozen
``BaseCaptionDecoder`` ``forward``, so the same greedy and beam search, loss, and
checkpoints serve every caption decoder registered in ``DECODERS``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import importlib
import math
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.data.captioning import (
    BOS_ID,
    EOS_ID,
    MAX_CAPTION_LEN,
    PAD_ID,
    TOKENIZER_VERSION,
    CaptionVocabulary,
)

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "DECODERS",
    "CaptionTrainingConfig",
    "beam_search",
    "build_caption_decoder",
    "caption_loss",
    "load_caption_checkpoint",
    "read_caption_checkpoint",
    "save_caption_checkpoint",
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


# --- checkpoints -------------------------------------------------------------------

CHECKPOINT_SCHEMA_VERSION = 1
_CHECKPOINT_KEYS = {
    "schema_version", "tokenizer_version", "decoder", "vocabulary", "vocabulary_sha256",
    "training_config", "epoch", "history", "model_state", "training_state",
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
) -> str:
    """Atomically write a decoder checkpoint and its ``.sha256`` sidecar.

    ``history`` holds one row per completed epoch, each with an ``epoch`` key
    counting from 1. ``training_state`` (optimizer, scheduler, RNG, ...) is only
    needed to resume training. Returns the checkpoint file's SHA-256.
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

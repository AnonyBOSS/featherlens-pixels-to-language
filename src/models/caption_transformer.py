"""Transformer cross-attention caption decoder over frozen ConvNeXt-Tiny spatial tokens.

The decoder reads cached raw ``encoder[7]`` tokens ``[B, H*W, 768]``, applies the
missing ``LayerNorm(768)``, projects them to ``d_model`` with learned 2D row and
column positions, and decodes captions autoregressively with causal self-attention
and cross-attention to the image grid.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import nn

from src.data.captioning import MAX_CAPTION_LEN, PAD_ID

__all__ = ["CaptionTransformerConfig", "CaptionTransformerDecoder"]


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class CaptionTransformerConfig:
    """Hyperparameters for :class:`CaptionTransformerDecoder`.

    ``max_grid_size`` bounds the image grid side, so the default 14 accepts both
    224px (7x7) and 448px (14x14) caches.
    """

    vocab_size: int
    feature_dim: int = 768
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.25
    max_len: int = MAX_CAPTION_LEN
    max_grid_size: int = 14
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        for name in ("vocab_size", "feature_dim", "d_model", "nhead", "num_layers",
                     "dim_feedforward", "max_len", "max_grid_size"):
            _positive_int(getattr(self, name), name)
        if self.vocab_size <= PAD_ID:
            raise ValueError("vocab_size must include the special tokens")
        if self.d_model % self.nhead:
            raise ValueError("d_model must be divisible by nhead")
        if self.max_len < 2:
            raise ValueError("max_len must be at least 2")
        if (isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float))
                or not 0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(self.tie_embeddings, bool):
            raise TypeError("tie_embeddings must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CaptionTransformerDecoder(nn.Module):
    """Model A for Task 3; satisfies ``src.models.contracts.BaseCaptionDecoder``."""

    def __init__(self, config: CaptionTransformerConfig) -> None:
        super().__init__()
        if not isinstance(config, CaptionTransformerConfig):
            raise TypeError("config must be a CaptionTransformerConfig")
        self.config = config
        d_model = config.d_model

        self.feature_norm = nn.LayerNorm(config.feature_dim)
        self.feature_projection = nn.Linear(config.feature_dim, d_model)
        self.row_embedding = nn.Embedding(config.max_grid_size, d_model)
        self.col_embedding = nn.Embedding(config.max_grid_size, d_model)

        self.token_embedding = nn.Embedding(config.vocab_size, d_model, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(config.max_len, d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)

        layer = nn.TransformerDecoderLayer(
            d_model,
            config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, config.num_layers, norm=nn.LayerNorm(d_model))
        self.output_projection = nn.Linear(d_model, config.vocab_size)
        self._reset_parameters()
        if config.tie_embeddings:
            self.output_projection.weight = self.token_embedding.weight

    def _reset_parameters(self) -> None:
        for embedding in (self.row_embedding, self.col_embedding, self.position_embedding):
            nn.init.normal_(embedding.weight, std=0.02)
        nn.init.normal_(self.token_embedding.weight, std=self.config.d_model ** -0.5)
        with torch.no_grad():
            self.token_embedding.weight[PAD_ID].zero_()
        nn.init.zeros_(self.output_projection.bias)

    def encode_memory(self, feats: torch.Tensor) -> torch.Tensor:
        """Normalize, project, and position-encode image tokens to ``[B, H*W, d_model]``."""
        if not isinstance(feats, torch.Tensor):
            raise TypeError("feats must be a torch.Tensor")
        if feats.ndim != 3 or feats.shape[0] < 1 or feats.shape[2] != self.config.feature_dim:
            raise ValueError(f"feats must have shape [B, H*W, {self.config.feature_dim}]")
        side = math.isqrt(feats.shape[1])
        if side < 1 or side * side != feats.shape[1] or side > self.config.max_grid_size:
            raise ValueError(
                f"feats must hold a square grid of at most {self.config.max_grid_size}x"
                f"{self.config.max_grid_size} tokens"
            )
        feats = feats.to(self.feature_projection.weight.dtype)
        memory = self.feature_projection(self.feature_norm(feats))
        # Grid cell (r, c) gets row_embedding[r] + col_embedding[c]. Cells are
        # listed row by row, matching ``spatial.flatten(2)`` on the [B, C, H, W]
        # stage output, so token r * side + c is cell (r, c).
        index = torch.arange(side, device=feats.device)
        rows = self.row_embedding(index)  # [side, d_model]
        cols = self.col_embedding(index)  # [side, d_model]
        grid = (rows[:, None, :] + cols[None, :, :]).reshape(side * side, -1)
        return memory + grid

    def decode(
        self,
        memory: torch.Tensor,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return logits ``[B, T, V]`` for ``tokens`` given encoded ``memory``."""
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.dtype != torch.int64:
            raise ValueError("tokens must be an int64 tensor with shape [B, T]")
        batch, length = tokens.shape
        if batch != memory.shape[0] or length < 1:
            raise ValueError("tokens must match the feature batch and be non-empty")
        if length > self.config.max_len:
            raise ValueError(f"tokens are longer than max_len={self.config.max_len}")
        if pad_mask is not None and (
            not isinstance(pad_mask, torch.Tensor) or pad_mask.dtype != torch.bool or pad_mask.shape != tokens.shape
        ):
            raise ValueError("pad_mask must be a bool tensor matching tokens")

        positions = torch.arange(length, device=tokens.device)
        hidden = self.token_embedding(tokens) * math.sqrt(self.config.d_model) + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)
        causal = torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(1)
        hidden = self.decoder(hidden, memory, tgt_mask=causal, tgt_key_padding_mask=pad_mask)
        return self.output_projection(hidden).float()

    def forward(
        self,
        feats: torch.Tensor,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced logits ``[B, T, V]``; ``pad_mask`` is ``True`` on padding."""
        return self.decode(self.encode_memory(feats), tokens, pad_mask)

    @torch.no_grad()
    def generate(self, feats: torch.Tensor, beam_size: int = 1, **kwargs: Any) -> torch.Tensor:
        """Return token IDs ``[B, T_gen]`` from the shared greedy/beam decoder.

        ``beam_size=1`` is greedy decoding. Extra keyword arguments (for example
        ``length_penalty`` or ``no_repeat_ngram``) are passed through.
        """
        from src.training.caption_trainer import beam_search

        kwargs.setdefault("max_len", self.config.max_len)
        return beam_search(self, feats, beam_size=beam_size, **kwargs)

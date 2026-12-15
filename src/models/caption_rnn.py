"""LSTM/GRU + Bahdanau spatial-attention caption decoder over frozen ConvNeXt-Tiny tokens.

The decoder reads cached raw ``encoder[7]`` tokens ``[B, L, 768]``, applies the
missing ``LayerNorm(768)``, projects them to ``d_model``, and decodes captions
step-by-step with additive spatial attention over the image grid.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import nn

from src.data.captioning import MAX_CAPTION_LEN, PAD_ID, SPECIAL_TOKENS

__all__ = ["CaptionLSTMConfig", "CaptionLSTMDecoder"]

_CELL_TYPES = ("lstm", "gru")


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class CaptionLSTMConfig:
    """Hyperparameters for :class:`CaptionLSTMDecoder`."""

    vocab_size: int
    feature_dim: int = 768
    d_model: int = 256
    hidden_size: int = 512
    attention_dim: int = 256
    dropout: float = 0.3
    max_len: int = MAX_CAPTION_LEN
    cell_type: str = "lstm"
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "feature_dim",
            "d_model",
            "hidden_size",
            "attention_dim",
            "max_len",
        ):
            _positive_int(getattr(self, name), name)
        if self.vocab_size < len(SPECIAL_TOKENS):
            raise ValueError(
                f"vocab_size must be at least {len(SPECIAL_TOKENS)} to include special tokens"
            )
        if self.max_len < 2:
            raise ValueError("max_len must be at least 2")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not 0.0 <= self.dropout < 1.0
        ):
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(self.cell_type, str) or self.cell_type not in _CELL_TYPES:
            raise ValueError(f"cell_type must be one of {_CELL_TYPES}")
        if not isinstance(self.tie_embeddings, bool):
            raise TypeError("tie_embeddings must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CaptionLSTMDecoder(nn.Module):
    """Model B for Task 3; satisfies ``src.models.contracts.BaseCaptionDecoder``."""

    def __init__(self, config: CaptionLSTMConfig) -> None:
        super().__init__()
        if not isinstance(config, CaptionLSTMConfig):
            raise TypeError("config must be a CaptionLSTMConfig")
        self.config = config

        self.feature_norm = nn.LayerNorm(config.feature_dim)
        self.feature_projection = nn.Linear(config.feature_dim, config.d_model)

        self.init_h = nn.Linear(config.d_model, config.hidden_size)
        self.init_c = (
            nn.Linear(config.d_model, config.hidden_size)
            if config.cell_type == "lstm"
            else None
        )

        self.attn_memory = nn.Linear(config.d_model, config.attention_dim)
        self.attn_hidden = nn.Linear(
            config.hidden_size, config.attention_dim, bias=False
        )
        self.attn_v = nn.Linear(config.attention_dim, 1, bias=False)

        self.token_embedding = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=PAD_ID
        )
        self.dropout = nn.Dropout(config.dropout)

        cell_input_dim = 2 * config.d_model
        if config.cell_type == "lstm":
            self.cell: nn.Module = nn.LSTMCell(cell_input_dim, config.hidden_size)
        else:
            self.cell = nn.GRUCell(cell_input_dim, config.hidden_size)

        self.out_proj = nn.Linear(
            config.hidden_size + 2 * config.d_model, config.d_model
        )
        self.output_head = nn.Linear(config.d_model, config.vocab_size)
        self._reset_parameters()
        if config.tie_embeddings:
            self.output_head.weight = self.token_embedding.weight

    def _reset_parameters(self) -> None:
        nn.init.normal_(
            self.token_embedding.weight, std=self.config.d_model ** -0.5
        )
        with torch.no_grad():
            self.token_embedding.weight[PAD_ID].zero_()
        nn.init.zeros_(self.output_head.bias)

    def _validate_inputs(
        self,
        feats: torch.Tensor,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if not isinstance(feats, torch.Tensor):
            raise TypeError("feats must be a torch.Tensor")
        if (
            feats.ndim != 3
            or feats.shape[0] < 1
            or feats.shape[1] < 1
            or feats.shape[2] != self.config.feature_dim
        ):
            raise ValueError(
                f"feats must have shape [B, L, {self.config.feature_dim}] with B, L >= 1"
            )
        if not isinstance(tokens, torch.Tensor):
            raise TypeError("tokens must be a torch.Tensor")
        if (
            tokens.ndim != 2
            or tokens.dtype == torch.bool
            or tokens.dtype.is_floating_point
            or tokens.dtype.is_complex
        ):
            raise ValueError("tokens must be an integer tensor with shape [B, T]")
        if tokens.shape[0] != feats.shape[0] or tokens.shape[1] < 1:
            raise ValueError("tokens must match the feature batch and be non-empty")
        token_ids = tokens.to(torch.int64)
        if int(token_ids.min()) < 0 or int(token_ids.max()) >= self.config.vocab_size:
            raise ValueError(
                f"tokens must be in [0, {self.config.vocab_size})"
            )
        if pad_mask is not None and (
            not isinstance(pad_mask, torch.Tensor)
            or pad_mask.dtype != torch.bool
            or pad_mask.shape != tokens.shape
        ):
            raise ValueError("pad_mask must be a bool tensor matching tokens")
        return token_ids

    def _encode_memory(self, feats: torch.Tensor) -> torch.Tensor:
        feats = feats.to(self.feature_projection.weight.dtype)
        return self.feature_projection(self.feature_norm(feats))

    def forward_with_attention(
        self,
        feats: torch.Tensor,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return teacher-forced ``(logits, attn_weights)`` as float32 ``([B, T, V], [B, T, L])``."""
        token_ids = self._validate_inputs(feats, tokens, pad_mask)
        memory = self._encode_memory(feats)
        mem_att = self.attn_memory(memory)

        mean_mem = memory.mean(dim=1)
        h = torch.tanh(self.init_h(mean_mem))
        c = torch.tanh(self.init_c(mean_mem)) if self.init_c is not None else None

        seq_len = token_ids.shape[1]
        logits_steps: list[torch.Tensor] = []
        attn_steps: list[torch.Tensor] = []

        for step in range(seq_len):
            energy = self.attn_v(
                torch.tanh(mem_att + self.attn_hidden(h).unsqueeze(1))
            ).squeeze(-1)
            alpha_t = torch.softmax(energy, dim=-1)
            context_t = torch.bmm(
                alpha_t.to(memory.dtype).unsqueeze(1), memory
            ).squeeze(1)
            emb_t = self.dropout(
                self.token_embedding(token_ids[:, step])
            ).to(memory.dtype)
            rnn_input = torch.cat([emb_t, context_t], dim=-1)

            if c is not None:
                h_new, c_new = self.cell(
                    rnn_input, (h.to(rnn_input.dtype), c.to(rnn_input.dtype))
                )
            else:
                h_new = self.cell(rnn_input, h.to(rnn_input.dtype))
                c_new = None

            if pad_mask is not None:
                step_pad = pad_mask[:, step].unsqueeze(-1)
                h = torch.where(step_pad, h.to(h_new.dtype), h_new)
                if c is not None and c_new is not None:
                    c = torch.where(step_pad, c.to(c_new.dtype), c_new)
            else:
                h = h_new
                c = c_new

            pre = self.dropout(
                torch.tanh(
                    self.out_proj(
                        torch.cat(
                            [h, context_t.to(h.dtype), emb_t.to(h.dtype)], dim=-1
                        )
                    )
                )
            )
            logits_steps.append(self.output_head(pre))
            attn_steps.append(alpha_t)

        logits = torch.stack(logits_steps, dim=1).float()
        attn_weights = torch.stack(attn_steps, dim=1).float()
        return logits, attn_weights

    def forward(
        self,
        feats: torch.Tensor,
        tokens: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced logits ``[B, T, V]``; ``pad_mask`` is ``True`` on padding."""
        logits, _ = self.forward_with_attention(feats, tokens, pad_mask)
        return logits

    @torch.no_grad()
    def generate(
        self, feats: torch.Tensor, beam_size: int = 1, **kwargs: Any
    ) -> torch.Tensor:
        """Return token IDs ``[B, T_gen]`` from the shared greedy/beam decoder."""
        from src.training.caption_trainer import beam_search

        kwargs.setdefault("max_len", self.config.max_len)
        return beam_search(self, feats, beam_size=beam_size, **kwargs)

    @torch.no_grad()
    def generate_with_attention(
        self, feats: torch.Tensor, beam_size: int = 1, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate captions and return aligned spatial attention ``[B, T_gen - 1, L]``."""
        ids = self.generate(feats, beam_size=beam_size, **kwargs)
        if ids.size(1) <= 1:
            empty = torch.empty(
                (feats.shape[0], 0, feats.shape[1]),
                dtype=torch.float32,
                device=ids.device,
            )
            return ids, empty

        was_training = self.training
        self.eval()
        try:
            inputs = ids[:, :-1]
            _, attn_weights = self.forward_with_attention(
                feats, inputs, inputs.eq(PAD_ID)
            )
        finally:
            self.train(was_training)
        return ids, attn_weights

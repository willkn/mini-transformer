"""Token and learned positional embeddings."""

from __future__ import annotations

import math

import torch
from torch import nn

from mini_transformer.config import TransformerConfig


class PositionalEncoding(nn.Module):
    """Learned absolute positional embedding, added once to token embeddings."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.pos_embedding = nn.Embedding(config.max_seq_len, config.d_model)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Add positional information to `x`.

        Args:
            x: token embeddings of shape (batch, seq_len, d_model).
            start_pos: position of the first token in `x` within the full
                sequence (nonzero during incremental decoding).
        """
        _, seq_len, _ = x.shape
        position_ids = torch.arange(start_pos, start_pos + seq_len, device=x.device)
        return x + self.pos_embedding(position_ids)


class TokenEmbedding(nn.Module):
    """Token embedding lookup, scaled by sqrt(d_model) as in the original paper."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.scale = math.sqrt(config.d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids) * self.scale

"""Position-wise feedforward blocks."""

from __future__ import annotations

import torch
from torch import nn

from mini_transformer.config import TransformerConfig


class FeedForward(nn.Module):
    """Two-layer MLP with a GELU nonlinearity, applied per position."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.up_proj = nn.Linear(config.d_model, config.d_ff)
        self.activation = nn.GELU()
        self.down_proj = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up_proj(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.down_proj(x)
        x = self.dropout(x)
        return x


class SwiGLU(nn.Module):
    """Gated feedforward with a SiLU-activated gate, as used in Llama/gpt-oss.

    out = down_proj(silu(gate_proj(x)) * up_proj(x))

    `gate_proj(x)` decides, per dimension, how much of `up_proj(x)` to let
    through — a learned, input-dependent gate rather than a fixed
    nonlinearity. Costs one extra d_model -> d_ff matrix versus the plain MLP.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = self.activation(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


def get_feedforward(config: TransformerConfig) -> nn.Module:
    """Instantiate the feedforward module named by `config.feedforward_impl`.

    Raises:
        ValueError: if `config.feedforward_impl` is not recognized.
    """
    if config.feedforward_impl == "gelu_mlp":
        return FeedForward(config)
    if config.feedforward_impl == "swiglu":
        return SwiGLU(config)
    raise ValueError(f"Unknown feedforward_impl: {config.feedforward_impl!r}")

"""A single pre-norm transformer decoder block."""

from __future__ import annotations

import torch
from torch import nn

from mini_transformer.attention import get_attention
from mini_transformer.cache import KVCache
from mini_transformer.config import TransformerConfig
from mini_transformer.feedforward import get_feedforward
from mini_transformer.norm import RMSNorm


class TransformerBlock(nn.Module):
    """Pre-norm block: x + Attn(Norm(x)), then x + FF(Norm(x))."""

    def __init__(self, config: TransformerConfig, layer_idx: int = 0):
        """
        Args:
            config: model configuration, forwarded to the sub-modules.
            layer_idx: this block's position in the model's stack. Only
                matters for "gpt_oss" attention — see `attention.get_attention`.
        """
        super().__init__()
        self.attn = get_attention(config, layer_idx=layer_idx)
        self.ff = get_feedforward(config)
        self.norm1 = RMSNorm(config.d_model)
        self.norm2 = RMSNorm(config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask=mask, kv_cache=kv_cache, start_pos=start_pos)
        x = x + self.ff(self.norm2(x))
        return x

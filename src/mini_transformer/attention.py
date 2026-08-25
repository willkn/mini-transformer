"""Attention implementations.

`get_attention` is a factory so the rest of the model never imports a concrete
attention class directly — swapping in a new implementation only means adding
a class here and a branch in the factory.
"""

from __future__ import annotations

import math

import einops
import torch
from torch import nn

from mini_transformer.cache import KVCache
from mini_transformer.config import TransformerConfig
from mini_transformer.rope import RotaryPositionalEmbedding, apply_rotary_pos_emb


class MultiHeadAttention(nn.Module):
    """Standard scaled dot-product multi-head self-attention with a causal mask."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """Apply causal self-attention.

        Args:
            x: input of shape (batch, seq_len, d_model).
            mask: unused — a causal mask is always built internally.
            kv_cache: optional cache to read past keys/values from and write
                this step's into, for incremental decoding.
            start_pos: index of the first token in `x` within the full
                sequence; used to place entries correctly in `kv_cache`.

        Returns:
            Tensor of shape (batch, seq_len, d_model).
        """
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.n_heads)
        k = einops.rearrange(k, "b s (h d) -> b h s d", h=self.n_heads)
        v = einops.rearrange(v, "b s (h d) -> b h s d", h=self.n_heads)

        if kv_cache is not None:
            # k/v may now span more positions than q — q is only the new
            # tokens this call, k/v are the full cached history plus them.
            k, v = kv_cache.update(k, v, start_pos)

        seq_len, key_len = q.shape[2], k.shape[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_model // self.n_heads)

        # Absolute positions, so this is correct with or without a cache:
        # with no cache, start_pos=0 and key_len==seq_len (plain causal mask);
        # with a cache, queries start at start_pos but keys start at 0.
        query_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device)
        key_pos = torch.arange(0, key_len, device=x.device)
        causal_mask = key_pos[None, :] > query_pos[:, None]
        scores = scores.masked_fill(causal_mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v

        out = einops.rearrange(out, "b h s d -> b s (h d)")
        return self.out_proj(out)


class GptOssAttention(nn.Module):
    """GQA + RoPE + optional sliding-window masking + learned attention sinks.

    Mirrors OpenAI's gpt-oss models:
      - Grouped-query attention: fewer key/value heads than query heads,
        each KV head shared by a group of query heads.
      - RoPE applied to q/k inside attention, instead of a learned positional
        embedding added once to the residual stream.
      - Alternating full and local (sliding-window) attention across layers,
        fixed per layer at construction via `is_sliding`.
      - A per-head learned "sink" logit: an extra softmax column with no
        corresponding value, letting a head route some probability mass to
        nothing rather than distributing it entirely over real tokens.
    """

    def __init__(self, config: TransformerConfig, is_sliding: bool = False):
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.d_head = config.d_model // config.n_heads
        self.n_groups = self.n_heads // self.n_kv_heads
        self.sliding_window = config.sliding_window
        self.is_sliding = is_sliding
        self.use_attention_sinks = config.use_attention_sinks

        # Q projects to the full n_heads * d_head; K/V project to the
        # smaller n_kv_heads * d_head — this is the GQA parameter saving.
        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.d_head)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.d_head)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.d_head)
        self.out_proj = nn.Linear(self.n_heads * self.d_head, self.d_model)
        self.dropout = nn.Dropout(config.dropout)

        self.rope = RotaryPositionalEmbedding(self.d_head, theta=config.rope_theta)

        if self.use_attention_sinks:
            self.sink_logits = nn.Parameter(torch.zeros(self.n_heads))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """Apply GQA + RoPE self-attention, with optional sliding window / sinks.

        Args:
            x: input of shape (batch, seq_len, d_model).
            mask: unused — a causal (+ optional sliding-window) mask is
                always built internally.
            kv_cache: optional cache to read past (rotated, pre-GQA-repeat)
                keys/values from and write this step's into.
            start_pos: index of the first token in `x` within the full
                sequence; used for RoPE's absolute position and the
                sliding-window mask.

        Returns:
            Tensor of shape (batch, seq_len, d_model).
        """
        batch, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = einops.rearrange(q, "b s (h d) -> b h s d", h=self.n_heads)
        k = einops.rearrange(k, "b s (h d) -> b h s d", h=self.n_kv_heads)
        v = einops.rearrange(v, "b s (h d) -> b h s d", h=self.n_kv_heads)

        # Applied before the GQA repeat, so each real head is rotated once —
        # rotating after duplication would just rotate identical copies.
        cos, sin = self.rope(seq_len, start_pos, x.device, x.dtype)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        if kv_cache is not None:
            # Cache the small (n_kv_heads) rotated k/v, before duplication —
            # exactly what makes GQA's cache smaller than plain MHA's.
            # Previously-cached entries were already rotated when written.
            k, v = kv_cache.update(k, v, start_pos)

        key_len = k.shape[2]

        # Duplicate each kv head across its group of query heads so the
        # matmuls below see matching head counts. Query head i reads from
        # kv head i // n_groups.
        k = einops.repeat(k, "b h s d -> b (h g) s d", g=self.n_groups)
        v = einops.repeat(v, "b h s d -> b (h g) s d", g=self.n_groups)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)

        query_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device)
        key_pos = torch.arange(0, key_len, device=x.device)
        blocked = key_pos[None, :] > query_pos[:, None]
        if self.is_sliding:
            too_old = key_pos[None, :] <= (query_pos[:, None] - self.sliding_window)
            blocked = blocked | too_old
        scores = scores.masked_fill(blocked, float("-inf"))

        if self.use_attention_sinks:
            # One extra column per head: unmasked, no corresponding value.
            # Dropped after softmax, having already absorbed some of the
            # probability mass that would otherwise go to real tokens.
            sink = self.sink_logits.view(1, self.n_heads, 1, 1).expand(batch, self.n_heads, seq_len, 1)
            scores = torch.cat([scores, sink], dim=-1)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        if self.use_attention_sinks:
            attn = attn[..., :-1]

        out = attn @ v
        out = einops.rearrange(out, "b h s d -> b s (h d)")
        return self.out_proj(out)


def get_attention(config: TransformerConfig, layer_idx: int = 0) -> nn.Module:
    """Instantiate the attention module named by `config.attention_impl`.

    Args:
        config: model configuration; `config.attention_impl` selects the
            implementation ("vanilla" or "gpt_oss").
        layer_idx: this layer's index in the model's block stack. Only used
            by "gpt_oss", together with `config.use_alternating_attention`,
            to decide whether this layer uses sliding-window or full attention.

    Raises:
        ValueError: if `config.attention_impl` is not recognized.
    """
    if config.attention_impl == "vanilla":
        return MultiHeadAttention(config)
    if config.attention_impl == "gpt_oss":
        is_sliding = config.use_alternating_attention and (layer_idx % 2 == 0)
        return GptOssAttention(config, is_sliding=is_sliding)
    raise ValueError(f"Unknown attention_impl: {config.attention_impl!r}")

"""Rotary positional embeddings, applied to q/k inside attention."""

from __future__ import annotations

import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    """Precomputes rotation frequencies for a given head dimension."""

    def __init__(self, d_head: int, theta: float = 10000.0):
        super().__init__()
        if d_head % 2 != 0:
            raise ValueError(f"RoPE requires an even head dimension, got {d_head}")

        exponent = torch.arange(0, d_head, 2, dtype=torch.float32) / d_head
        inv_freq = 1.0 / (theta**exponent)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, seq_len: int, start_pos: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (cos, sin), each (seq_len, d_head)."""
        positions = torch.arange(start_pos, start_pos + seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(positions, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[x1, x2] -> [-x2, x1], splitting the last dim in half."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate q or k (batch, n_heads, seq_len, d_head) using cos/sin (seq_len, d_head)."""
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return x * cos + rotate_half(x) * sin

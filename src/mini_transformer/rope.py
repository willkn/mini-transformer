"""Rotary positional embeddings (RoPE).

Unlike `embeddings.PositionalEncoding` (a learned table added once to the
residual stream), RoPE is applied *inside* attention, directly to the query
and key vectors, every layer — it rotates each head's vector by an angle
proportional to its position, so the dot product q·k naturally encodes
relative position without any extra addition to the residual stream.
"""

from __future__ import annotations

import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    """Precomputes rotation frequencies for a given head dimension."""

    def __init__(self, d_head: int, theta: float = 10000.0):
        """Set up the per-dimension rotation frequencies.

        Args:
            d_head: dimension of a single attention head (must be even —
                RoPE rotates pairs of dimensions against each other).
            theta: base for the geometric progression of frequencies, as in
                the original RoPE paper / Llama's default of 10000.
        """
        super().__init__()
        if d_head % 2 != 0:
            raise ValueError(f"RoPE requires an even head dimension, got {d_head}")

        # One frequency per pair of dimensions: dims (0,1) rotate fastest,
        # dims (d_head-2, d_head-1) rotate slowest. This geometric spread is
        # what lets RoPE encode both fine-grained (nearby) and coarse
        # (far-apart) relative position in different dimensions at once.
        exponent = torch.arange(0, d_head, 2, dtype=torch.float32) / d_head
        inv_freq = 1.0 / (theta**exponent)  # shape (d_head // 2,)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, seq_len: int, start_pos: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin rotation tables for a span of positions.

        Args:
            seq_len: number of positions to compute angles for.
            start_pos: index of the first position (nonzero during
                incremental decoding, so later tokens still get the right
                absolute rotation).
            device: device to place the tables on.
            dtype: dtype to cast the tables to.

        Returns:
            Tuple of (cos, sin), each of shape (seq_len, d_head) — the
            per-dimension frequency is duplicated across both halves so the
            tables broadcast directly against a (..., seq_len, d_head) tensor.
        """
        positions = torch.arange(start_pos, start_pos + seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(positions, self.inv_freq)  # (seq_len, d_head // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, d_head)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split the last dim in half and swap-and-negate: [x1, x2] -> [-x2, x1].

    Args:
        x: tensor of shape (..., d_head), d_head even.

    Returns:
        Tensor of the same shape.
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply the RoPE rotation to q or k.

    Args:
        x: query or key tensor of shape (batch, n_heads, seq_len, d_head).
        cos: shape (seq_len, d_head), from `RotaryPositionalEmbedding.forward`.
        sin: shape (seq_len, d_head), same source.

    Returns:
        Tensor of the same shape as `x`, rotated.
    """
    cos = cos[None, None, :, :]  # -> (1, 1, seq_len, d_head), broadcasts over batch/heads
    sin = sin[None, None, :, :]
    return x * cos + rotate_half(x) * sin

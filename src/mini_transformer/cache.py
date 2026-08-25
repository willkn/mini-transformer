"""KV-cache for incremental decoding."""

from __future__ import annotations

import torch


class KVCache:
    """Per-layer cache of past key/value tensors, one per transformer block."""

    def __init__(
        self,
        max_batch_size: int,
        max_seq_len: int,
        n_heads: int,
        d_head: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        """`n_heads` is `n_kv_heads` for GQA — the cache stores keys/values pre-duplication."""
        self.max_seq_len = max_seq_len
        self.cache_k = torch.zeros(max_batch_size, n_heads, max_seq_len, d_head, device=device, dtype=dtype)
        self.cache_v = torch.zeros(max_batch_size, n_heads, max_seq_len, d_head, device=device, dtype=dtype)

    def update(
        self, keys: torch.Tensor, values: torch.Tensor, start_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write keys/values at `start_pos`, return the full history so far."""
        batch_size, _, seq_len, _ = keys.shape
        end_pos = start_pos + seq_len

        self.cache_k[:batch_size, :, start_pos:end_pos] = keys
        self.cache_v[:batch_size, :, start_pos:end_pos] = values

        return self.cache_k[:batch_size, :, :end_pos], self.cache_v[:batch_size, :, :end_pos]

    def reset(self) -> None:
        self.cache_k.zero_()
        self.cache_v.zero_()

"""KV-cache for incremental decoding.

Kept separate from `attention.py` so any attention implementation can read
and write through the same interface.
"""

from __future__ import annotations

import torch


class KVCache:
    """Per-layer cache of past key/value tensors.

    A model holds one `KVCache` per transformer block. Each call to `update`
    writes the newly computed keys/values for the current step(s) and
    returns the full keys/values seen so far (past + present).
    """

    def __init__(
        self,
        max_batch_size: int,
        max_seq_len: int,
        n_heads: int,
        d_head: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            max_batch_size: largest batch size this cache will be used with.
            max_seq_len: largest total sequence length (prompt + generated).
                The cache does not evict — writing past this silently clips.
            n_heads: number of heads to store. For grouped-query attention
                this is `n_kv_heads`, not `n_heads` — the cache stores
                keys/values before they're duplicated across query head
                groups, which is the memory saving GQA is for.
            d_head: dimension per head.
            device: device to allocate the buffers on.
            dtype: dtype for the buffers.
        """
        self.max_seq_len = max_seq_len
        self.cache_k = torch.zeros(max_batch_size, n_heads, max_seq_len, d_head, device=device, dtype=dtype)
        self.cache_v = torch.zeros(max_batch_size, n_heads, max_seq_len, d_head, device=device, dtype=dtype)

    def update(
        self, keys: torch.Tensor, values: torch.Tensor, start_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new keys/values at `start_pos` and return keys/values so far.

        Args:
            keys: new keys of shape (batch, n_heads, seq_len, d_head).
            values: new values of shape (batch, n_heads, seq_len, d_head).
            start_pos: position at which `keys`/`values` begin.

        Returns:
            Tuple of (all_keys, all_values), each of shape
            (batch, n_heads, start_pos + seq_len, d_head).
        """
        batch_size, _, seq_len, _ = keys.shape
        end_pos = start_pos + seq_len

        self.cache_k[:batch_size, :, start_pos:end_pos] = keys
        self.cache_v[:batch_size, :, start_pos:end_pos] = values

        return self.cache_k[:batch_size, :, :end_pos], self.cache_v[:batch_size, :, :end_pos]

    def reset(self) -> None:
        """Clear the cache so it can be reused for a new generation call."""
        self.cache_k.zero_()
        self.cache_v.zero_()

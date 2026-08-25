"""The full decoder-only transformer language model."""

from __future__ import annotations

import torch
from torch import nn

from mini_transformer.block import TransformerBlock
from mini_transformer.cache import KVCache
from mini_transformer.config import TransformerConfig
from mini_transformer.embeddings import PositionalEncoding, TokenEmbedding
from mini_transformer.norm import RMSNorm


class TransformerLM(nn.Module):
    """Decoder-only transformer: embed -> N blocks -> final norm -> LM head."""

    def __init__(self, config: TransformerConfig):
        super().__init__()

        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_layers = config.n_layers
        self.max_seq_len = config.max_seq_len

        self.token_embedding = TokenEmbedding(config)
        # RoPE-based attention applies positional info inside attention
        # itself, so only build the learned table when something uses it.
        self.positional_encoding = PositionalEncoding(config) if config.position_encoding == "learned" else None
        self.blocks = nn.ModuleList([TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)])
        self.norm = RMSNorm(dim=config.d_model, eps=1e-6)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.embedding.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Small-std init (GPT-2/nanoGPT style) instead of PyTorch's defaults.

        `nn.Embedding` defaults to std=1, much larger than `nn.Linear`'s
        default. With `tie_weights=True`, logits are a d_model-dim dot
        product of two such vectors, so their variance blows up to ~d_model
        before any training happens. A small fixed std avoids that.
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[KVCache] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the model forward, optionally computing loss.

        Args:
            token_ids: integer tensor of shape (batch, seq_len).
            targets: optional integer tensor of shape (batch, seq_len) used
                to compute next-token cross-entropy loss.
            kv_caches: optional list of one KVCache per block, for
                incremental decoding.
            start_pos: index of the first token in `token_ids` within the
                full sequence (nonzero during incremental decoding).

        Returns:
            Tuple of (logits, loss). loss is None if targets is None.
        """
        x = self.token_embedding(token_ids)
        if self.positional_encoding is not None:
            x = self.positional_encoding(x, start_pos=start_pos)

        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            x = block(x, kv_cache=cache, start_pos=start_pos)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))

        return logits, loss

    def init_kv_caches(self, max_batch_size: int, max_seq_len: int) -> list[KVCache]:
        """Allocate one KVCache per block for incremental decoding."""
        d_head = self.d_model // self.n_heads
        # gpt_oss caches the small (n_kv_heads) pre-GQA-repeat tensors;
        # vanilla has n_kv_heads == n_heads, so this is the same either way.
        cache_heads = self.config.n_kv_heads if self.config.attention_impl == "gpt_oss" else self.n_heads
        device = next(self.parameters()).device

        return [
            KVCache(
                max_batch_size=max_batch_size,
                max_seq_len=max_seq_len,
                n_heads=cache_heads,
                d_head=d_head,
                device=device,
            )
            for _ in range(self.n_layers)
        ]

    @torch.no_grad()
    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

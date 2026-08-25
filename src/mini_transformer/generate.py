"""Autoregressive sampling / generation."""

from __future__ import annotations

import torch

from mini_transformer.model import TransformerLM


@torch.no_grad()
def generate(
    model: TransformerLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    use_cache: bool = False,
) -> torch.Tensor:
    """Generate `max_new_tokens` tokens continuing from `prompt_ids`.

    Args:
        model: a trained (or in-progress) `TransformerLM`.
        prompt_ids: integer tensor of shape (batch, prompt_len) to condition on.
        max_new_tokens: number of tokens to generate.
        temperature: softmax temperature; lower is greedier, 0 means argmax.
        top_k: if set, restrict sampling to the top-k logits at each step.
        use_cache: if True, use `model.init_kv_caches` + incremental forward
            passes instead of recomputing the full sequence every step.

    Returns:
        Integer tensor of shape (batch, prompt_len + max_new_tokens).
    """
    if use_cache:
        return _generate_with_cache(model, prompt_ids, max_new_tokens, temperature, top_k)

    sequence = prompt_ids

    for _ in range(max_new_tokens):
        # No KV cache, so we recompute from scratch each step — but the
        # positional embedding table only has `max_seq_len` rows, so once the
        # sequence grows past that we have to feed only the most recent
        # `max_seq_len` tokens, not the whole (unbounded) history.
        context = sequence[:, -model.max_seq_len :]
        logits, _ = model(context)
        last_logits = logits[:, -1, :]
        next_token = sample_next_token(last_logits, temperature, top_k)
        sequence = torch.cat([sequence, next_token], dim=1)

    return sequence


def _generate_with_cache(
    model: TransformerLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> torch.Tensor:
    """Incremental-decoding path: O(1) work per new token instead of O(n).

    The first forward pass primes the cache with the whole prompt at once
    (start_pos=0); every pass after that feeds only the single most recently
    generated token, at whatever position it actually sits at — the cache
    supplies everything before it, so nothing gets recomputed.
    """
    kv_caches = model.init_kv_caches(max_batch_size=prompt_ids.shape[0], max_seq_len=model.max_seq_len)

    sequence = prompt_ids
    context = prompt_ids
    start_pos = 0

    for _ in range(max_new_tokens):
        logits, _ = model(context, kv_caches=kv_caches, start_pos=start_pos)
        last_logits = logits[:, -1, :]
        next_token = sample_next_token(last_logits, temperature, top_k)

        start_pos += context.shape[1]  # advance by however many tokens we just fed
        context = next_token  # every step after the first feeds just the new token
        sequence = torch.cat([sequence, next_token], dim=1)

    return sequence


def sample_next_token(
    logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None
) -> torch.Tensor:
    """Sample the next token id from a distribution over `logits`.

    Args:
        logits: tensor of shape (batch, vocab_size) — logits for the last position.
        temperature: softmax temperature; 0 means argmax (no sampling).
        top_k: if set, zero out all but the top-k logits before sampling.

    Returns:
        Integer tensor of shape (batch, 1).
    """
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k is not None:
        top_values, _ = torch.topk(logits, top_k, dim=-1)
        threshold = top_values[:, -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    probabilities = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probabilities, num_samples=1)

    return next_token


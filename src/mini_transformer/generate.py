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
    """Generate `max_new_tokens` tokens continuing from `prompt_ids`."""
    if use_cache:
        return _generate_with_cache(model, prompt_ids, max_new_tokens, temperature, top_k)

    sequence = prompt_ids

    for _ in range(max_new_tokens):
        context = sequence[:, -model.max_seq_len :]  # no cache, so cap context at max_seq_len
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
    """Primes the cache with the whole prompt, then feeds one new token per step."""
    kv_caches = model.init_kv_caches(max_batch_size=prompt_ids.shape[0], max_seq_len=model.max_seq_len)

    sequence = prompt_ids
    context = prompt_ids
    start_pos = 0

    for _ in range(max_new_tokens):
        logits, _ = model(context, kv_caches=kv_caches, start_pos=start_pos)
        last_logits = logits[:, -1, :]
        next_token = sample_next_token(last_logits, temperature, top_k)

        start_pos += context.shape[1]
        context = next_token  # after the first step, feed only the new token
        sequence = torch.cat([sequence, next_token], dim=1)

    return sequence


def sample_next_token(
    logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None
) -> torch.Tensor:
    """Sample the next token id from `logits` (shape (batch, vocab_size)). 0 temperature means argmax."""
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


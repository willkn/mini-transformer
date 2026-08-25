import torch

from mini_transformer.generate import generate, sample_next_token


def test_sample_next_token_shape():
    logits = torch.randn(3, 17)
    token = sample_next_token(logits)
    assert token.shape == (3, 1)


def test_sample_next_token_greedy_is_argmax():
    logits = torch.zeros(1, 5)
    logits[0, 3] = 10.0
    token = sample_next_token(logits, temperature=0.0)
    assert token.item() == 3


def test_generate_extends_sequence_by_max_new_tokens(tiny_model, tiny_config):
    tiny_model.eval()
    prompt = torch.randint(0, tiny_config.vocab_size, (2, 3))
    out = generate(tiny_model, prompt, max_new_tokens=5)
    assert out.shape == (2, 8)
    assert torch.equal(out[:, :3], prompt)


def test_generate_with_cache_matches_without_cache(tiny_model, tiny_config):
    """Once KV caching is wired up, cached generation must be deterministically
    identical to uncached generation for greedy decoding."""
    tiny_model.eval()
    prompt = torch.randint(0, tiny_config.vocab_size, (1, 3))

    torch.manual_seed(0)
    out_no_cache = generate(tiny_model, prompt, max_new_tokens=4, temperature=0.0, use_cache=False)
    torch.manual_seed(0)
    out_cache = generate(tiny_model, prompt, max_new_tokens=4, temperature=0.0, use_cache=True)

    assert torch.equal(out_no_cache, out_cache)

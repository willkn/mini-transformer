import torch

from mini_transformer.attention import GptOssAttention, get_attention
from mini_transformer.block import TransformerBlock
from mini_transformer.config import TransformerConfig, gpt_oss_style_config
from mini_transformer.feedforward import SwiGLU, get_feedforward
from mini_transformer.generate import generate
from mini_transformer.model import TransformerLM


def gpt_oss_config(**overrides) -> TransformerConfig:
    fields = dict(
        vocab_size=17,
        d_model=8,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=16,
        max_seq_len=32,
        dropout=0.0,
        attention_impl="gpt_oss",
        feedforward_impl="swiglu",
        position_encoding="none",
        use_alternating_attention=True,
        use_attention_sinks=True,
        sliding_window=3,
        tie_weights=True,
    )
    fields.update(overrides)
    return TransformerConfig(**fields)


def test_gqa_projections_are_smaller_than_full_mha():
    config = gpt_oss_config()
    attn = GptOssAttention(config, is_sliding=False)
    d_head = config.d_model // config.n_heads

    assert attn.k_proj.out_features == config.n_kv_heads * d_head
    assert attn.v_proj.out_features == config.n_kv_heads * d_head
    assert attn.k_proj.out_features < attn.q_proj.out_features


def test_n_heads_not_multiple_of_n_kv_heads_raises():
    import pytest

    with pytest.raises(ValueError):
        TransformerConfig(vocab_size=10, d_model=8, n_heads=4, n_kv_heads=3)


def test_gpt_oss_attention_output_shape():
    config = gpt_oss_config()
    attn = GptOssAttention(config, is_sliding=False)
    x = torch.randn(2, 6, config.d_model)
    out = attn(x)
    assert out.shape == x.shape


def test_causal_masking_still_holds_with_gqa_and_rope():
    config = gpt_oss_config()
    attn = GptOssAttention(config, is_sliding=False)
    attn.eval()
    x = torch.randn(1, 6, config.d_model)
    x_modified = x.clone()
    x_modified[:, -1, :] = torch.randn_like(x_modified[:, -1, :])

    with torch.no_grad():
        out = attn(x)
        out_modified = attn(x_modified)

    assert torch.allclose(out[:, :-1], out_modified[:, :-1], atol=1e-5)


def test_sliding_window_ignores_tokens_outside_the_window():
    """With sliding_window=3, changing a token more than 3 positions in the
    past must not affect the current position's output — but a token just
    inside the window must."""
    config = gpt_oss_config(sliding_window=3)
    attn = GptOssAttention(config, is_sliding=True)
    attn.eval()

    seq_len = 8
    x = torch.randn(1, seq_len, config.d_model)

    # Token far outside the window for the last position (position 0, window=3
    # means position 7 can only see positions 5, 6, 7).
    x_far = x.clone()
    x_far[:, 0, :] = torch.randn_like(x_far[:, 0, :])

    # Token just inside the window for the last position.
    x_near = x.clone()
    x_near[:, 6, :] = torch.randn_like(x_near[:, 6, :])

    with torch.no_grad():
        out = attn(x)
        out_far = attn(x_far)
        out_near = attn(x_near)

    assert torch.allclose(out[:, -1], out_far[:, -1], atol=1e-5)
    assert not torch.allclose(out[:, -1], out_near[:, -1], atol=1e-5)


def test_full_attention_layer_ignores_window_even_if_far():
    """is_sliding=False must see the whole causal history regardless of
    sliding_window."""
    config = gpt_oss_config(sliding_window=3)
    attn = GptOssAttention(config, is_sliding=False)
    attn.eval()

    seq_len = 8
    x = torch.randn(1, seq_len, config.d_model)
    x_far = x.clone()
    x_far[:, 0, :] = torch.randn_like(x_far[:, 0, :])

    with torch.no_grad():
        out = attn(x)
        out_far = attn(x_far)

    assert not torch.allclose(out[:, -1], out_far[:, -1], atol=1e-5)


def test_attention_sinks_add_learned_parameter():
    config = gpt_oss_config(use_attention_sinks=True)
    attn = GptOssAttention(config, is_sliding=False)
    assert hasattr(attn, "sink_logits")
    assert attn.sink_logits.shape == (config.n_heads,)


def test_no_attention_sinks_when_disabled():
    config = gpt_oss_config(use_attention_sinks=False)
    attn = GptOssAttention(config, is_sliding=False)
    assert not hasattr(attn, "sink_logits")


def test_get_attention_alternates_sliding_and_full_by_layer_idx():
    config = gpt_oss_config(use_alternating_attention=True)
    even_layer = get_attention(config, layer_idx=0)
    odd_layer = get_attention(config, layer_idx=1)
    assert even_layer.is_sliding is True
    assert odd_layer.is_sliding is False


def test_swiglu_output_shape():
    config = gpt_oss_config()
    ff = SwiGLU(config)
    x = torch.randn(2, 6, config.d_model)
    out = ff(x)
    assert out.shape == x.shape


def test_get_feedforward_selects_swiglu():
    config = gpt_oss_config(feedforward_impl="swiglu")
    assert isinstance(get_feedforward(config), SwiGLU)


def test_block_alternates_attention_type_via_layer_idx():
    config = gpt_oss_config(use_alternating_attention=True)
    even_block = TransformerBlock(config, layer_idx=0)
    odd_block = TransformerBlock(config, layer_idx=1)
    assert even_block.attn.is_sliding is True
    assert odd_block.attn.is_sliding is False


def test_full_model_forward_with_gpt_oss_style_config():
    config = gpt_oss_config()
    model = TransformerLM(config)
    assert model.positional_encoding is None  # RoPE lives in attention instead

    ids = torch.randint(0, config.vocab_size, (2, 6))
    targets = torch.randint(0, config.vocab_size, (2, 6))
    logits, loss = model(ids, targets=targets)

    assert logits.shape == (2, 6, config.vocab_size)
    assert loss is not None and loss.item() > 0


def test_incremental_decoding_matches_full_forward_gpt_oss():
    """The trickier cache case: GQA (cache stores the small n_kv_heads
    tensors, pre-duplication) + RoPE (rotated once, cached rotated) +
    sliding window smaller than the sequence, so later positions must
    correctly ignore early cached entries once they fall outside the window."""
    config = gpt_oss_config(sliding_window=3)
    model = TransformerLM(config)
    model.eval()
    ids = torch.randint(0, config.vocab_size, (1, 6))

    with torch.no_grad():
        full_logits, _ = model(ids)

        caches = model.init_kv_caches(max_batch_size=1, max_seq_len=6)
        step_logits = []
        for t in range(ids.shape[1]):
            logits, _ = model(ids[:, t : t + 1], kv_caches=caches, start_pos=t)
            step_logits.append(logits)
        incremental_logits = torch.cat(step_logits, dim=1)

    assert torch.allclose(full_logits, incremental_logits, atol=1e-4)


def test_generate_with_cache_matches_without_cache_gpt_oss():
    config = gpt_oss_config(sliding_window=3)
    model = TransformerLM(config)
    model.eval()
    prompt = torch.randint(0, config.vocab_size, (1, 3))

    torch.manual_seed(0)
    out_no_cache = generate(model, prompt, max_new_tokens=4, temperature=0.0, use_cache=False)
    torch.manual_seed(0)
    out_cache = generate(model, prompt, max_new_tokens=4, temperature=0.0, use_cache=True)

    assert torch.equal(out_no_cache, out_cache)


def test_gpt_oss_style_config_preset_builds_a_working_model():
    config = gpt_oss_style_config(vocab_size=50, d_model=16, n_heads=4, n_layers=2, d_ff=32, max_seq_len=16)
    model = TransformerLM(config)
    ids = torch.randint(0, config.vocab_size, (1, 5))
    logits, _ = model(ids)
    assert logits.shape == (1, 5, config.vocab_size)


def test_vanilla_config_still_works_unaffected():
    """Regression guard: the original architecture must be completely
    unaffected by all the new gpt-oss-style additions."""
    config = TransformerConfig(vocab_size=17, d_model=8, n_layers=2, n_heads=2, d_ff=16, max_seq_len=32)
    model = TransformerLM(config)
    assert model.positional_encoding is not None

    ids = torch.randint(0, config.vocab_size, (2, 6))
    logits, _ = model(ids)
    assert logits.shape == (2, 6, config.vocab_size)

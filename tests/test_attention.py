import pytest
import torch

from mini_transformer.attention import MultiHeadAttention, get_attention


def test_output_shape_matches_input(tiny_config):
    attn = MultiHeadAttention(tiny_config)
    x = torch.randn(2, 6, tiny_config.d_model)
    out = attn(x)
    assert out.shape == x.shape


def test_causal_masking_ignores_future_tokens(tiny_config):
    """Changing a future token must not change an earlier position's output."""
    attn = MultiHeadAttention(tiny_config)
    attn.eval()
    x = torch.randn(1, 6, tiny_config.d_model)
    x_modified = x.clone()
    x_modified[:, -1, :] = torch.randn_like(x_modified[:, -1, :])

    with torch.no_grad():
        out = attn(x)
        out_modified = attn(x_modified)

    assert torch.allclose(out[:, :-1], out_modified[:, :-1], atol=1e-5)


def test_get_attention_returns_module_for_known_impl(tiny_config):
    module = get_attention(tiny_config)
    assert isinstance(module, torch.nn.Module)


def test_get_attention_raises_for_unknown_impl(tiny_config):
    tiny_config.attention_impl = "not_a_real_impl"
    with pytest.raises(ValueError):
        get_attention(tiny_config)

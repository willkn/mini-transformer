import torch

from mini_transformer.block import TransformerBlock


def test_output_shape_matches_input(tiny_config):
    block = TransformerBlock(tiny_config)
    x = torch.randn(2, 6, tiny_config.d_model)
    out = block(x)
    assert out.shape == x.shape


def test_causal_masking_ignores_future_tokens(tiny_config):
    block = TransformerBlock(tiny_config)
    block.eval()
    x = torch.randn(1, 6, tiny_config.d_model)
    x_modified = x.clone()
    x_modified[:, -1, :] = torch.randn_like(x_modified[:, -1, :])

    with torch.no_grad():
        out = block(x)
        out_modified = block(x_modified)

    assert torch.allclose(out[:, :-1], out_modified[:, :-1], atol=1e-5)

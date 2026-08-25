import torch

from mini_transformer.feedforward import FeedForward


def test_output_shape_matches_input(tiny_config):
    ff = FeedForward(tiny_config)
    x = torch.randn(3, 7, tiny_config.d_model)
    out = ff(x)
    assert out.shape == x.shape

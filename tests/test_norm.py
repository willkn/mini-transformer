import torch

from mini_transformer.norm import RMSNorm


def test_output_shape_matches_input():
    norm = RMSNorm(dim=16)
    x = torch.randn(2, 5, 16)
    out = norm(x)
    assert out.shape == x.shape


def test_normalizes_scale():
    norm = RMSNorm(dim=16)
    with torch.no_grad():
        norm.weight.fill_(1.0)
    x = torch.randn(2, 5, 16) * 100
    out = norm(x)
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2)

import pytest
import torch

from mini_transformer.rope import RotaryPositionalEmbedding, apply_rotary_pos_emb, rotate_half


def test_cos_sin_shape():
    rope = RotaryPositionalEmbedding(d_head=8)
    cos, sin = rope(seq_len=5, start_pos=0, device=torch.device("cpu"), dtype=torch.float32)
    assert cos.shape == (5, 8)
    assert sin.shape == (5, 8)


def test_odd_head_dim_raises():
    with pytest.raises(ValueError):
        RotaryPositionalEmbedding(d_head=7)


def test_rotation_preserves_norm():
    """RoPE is a rotation, so it must not change each vector's magnitude."""
    rope = RotaryPositionalEmbedding(d_head=8)
    cos, sin = rope(seq_len=4, start_pos=0, device=torch.device("cpu"), dtype=torch.float32)
    x = torch.randn(2, 3, 4, 8)  # (batch, heads, seq_len, d_head)

    rotated = apply_rotary_pos_emb(x, cos, sin)

    assert torch.allclose(x.norm(dim=-1), rotated.norm(dim=-1), atol=1e-5)


def test_start_pos_changes_rotation():
    rope = RotaryPositionalEmbedding(d_head=8)
    cos0, sin0 = rope(seq_len=3, start_pos=0, device=torch.device("cpu"), dtype=torch.float32)
    cos5, sin5 = rope(seq_len=3, start_pos=5, device=torch.device("cpu"), dtype=torch.float32)

    assert not torch.allclose(cos0, cos5)


def test_rotate_half_shape_and_values():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    out = rotate_half(x)
    assert out.shape == x.shape
    assert torch.allclose(out, torch.tensor([[-3.0, -4.0, 1.0, 2.0]]))


def test_relative_position_dot_product_depends_only_on_offset():
    """Core RoPE property: q_i . k_j after rotation depends only on (i - j),
    not on the absolute positions i and j."""
    rope = RotaryPositionalEmbedding(d_head=16)
    torch.manual_seed(0)
    q = torch.randn(1, 1, 1, 16)
    k = torch.randn(1, 1, 1, 16)

    def rotated_dot(q_pos: int, k_pos: int) -> float:
        cos_q, sin_q = rope(seq_len=1, start_pos=q_pos, device=torch.device("cpu"), dtype=torch.float32)
        cos_k, sin_k = rope(seq_len=1, start_pos=k_pos, device=torch.device("cpu"), dtype=torch.float32)
        q_rot = apply_rotary_pos_emb(q, cos_q, sin_q)
        k_rot = apply_rotary_pos_emb(k, cos_k, sin_k)
        return (q_rot * k_rot).sum().item()

    # (q_pos=2, k_pos=0) and (q_pos=7, k_pos=5) have the same offset (2).
    dot_a = rotated_dot(2, 0)
    dot_b = rotated_dot(7, 5)

    assert abs(dot_a - dot_b) < 1e-4

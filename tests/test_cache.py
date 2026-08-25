import torch

from mini_transformer.cache import KVCache


def test_update_appends_and_returns_full_history():
    cache = KVCache(max_batch_size=2, max_seq_len=10, n_heads=2, d_head=4)

    k1 = torch.randn(2, 2, 3, 4)
    v1 = torch.randn(2, 2, 3, 4)
    all_k, all_v = cache.update(k1, v1, start_pos=0)
    assert all_k.shape == (2, 2, 3, 4)
    assert torch.allclose(all_k, k1)

    k2 = torch.randn(2, 2, 1, 4)
    v2 = torch.randn(2, 2, 1, 4)
    all_k, all_v = cache.update(k2, v2, start_pos=3)
    assert all_k.shape == (2, 2, 4, 4)
    assert torch.allclose(all_k[:, :, :3], k1)
    assert torch.allclose(all_k[:, :, 3:], k2)


def test_reset_clears_cache():
    cache = KVCache(max_batch_size=1, max_seq_len=10, n_heads=1, d_head=2)
    k = torch.randn(1, 1, 3, 2)
    v = torch.randn(1, 1, 3, 2)
    cache.update(k, v, start_pos=0)
    cache.reset()
    all_k, _ = cache.update(k, v, start_pos=0)
    assert all_k.shape == (1, 1, 3, 2)
    assert torch.allclose(all_k, k)

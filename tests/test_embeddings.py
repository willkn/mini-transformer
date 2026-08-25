import torch

from mini_transformer.embeddings import PositionalEncoding, TokenEmbedding


def test_token_embedding_shape(tiny_config):
    emb = TokenEmbedding(tiny_config)
    ids = torch.randint(0, tiny_config.vocab_size, (4, 10))
    out = emb(ids)
    assert out.shape == (4, 10, tiny_config.d_model)


def test_positional_encoding_shape(tiny_config):
    pos = PositionalEncoding(tiny_config)
    x = torch.randn(4, 10, tiny_config.d_model)
    out = pos(x)
    assert out.shape == x.shape


def test_positional_encoding_start_pos_offsets_result(tiny_config):
    pos = PositionalEncoding(tiny_config)
    x = torch.zeros(1, 5, tiny_config.d_model)
    out_from_0 = pos(x, start_pos=0)
    out_from_3 = pos(x, start_pos=3)
    assert not torch.allclose(out_from_0, out_from_3)

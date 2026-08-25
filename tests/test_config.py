import pytest

from mini_transformer.config import TransformerConfig


def test_valid_config_does_not_raise():
    TransformerConfig(vocab_size=10, d_model=8, n_heads=2)


def test_incompatible_heads_raises():
    with pytest.raises(ValueError):
        TransformerConfig(vocab_size=10, d_model=8, n_heads=3)

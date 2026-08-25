"""Shared pytest fixtures: a tiny config/model small enough to run instantly on CPU."""

import torch
import pytest

from mini_transformer.config import TransformerConfig
from mini_transformer.model import TransformerLM

torch.manual_seed(0)


@pytest.fixture
def tiny_config() -> TransformerConfig:
    """A deliberately tiny config so tests run in milliseconds on CPU."""
    return TransformerConfig(
        vocab_size=17,
        d_model=8,
        n_layers=2,
        n_heads=2,
        d_ff=16,
        max_seq_len=32,
        dropout=0.0,
        attention_impl="vanilla",
        tie_weights=True,
    )


@pytest.fixture
def tiny_model(tiny_config: TransformerConfig) -> TransformerLM:
    """A freshly initialized model built from `tiny_config`."""
    return TransformerLM(tiny_config)

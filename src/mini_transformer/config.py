"""Model + training configuration."""

from dataclasses import dataclass


@dataclass
class TransformerConfig:
    """Hyperparameters for the model architecture."""

    vocab_size: int
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    max_seq_len: int = 256
    dropout: float = 0.1
    attention_impl: str = "vanilla"  # "vanilla" or "gpt_oss"
    feedforward_impl: str = "gelu_mlp"  # "gelu_mlp" or "swiglu"
    position_encoding: str = "learned"  # "learned" or "none" (RoPE lives in attention instead)
    tie_weights: bool = True
    n_kv_heads: int | None = None  # GQA key/value heads (gpt_oss only); defaults to n_heads
    rope_theta: float = 10000.0  # gpt_oss only
    sliding_window: int = 128  # gpt_oss only
    use_alternating_attention: bool = False  # even layers sliding, odd layers full (gpt_oss only)
    use_attention_sinks: bool = False  # gpt_oss only

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")

        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be a multiple of n_kv_heads ({self.n_kv_heads})")


def gpt_oss_style_config(vocab_size: int, **overrides) -> TransformerConfig:
    """Preset bundling GQA, RoPE, alternating attention, sinks, and SwiGLU."""
    fields = dict(
        attention_impl="gpt_oss",
        feedforward_impl="swiglu",
        position_encoding="none",
        use_alternating_attention=True,
        use_attention_sinks=True,
        n_kv_heads=2,
        sliding_window=128,
    )
    fields.update(overrides)
    return TransformerConfig(vocab_size=vocab_size, **fields)


@dataclass
class TrainConfig:
    """Hyperparameters for the training loop."""

    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int = 2000
    warmup_steps: int = 100
    grad_clip: float = 1.0  # 0 disables clipping
    eval_interval: int = 200
    eval_iters: int = 50
    device: str = "cpu"
    seed: int = 0

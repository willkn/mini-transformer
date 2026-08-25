"""Model + training configuration."""

from dataclasses import dataclass


@dataclass
class TransformerConfig:
    """Hyperparameters for the model architecture.

    Attributes:
        vocab_size: number of tokens in the vocabulary.
        d_model: embedding / residual stream dimension.
        n_layers: number of transformer blocks stacked.
        n_heads: number of attention heads (must divide d_model).
        d_ff: hidden dimension of the feedforward block.
        max_seq_len: maximum sequence length supported by positional encodings.
        dropout: dropout probability applied throughout the model.
        attention_impl: "vanilla" (plain MHA + learned positional embedding)
            or "gpt_oss" (GQA + RoPE + alternating full/sliding-window
            attention + learned attention sinks). Resolved via
            `attention.get_attention`.
        feedforward_impl: "gelu_mlp" or "swiglu" (gated SiLU, as in
            Llama/gpt-oss). Resolved via `feedforward.get_feedforward`.
        position_encoding: "learned" adds a positional embedding to the
            residual stream once (used with "vanilla" attention). "none"
            adds nothing there — used with "gpt_oss" attention, where RoPE
            supplies positional information inside attention itself.
        tie_weights: whether the output projection shares weights with the
            token embedding.
        n_kv_heads: number of key/value heads for grouped-query attention
            (gpt_oss only). Must divide n_heads. Defaults to n_heads (no
            grouping) if left as None.
        rope_theta: base frequency for rotary positional embeddings
            (gpt_oss only).
        sliding_window: window size in tokens for layers using local
            attention (gpt_oss only, with use_alternating_attention).
        use_alternating_attention: if True, even-indexed layers use a
            sliding-window mask and odd-indexed layers use full causal
            attention (gpt_oss only). If False, every layer is full causal.
        use_attention_sinks: if True, each head gets a learned scalar "sink"
            logit that participates in the softmax denominator with no
            corresponding value (gpt_oss only).
    """

    vocab_size: int
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    max_seq_len: int = 256
    dropout: float = 0.1
    attention_impl: str = "vanilla"
    feedforward_impl: str = "gelu_mlp"
    position_encoding: str = "learned"
    tie_weights: bool = True
    n_kv_heads: int | None = None
    rope_theta: float = 10000.0
    sliding_window: int = 128
    use_alternating_attention: bool = False
    use_attention_sinks: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")

        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be a multiple of n_kv_heads ({self.n_kv_heads})")


def gpt_oss_style_config(vocab_size: int, **overrides) -> TransformerConfig:
    """Convenience preset bundling the gpt-oss-style architectural choices.

    Grouped-query attention, RoPE, alternating full/sliding-window attention,
    learned attention sinks, and a SwiGLU feedforward. Any field can be
    overridden, e.g. `gpt_oss_style_config(vocab_size=100, n_heads=8)`.
    """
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
    """Hyperparameters for the training loop.

    Attributes:
        batch_size: number of sequences per batch.
        lr: peak learning rate.
        weight_decay: AdamW weight decay coefficient.
        max_steps: total number of optimizer steps to run.
        warmup_steps: number of linear warmup steps before decay.
        grad_clip: max gradient norm for clipping (0 disables clipping).
        eval_interval: run validation every N steps.
        eval_iters: number of batches to average over during evaluation.
        device: torch device string, e.g. "cpu" or "cuda".
        seed: RNG seed for reproducibility.
    """

    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int = 2000
    warmup_steps: int = 100
    grad_clip: float = 1.0
    eval_interval: int = 200
    eval_iters: int = 50
    device: str = "cpu"
    seed: int = 0

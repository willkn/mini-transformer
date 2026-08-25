# mini-transformer

A decoder-only transformer language model implemented from scratch in
PyTorch, small enough to train on a laptop GPU. This project started off as an implementation of the GPT2 architecture 
but was eventually migrated to a GPT-OSS style architecture through the addition of
RoPE (ROtary Positional Encodings), GQA (Grouped Query Attention), sliding window attention and attention sinks.    

## Architectures

| | `vanilla` (default) | `gpt_oss` |
|---|---|---|
| Positional info | Learned absolute embedding | RoPE |
| Attention heads | Multi-head | Grouped-query attention |
| Attention span | Full causal, every layer | Alternates full / sliding-window |
| Attention sinks | — | Learned per-head sink logit |
| Feedforward | GELU MLP | SwiGLU |
| Normalization | RMSNorm | RMSNorm |

Both share the same block/model scaffolding; switching is a config change:

```python
from mini_transformer.config import TransformerConfig, gpt_oss_style_config
from mini_transformer.model import TransformerLM

model = TransformerLM(TransformerConfig(vocab_size=1000))       # vanilla
model = TransformerLM(gpt_oss_style_config(vocab_size=1000))    # gpt-oss style
```

Also implemented: incremental decoding via a KV cache (`generate(..., use_cache=True)`).

## Setup

```bash
uv sync
```

## Training

```bash
uv run python -m mini_transformer.train --data path/to/corpus.txt --max_minutes 20
```

Run `--help` for the full list of flags. Saves a checkpoint and the
tokenizer vocabulary to `--out` on completion.

## Sampling

```bash
uv run python -m mini_transformer.sample \
  --checkpoint checkpoints/model.pt \
  --prompt "ROMEO:" \
  --temperature 0.8 --top_k 40
```

## Project layout

```
src/mini_transformer/
  config.py       TransformerConfig / TrainConfig, gpt_oss_style_config() preset
  tokenizer.py    CharTokenizer — encode/decode + vocab persistence
  data.py         SequenceDataset, load_text_dataset, get_batch
  embeddings.py   TokenEmbedding, learned PositionalEncoding
  rope.py         Rotary positional embeddings (gpt-oss path)
  norm.py         RMSNorm
  attention.py    MultiHeadAttention, GptOssAttention, get_attention() factory
  feedforward.py  FeedForward (GELU MLP), SwiGLU, get_feedforward() factory
  block.py        TransformerBlock — pre-norm residual wiring
  cache.py        KVCache — incremental-decoding key/value cache
  model.py        TransformerLM — embed -> N blocks -> norm -> LM head
  generate.py     Autoregressive sampling (temperature, top-k, KV cache)
  train.py        Training loop — AdamW, warmup, checkpointing
  sample.py       CLI for loading a checkpoint and generating text
tests/            pytest suite, one file per module
```

## Testing

```bash
uv run pytest -v
```

## Roadmap

- Mixture-of-experts feedforward
- YaRN-style RoPE scaling for context extension
- Mixed precision, gradient accumulation/checkpointing
- A real BPE tokenizer in place of the current char-level one

## Related

A companion repo, `triton-basics`, has hand-written Triton kernels
(elementwise ops through a fused RMSNorm kernel), checked against
[LinkedIn's Liger-Kernel](https://github.com/linkedin/Liger-Kernel).

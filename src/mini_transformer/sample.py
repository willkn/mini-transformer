"""Sample text from a trained checkpoint.

Run with: `uv run python -m mini_transformer.sample --checkpoint checkpoints/tinyshakespeare.pt --prompt "ROMEO:"`
"""

from __future__ import annotations

import argparse

import torch

from mini_transformer.generate import generate
from mini_transformer.model import TransformerLM
from mini_transformer.tokenizer import CharTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample from a trained mini transformer LM.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a .pt checkpoint from train.py.")
    parser.add_argument("--prompt", type=str, default="\n", help="Text to condition generation on.")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = checkpoint["config"]

    model = TransformerLM(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(args.device)
    model.eval()

    tokenizer = CharTokenizer.load(args.checkpoint + ".vocab.json")

    prompt_ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=args.device)

    output_ids = generate(
        model,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    print(tokenizer.decode(output_ids[0].tolist()))


if __name__ == "__main__":
    main()

"""Training loop entry point.

Run with: `uv run python -m mini_transformer.train --data path/to/corpus.txt`
"""

from __future__ import annotations

import argparse
import time

import torch
from tqdm import tqdm

from mini_transformer.config import TrainConfig, TransformerConfig
from mini_transformer.data import SequenceDataset, get_batch, load_text_dataset
from mini_transformer.model import TransformerLM


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the training script.

    Returns:
        Parsed arguments, including at least: data path, block_size,
        and overrides for the fields in `TransformerConfig`/`TrainConfig`.
    """
    parser = argparse.ArgumentParser(description="Train a mini transformer LM.")
    parser.add_argument("--data", type=str, required=True, help="Path to a plain-text corpus.")
    parser.add_argument("--out", type=str, default="checkpoint.pt", help="Path to save the checkpoint.")
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--val_fraction", type=float, default=0.1)

    # TransformerConfig overrides
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)

    # TrainConfig overrides
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--eval_iters", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max_minutes",
        type=float,
        default=None,
        help="Stop training after this many minutes, even if max_steps hasn't been reached.",
    )

    return parser.parse_args()


@torch.no_grad()
def estimate_loss(
    model: TransformerLM,
    train_data: SequenceDataset,
    val_data: SequenceDataset,
    train_cfg: TrainConfig,
) -> dict[str, float]:
    """Estimate average train/val loss over a few batches.

    Args:
        model: the model being trained.
        train_data: training split.
        val_data: validation split.
        train_cfg: training configuration (uses eval_iters, batch_size, device).

    Returns:
        Dict with keys "train" and "val" mapping to average loss.
    """
    model.eval()
    out = {}
    for split_name, dataset in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(train_cfg.eval_iters)
        for i in range(train_cfg.eval_iters):
            x, y = get_batch(dataset, train_cfg.batch_size, device=train_cfg.device)
            _, loss = model(x, targets=y)
            losses[i] = loss.item()
        out[split_name] = losses.mean().item()
    model.train()
    return out


def train(
    model: TransformerLM,
    train_data: SequenceDataset,
    val_data: SequenceDataset,
    train_cfg: TrainConfig,
    max_minutes: float | None = None,
) -> None:
    """Run the full training loop: optimizer setup, LR schedule, and steps.

    Args:
        model: model to train (modified in place).
        train_data: training split.
        val_data: validation split.
        train_cfg: training configuration.
        max_minutes: if set, stop early once this many minutes have elapsed,
            even if `train_cfg.max_steps` hasn't been reached yet.

    Side effects:
        Logs periodic train/val loss (via `estimate_loss`) and should
        checkpoint the model to disk at the end of training.
    """
    torch.manual_seed(train_cfg.seed)
    model.to(train_cfg.device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )

    start_time = time.monotonic()
    pbar = tqdm(range(train_cfg.max_steps), desc="training", unit="step")
    for step in pbar:
        elapsed_minutes = (time.monotonic() - start_time) / 60
        if max_minutes is not None and elapsed_minutes >= max_minutes:
            tqdm.write(f"reached max_minutes={max_minutes}, stopping at step {step}")
            break

        # Linear warmup, then hold at the peak learning rate.
        lr = train_cfg.lr * min(1.0, (step + 1) / max(1, train_cfg.warmup_steps))
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, train_cfg.batch_size, device=train_cfg.device)
        _, loss = model(x, targets=y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

        pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps - 1:
            losses = estimate_loss(model, train_data, val_data, train_cfg)
            tqdm.write(
                f"step {step:5d} | lr {lr:.2e} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f}"
            )


def main() -> None:
    """CLI entry point: parse args, build model/data, run training."""
    args = parse_args()
    torch.manual_seed(args.seed)

    train_data, val_data, tokenizer = load_text_dataset(
        args.data, block_size=args.block_size, val_fraction=args.val_fraction
    )

    model_config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=args.block_size,
        dropout=args.dropout,
    )
    model = TransformerLM(model_config)
    print(f"model has {model.num_parameters():,} trainable parameters")

    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        device=args.device,
        seed=args.seed,
    )

    train(model, train_data, val_data, train_cfg, max_minutes=args.max_minutes)

    torch.save({"model_state_dict": model.state_dict(), "config": model_config}, args.out)
    tokenizer.save(args.out + ".vocab.json")
    print(f"saved checkpoint to {args.out} (vocab to {args.out}.vocab.json)")


if __name__ == "__main__":
    main()

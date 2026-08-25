"""Dataset and batching utilities for next-token-prediction training."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from mini_transformer.tokenizer import CharTokenizer


class SequenceDataset(Dataset):
    """Wraps a token id sequence, yielding fixed-length (input, target) windows."""

    def __init__(self, token_ids: list[int], block_size: int):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.token_ids) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """`y` is `x` shifted by one position (next-token targets)."""
        x = self.token_ids[idx : idx + self.block_size]
        y = self.token_ids[idx + 1 : idx + 1 + self.block_size]
        return x, y


def load_text_dataset(
    path: str, block_size: int, val_fraction: float = 0.1
) -> tuple[SequenceDataset, SequenceDataset, CharTokenizer]:
    """Read a text file, build a tokenizer, and split into train/val datasets."""
    with open(path, encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    token_ids = tokenizer.encode(text)

    split_idx = int(len(token_ids) * (1 - val_fraction))
    train_dataset = SequenceDataset(token_ids[:split_idx], block_size)
    val_dataset = SequenceDataset(token_ids[split_idx:], block_size)

    return train_dataset, val_dataset, tokenizer


def get_batch(
    dataset: SequenceDataset, batch_size: int, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (x, y) pairs from `dataset`."""
    indices = torch.randint(0, len(dataset), (batch_size,))
    xs, ys = zip(*(dataset[i] for i in indices))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)

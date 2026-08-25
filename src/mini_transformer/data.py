"""Dataset and batching utilities for next-token-prediction training."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from mini_transformer.tokenizer import CharTokenizer


class SequenceDataset(Dataset):
    """Wraps a token id sequence, yielding fixed-length (input, target) windows."""

    def __init__(self, token_ids: list[int], block_size: int):
        """Store the token stream and window size.

        Args:
            token_ids: the full corpus encoded as token ids.
            block_size: length of each training sequence (context length).
        """
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        """Number of (input, target) windows available."""
        return len(self.token_ids) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one training example.

        Args:
            idx: window start index.

        Returns:
            Tuple of (x, y), each an integer tensor of shape (block_size,),
            where y is x shifted by one position (next-token targets).
        """
        x = self.token_ids[idx : idx + self.block_size]
        y = self.token_ids[idx + 1 : idx + 1 + self.block_size]
        return x, y


def load_text_dataset(
    path: str, block_size: int, val_fraction: float = 0.1
) -> tuple[SequenceDataset, SequenceDataset, CharTokenizer]:
    """Read a text file, build a tokenizer, and split into train/val datasets.

    Args:
        path: path to a plain-text file.
        block_size: sequence length for each training example.
        val_fraction: fraction of the corpus (by token count) held out for
            validation, taken from the end of the stream.

    Returns:
        Tuple of (train_dataset, val_dataset, tokenizer).
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    token_ids = tokenizer.encode(text)

    split_idx = int(len(token_ids) * (1 - val_fraction))
    train_ids = token_ids[:split_idx]
    val_ids = token_ids[split_idx:]

    train_dataset = SequenceDataset(train_ids, block_size)
    val_dataset = SequenceDataset(val_ids, block_size)

    return train_dataset, val_dataset, tokenizer


def get_batch(
    dataset: SequenceDataset, batch_size: int, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (x, y) pairs from `dataset`.

    Args:
        dataset: a `SequenceDataset` to sample from.
        batch_size: number of examples to sample.
        device: device to move the resulting tensors to.

    Returns:
        Tuple of (x, y), each of shape (batch_size, block_size).
    """
    indices = torch.randint(0, len(dataset), (batch_size,))
    xs, ys = zip(*(dataset[i] for i in indices))
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    return x, y

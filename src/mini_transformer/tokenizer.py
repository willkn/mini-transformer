"""Minimal character-level tokenizer.

Good enough to train a small laptop-scale model on any plain-text corpus
without needing an external tokenizer library.
"""

from __future__ import annotations

import json


class CharTokenizer:
    """Bijective mapping between characters and integer ids."""

    def __init__(self, text: str):
        """Build the vocabulary from the unique characters in `text`.

        Args:
            text: corpus used to derive the vocabulary. Every character that
                appears here becomes one token; `encode` on unseen characters
                should raise.
        """
        self.vocab = sorted(set(text))
        self.char_to_id = {ch: i for i, ch in enumerate(self.vocab)}
        self.id_to_char = {i: ch for i, ch in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        """Number of distinct tokens in the vocabulary."""
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        """Convert a string to a list of token ids.

        Args:
            text: input string.

        Returns:
            List of integer token ids, one per character.
        """
        return [self.char_to_id[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        """Convert a list of token ids back to a string.

        Args:
            ids: list of integer token ids.

        Returns:
            The decoded string.
        """
        return "".join(self.id_to_char[i] for i in ids)

    def save(self, path: str) -> None:
        """Persist the vocabulary to disk (e.g. as JSON).

        Args:
            path: file path to write to.
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        """Load a previously saved vocabulary.

        Args:
            path: file path to read from.

        Returns:
            A `CharTokenizer` instance with the loaded vocabulary.
        """
        with open(path, encoding="utf-8") as f:
            vocab = json.load(f)
        tokenizer = cls("")
        tokenizer.vocab = vocab
        tokenizer.char_to_id = {ch: i for i, ch in enumerate(vocab)}
        tokenizer.id_to_char = {i: ch for i, ch in enumerate(vocab)}
        return tokenizer

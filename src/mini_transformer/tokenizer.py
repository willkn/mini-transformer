"""Minimal character-level tokenizer."""

from __future__ import annotations

import json


class CharTokenizer:
    """Bijective mapping between characters and integer ids."""

    def __init__(self, text: str):
        self.vocab = sorted(set(text))
        self.char_to_id = {ch: i for i, ch in enumerate(self.vocab)}
        self.id_to_char = {i: ch for i, ch in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        return [self.char_to_id[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_char[i] for i in ids)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            vocab = json.load(f)
        tokenizer = cls("")
        tokenizer.vocab = vocab
        tokenizer.char_to_id = {ch: i for i, ch in enumerate(vocab)}
        tokenizer.id_to_char = {i: ch for i, ch in enumerate(vocab)}
        return tokenizer

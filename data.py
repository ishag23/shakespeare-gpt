"""Data utilities: character tokenizer, train/val split, batch sampling."""
from __future__ import annotations

import torch


class CharTokenizer:
    """Maps each unique character to an integer id and back."""

    def __init__(self, text: str):
        if not text:
            raise ValueError("cannot build a tokenizer from empty text")
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        try:
            return [self.stoi[c] for c in s]
        except KeyError as e:
            raise ValueError(f"character {e.args[0]!r} not in vocabulary") from None

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


def split_data(data: torch.Tensor, train_frac: float = 0.9):
    """First 90% train, last 10% validation (no shuffling: it is a text stream)."""
    n = int(train_frac * len(data))
    return data[:n], data[n:]


def get_batch(data: torch.Tensor, batch_size: int, block_size: int,
              device: str | torch.device = "cpu", generator: torch.Generator | None = None):
    """Sample `batch_size` random windows. y is x shifted left by one token."""
    if len(data) <= block_size:
        raise ValueError(f"data length {len(data)} must exceed block_size {block_size}")
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

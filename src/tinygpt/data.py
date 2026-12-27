"""Text loading, deterministic splitting, and PyTorch DataLoader helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader, Dataset


def load_text(path: str | Path) -> str:
    """Read UTF-8 text and normalize Windows/legacy line endings to ``\\n``."""
    raw = Path(path).read_text(encoding="utf-8")
    return raw.replace("\r\n", "\n").replace("\r", "\n")


def split_text(text: str, train_ratio: float = 0.9) -> tuple[str, str]:
    """Split text contiguously into train and validation partitions.

    A contiguous split keeps sequential context intact and matches standard
    language-modeling evaluation (fitting tokenizers only on ``train_text``
    avoids leaking validation vocabulary/merges into training).
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}.")
    if len(text) < 2:
        raise ValueError("Text must contain at least 2 characters to split.")

    split_idx = int(len(text) * train_ratio)
    if split_idx <= 0 or split_idx >= len(text):
        raise ValueError(
            f"Split index {split_idx} produces an empty partition for len(text)={len(text)}."
        )
    return text[:split_idx], text[split_idx:]


class LanguageModelDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding-window next-token prediction dataset.

    For each starting index ``idx``, returns ``(x, y)`` of shape ``(block_size,)``
    where ``y`` is ``x`` shifted right by one token.
    """

    def __init__(self, tokens: torch.Tensor | Sequence[int], block_size: int) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}.")
        token_tensor = (
            tokens.to(dtype=torch.long)
            if isinstance(tokens, torch.Tensor)
            else torch.tensor(list(tokens), dtype=torch.long)
        )
        if token_tensor.ndim != 1:
            raise ValueError(f"tokens must be 1D, got shape {tuple(token_tensor.shape)}.")
        if len(token_tensor) <= block_size:
            raise ValueError(
                f"Need len(tokens) > block_size ({block_size}), got {len(token_tensor)}."
            )
        self.tokens = token_tensor
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tokens[idx : idx + self.block_size]
        y = self.tokens[idx + 1 : idx + self.block_size + 1]
        return x, y


def create_dataloaders(
    train_ids: torch.Tensor | Sequence[int],
    val_ids: torch.Tensor | Sequence[int],
    block_size: int,
    batch_size: int,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader[tuple[torch.Tensor, torch.Tensor]], DataLoader[tuple[torch.Tensor, torch.Tensor]]]:
    """Create reproducible train and validation DataLoaders.

    Training uses ``drop_last=True`` with a seeded generator so every batch has
    identical shape and runs are repeatable. Validation keeps ``drop_last=False``
    and ``shuffle=False`` so small validation splits are never silently empty.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    train_dataset = LanguageModelDataset(train_ids, block_size=block_size)
    val_dataset = LanguageModelDataset(val_ids, block_size=block_size)

    if len(train_dataset) < batch_size:
        raise ValueError(
            f"Training dataset ({len(train_dataset)} samples) is smaller than batch_size ({batch_size})."
        )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader

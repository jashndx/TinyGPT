"""Unit tests for text loading, splitting, dataset shifting, and DataLoaders."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tinygpt.data import LanguageModelDataset, create_dataloaders, load_text, split_text


def test_load_text_normalizes_line_endings(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_bytes(b"line1\r\nline2\rline3\n")
    assert load_text(sample) == "line1\nline2\nline3\n"


def test_split_text_contiguous_and_exact() -> None:
    text = "abcdefghij"
    train, val = split_text(text, train_ratio=0.8)
    assert train == "abcdefgh"
    assert val == "ij"
    assert train + val == text


@pytest.mark.parametrize("bad_ratio", [0.0, 1.0, -0.5, 1.5])
def test_split_text_rejects_invalid_ratio(bad_ratio: float) -> None:
    with pytest.raises(ValueError, match="train_ratio"):
        split_text("hello world", train_ratio=bad_ratio)


def test_split_text_rejects_too_short_input() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        split_text("a", train_ratio=0.9)


def test_dataset_shift_and_dtype() -> None:
    tokens = list(range(20))
    ds = LanguageModelDataset(tokens, block_size=4)
    assert len(ds) == 16
    x, y = ds[0]
    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert torch.equal(x, torch.tensor([0, 1, 2, 3]))
    assert torch.equal(y, torch.tensor([1, 2, 3, 4]))
    assert torch.equal(x[1:], y[:-1])


def test_dataset_rejects_short_sequence() -> None:
    with pytest.raises(ValueError, match="len\\(tokens\\) > block_size"):
        LanguageModelDataset([1, 2, 3, 4], block_size=4)


def test_dataset_rejects_2d_tokens() -> None:
    with pytest.raises(ValueError, match="1D"):
        LanguageModelDataset(torch.zeros((2, 10), dtype=torch.long), block_size=4)


def test_create_dataloaders_reproducible() -> None:
    train_ids = list(range(100))
    val_ids = list(range(20))
    tr1, va1 = create_dataloaders(train_ids, val_ids, block_size=8, batch_size=4, seed=7)
    tr2, _ = create_dataloaders(train_ids, val_ids, block_size=8, batch_size=4, seed=7)

    xb1, yb1 = next(iter(tr1))
    xb2, yb2 = next(iter(tr2))
    assert xb1.shape == (4, 8)
    assert yb1.shape == (4, 8)
    assert torch.equal(xb1, xb2)
    assert torch.equal(yb1, yb2)
    assert torch.equal(xb1[:, 1:], yb1[:, :-1])

    val_batches = list(va1)
    assert sum(batch[0].shape[0] for batch in val_batches) == len(val_ids) - 8


def test_create_dataloaders_rejects_undersized_train_set() -> None:
    with pytest.raises(ValueError, match="smaller than batch_size"):
        create_dataloaders(list(range(10)), list(range(10)), block_size=8, batch_size=4)

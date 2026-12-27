"""Unit and smoke tests for training math and end-to-end artifact generation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from tinygpt.tokenizer import load_tokenizer
from tinygpt.train import TrainConfig, compute_bpc, run_training


def test_compute_bpc_math() -> None:
    # For char-level (1 token == 1 char), loss = ln(2) means exactly 1.0 BPC.
    assert math.isclose(compute_bpc(math.log(2.0), num_tokens=100, num_chars=100), 1.0)
    # If BPE halves token count, BPC scales by 0.5 for the same loss/token.
    assert math.isclose(compute_bpc(2.0 * math.log(2.0), num_tokens=50, num_chars=100), 1.0)


def test_compute_bpc_rejects_invalid_counts() -> None:
    with pytest.raises(ValueError, match="num_tokens"):
        compute_bpc(1.5, num_tokens=0, num_chars=100)
    with pytest.raises(ValueError, match="num_chars"):
        compute_bpc(1.5, num_tokens=50, num_chars=0)


@pytest.mark.parametrize("tokenizer_type", ["char", "bpe"])
def test_end_to_end_smoke_run(tmp_path: Path, tokenizer_type: str) -> None:
    corpus_path = tmp_path / "tiny.txt"
    corpus_path.write_text("ROMEO: Hello fair Juliet, speak again.\n" * 40, encoding="utf-8")
    out_dir = tmp_path / f"run_{tokenizer_type}"

    cfg = TrainConfig(
        data_path=str(corpus_path),
        output_dir=str(out_dir),
        tokenizer_type=tokenizer_type,
        bpe_vocab_size=270,
        n_embd=16,
        n_heads=2,
        n_layers=1,
        block_size=8,
        dropout=0.0,
        batch_size=4,
        max_iters=4,
        eval_interval=2,
        eval_iters=2,
        lr=1e-3,
        device="cpu",
        save_plot=True,
    )
    metrics = run_training(cfg)

    assert (out_dir / "tokenizer.json").exists()
    assert (out_dir / "checkpoint.pt").exists()
    assert (out_dir / "best_checkpoint.pt").exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "loss_curve.png").exists()

    tok = load_tokenizer(out_dir / "tokenizer.json")
    ckpt = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ckpt["tokenizer_type"] == tokenizer_type
    assert ckpt["tokenizer_type"] == tok.tokenizer_type
    assert ckpt["config"]["vocab_size"] == tok.vocab_size
    assert ckpt["tokenizer_vocab_size"] == tok.vocab_size
    assert math.isfinite(metrics["final_val_loss"])
    assert math.isfinite(metrics["final_val_bpc"])

    saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["num_parameters"] == metrics["num_parameters"]
    assert saved_metrics["history"]["step"] == [0, 2, 4]

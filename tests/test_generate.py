"""Unit and integration tests for sampling and checkpoint/tokenizer guards."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tinygpt.generate import (
    generate_text,
    generate_tokens,
    load_checkpoint_and_tokenizer,
)
from tinygpt.model import GPTConfig, GPTLanguageModel
from tinygpt.train import TrainConfig, run_training


def _tiny_model(vocab_size: int = 20, block_size: int = 8) -> GPTLanguageModel:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=vocab_size, n_embd=16, n_heads=2, n_layers=1, block_size=block_size, dropout=0.0)
    model = GPTLanguageModel(cfg)
    model.eval()
    return model


def test_generate_tokens_shape_and_range() -> None:
    model = _tiny_model(vocab_size=20, block_size=8)
    idx = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = generate_tokens(model, idx, max_new_tokens=5, temperature=0.8, top_k=5)
    assert out.shape == (1, 8)
    assert torch.equal(out[:, :3], idx)
    assert int(out.min().item()) >= 0
    assert int(out.max().item()) < 20


def test_generate_crops_prompt_longer_than_block_size() -> None:
    model = _tiny_model(vocab_size=16, block_size=6)
    long_prompt = torch.randint(0, 16, (1, 12))
    out = generate_tokens(model, long_prompt, max_new_tokens=4, temperature=1.0, top_k=32)
    assert out.shape == (1, 16)


def test_greedy_decoding_is_deterministic_argmax() -> None:
    model = _tiny_model(vocab_size=16, block_size=8)
    prompt = torch.tensor([[0, 1, 2]], dtype=torch.long)
    with torch.no_grad():
        logits, _ = model(prompt)
        expected_first = int(torch.argmax(logits[0, -1]).item())

    out1 = generate_tokens(model, prompt, max_new_tokens=4, temperature=0.0)
    out2 = generate_tokens(model, prompt, max_new_tokens=4, temperature=0.0)
    assert int(out1[0, 3].item()) == expected_first
    assert torch.equal(out1, out2)


def test_seeded_sampling_is_reproducible() -> None:
    model = _tiny_model(vocab_size=20, block_size=8)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    torch.manual_seed(99)
    out1 = generate_tokens(model, prompt, max_new_tokens=6, temperature=0.9, top_k=5)
    torch.manual_seed(99)
    out2 = generate_tokens(model, prompt, max_new_tokens=6, temperature=0.9, top_k=5)
    assert torch.equal(out1, out2)


def test_generate_invalid_arguments_raise() -> None:
    model = _tiny_model()
    prompt = torch.tensor([[1, 2]], dtype=torch.long)
    with pytest.raises(ValueError, match="temperature"):
        generate_tokens(model, prompt, max_new_tokens=2, temperature=-0.1)
    with pytest.raises(ValueError, match="top_k"):
        generate_tokens(model, prompt, max_new_tokens=2, top_k=0)
    with pytest.raises(ValueError, match="max_new_tokens"):
        generate_tokens(model, prompt, max_new_tokens=-1)
    with pytest.raises(ValueError, match="T >= 1"):
        generate_tokens(model, torch.empty((1, 0), dtype=torch.long), max_new_tokens=2)


def test_checkpoint_tokenizer_mismatch_raises(tmp_path: Path) -> None:
    corpus_path = tmp_path / "tiny.txt"
    corpus_path.write_text("First Citizen: Speak, speak.\n" * 30, encoding="utf-8")

    char_dir = tmp_path / "char_run"
    bpe_dir = tmp_path / "bpe_run"
    for out_dir, tok_type in ((char_dir, "char"), (bpe_dir, "bpe")):
        run_training(
            TrainConfig(
                data_path=str(corpus_path),
                output_dir=str(out_dir),
                tokenizer_type=tok_type,
                bpe_vocab_size=265,
                n_embd=16,
                n_heads=2,
                n_layers=1,
                block_size=8,
                dropout=0.0,
                batch_size=4,
                max_iters=2,
                eval_interval=2,
                eval_iters=1,
                device="cpu",
                save_plot=False,
            )
        )

    with pytest.raises(ValueError, match="Tokenizer type mismatch"):
        load_checkpoint_and_tokenizer(char_dir / "checkpoint.pt", bpe_dir / "tokenizer.json")
    with pytest.raises(ValueError, match="Tokenizer type mismatch"):
        load_checkpoint_and_tokenizer(bpe_dir / "checkpoint.pt", char_dir / "tokenizer.json")

    sample = generate_text(char_dir / "checkpoint.pt", prompt="First", max_new_tokens=10, device="cpu")
    assert sample.startswith("First")
    # Each generated token emits at least 1 character (and "<UNK>" emits 5 chars).
    assert len(sample) >= len("First") + 10

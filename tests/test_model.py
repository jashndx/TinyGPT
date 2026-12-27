"""Unit tests for GPTConfig and GPTLanguageModel."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tinygpt.model import GPTConfig, GPTLanguageModel


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible"):
        GPTConfig(vocab_size=32, n_embd=30, n_heads=4)
    with pytest.raises(ValueError, match="dropout"):
        GPTConfig(vocab_size=32, dropout=1.0)
    with pytest.raises(ValueError, match="block_size"):
        GPTConfig(vocab_size=32, block_size=0)


def test_default_parameter_count_matches_original_notebook() -> None:
    cfg = GPTConfig(vocab_size=512, n_embd=128, n_heads=4, n_layers=4, block_size=128)
    model = GPTLanguageModel(cfg)
    assert model.num_parameters() == 939_776


def test_forward_shapes_and_loss_parity() -> None:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=32, n_embd=32, n_heads=4, n_layers=2, block_size=16, dropout=0.0)
    model = GPTLanguageModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (3, 10))
    targets = torch.randint(0, cfg.vocab_size, (3, 10))

    logits_no_loss, loss_none = model(idx)
    assert logits_no_loss.shape == (3, 10, 32)
    assert loss_none is None

    logits, loss = model(idx, targets)
    assert loss is not None
    manual = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    assert torch.allclose(loss, manual)


def test_sequence_length_exceeding_block_size_raises() -> None:
    cfg = GPTConfig(vocab_size=16, n_embd=16, n_heads=2, n_layers=1, block_size=8)
    model = GPTLanguageModel(cfg)
    with pytest.raises(ValueError, match="valid range"):
        model(torch.zeros((1, 9), dtype=torch.long))


def test_causal_mask_prevents_future_leakage() -> None:
    torch.manual_seed(42)
    cfg = GPTConfig(vocab_size=24, n_embd=32, n_heads=4, n_layers=2, block_size=12, dropout=0.0)
    model = GPTLanguageModel(cfg)
    model.eval()

    idx = torch.randint(0, cfg.vocab_size, (2, 12))
    idx_perturbed = idx.clone()
    cutoff = 5
    # Change all tokens strictly after position `cutoff`.
    idx_perturbed[:, cutoff + 1 :] = (idx_perturbed[:, cutoff + 1 :] + 7) % cfg.vocab_size

    with torch.no_grad():
        logits_orig, _ = model(idx)
        logits_pert, _ = model(idx_perturbed)

    # Past and present logits (0..cutoff inclusive) must be unaffected.
    assert torch.allclose(logits_orig[:, : cutoff + 1, :], logits_pert[:, : cutoff + 1, :], atol=1e-6)
    # Sanity check: future logits should actually differ.
    assert not torch.allclose(logits_orig[:, cutoff + 1 :, :], logits_pert[:, cutoff + 1 :, :])


def test_all_parameters_receive_finite_gradients() -> None:
    torch.manual_seed(1)
    cfg = GPTConfig(vocab_size=20, n_embd=16, n_heads=2, n_layers=2, block_size=8, dropout=0.1)
    model = GPTLanguageModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))

    _, loss = model(idx, targets)
    assert loss is not None
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_tril_mask_not_persisted_in_state_dict() -> None:
    cfg = GPTConfig(vocab_size=16, n_embd=16, n_heads=2, n_layers=1, block_size=8)
    model = GPTLanguageModel(cfg)
    assert all("tril" not in key for key in model.state_dict().keys())


def test_weight_tying_shares_storage() -> None:
    untied = GPTLanguageModel(GPTConfig(vocab_size=64, n_embd=32, n_heads=4, n_layers=1, block_size=8, tie_weights=False))
    tied = GPTLanguageModel(GPTConfig(vocab_size=64, n_embd=32, n_heads=4, n_layers=1, block_size=8, tie_weights=True))
    assert tied.lm_head.weight.data_ptr() == tied.embedding.token_embedding.weight.data_ptr()
    assert tied.num_parameters() < untied.num_parameters()


def test_tiny_batch_overfit_sanity() -> None:
    torch.manual_seed(123)
    cfg = GPTConfig(vocab_size=16, n_embd=32, n_heads=4, n_layers=2, block_size=8, dropout=0.0)
    model = GPTLanguageModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x = torch.randint(0, cfg.vocab_size, (4, 8))
    y = torch.roll(x, shifts=-1, dims=1)

    initial_loss = None
    final_loss = None
    for step in range(150):
        _, loss = model(x, y)
        assert loss is not None
        if step == 0:
            initial_loss = loss.item()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss * 0.1
    assert final_loss < 0.2

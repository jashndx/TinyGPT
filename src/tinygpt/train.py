"""Config-driven training pipeline for TinyGPT with BPC evaluation.

Supports both CharacterTokenizer and BPETokenizer on CPU or CUDA (e.g. Kaggle
free-tier GPU). Every run directory saves:
  - tokenizer.json   (with explicit tokenizer_type metadata)
  - checkpoint.pt    (final weights + config + tokenizer_type + vocab_size)
  - metrics.json     (loss in nats/token, BPC, throughput, full config)
  - loss_curve.png   (loss and BPC curves over training steps)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Safe non-interactive backend for servers/Kaggle.
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from tinygpt.data import create_dataloaders, load_text, split_text
from tinygpt.model import GPTConfig, GPTLanguageModel
from tinygpt.tokenizer import BPETokenizer, CharacterTokenizer, Tokenizer


@dataclass(frozen=True)
class TrainConfig:
    """Complete reproducible configuration for a TinyGPT training run."""

    data_path: str = "dataset/input.txt"
    output_dir: str = "runs/bpe_default"
    tokenizer_type: str = "bpe"  # "char" or "bpe"
    bpe_vocab_size: int = 512
    train_ratio: float = 0.9
    n_embd: int = 128
    n_heads: int = 4
    n_layers: int = 4
    block_size: int = 128
    dropout: float = 0.1
    ffn_multiplier: int = 4
    tie_weights: bool = False
    batch_size: int = 16
    max_iters: int = 1000
    eval_interval: int = 100
    eval_iters: int = 20
    lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"  # "auto", "cpu", or "cuda"
    save_plot: bool = True

    def __post_init__(self) -> None:
        if self.tokenizer_type not in {"char", "bpe"}:
            raise ValueError(
                f"tokenizer_type must be 'char' or 'bpe', got {self.tokenizer_type!r}."
            )
        if self.max_iters < 1:
            raise ValueError(f"max_iters must be >= 1, got {self.max_iters}.")
        if self.eval_interval < 1:
            raise ValueError(f"eval_interval must be >= 1, got {self.eval_interval}.")
        if self.eval_iters < 1:
            raise ValueError(f"eval_iters must be >= 1, got {self.eval_iters}.")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}.")
        if self.grad_clip <= 0:
            raise ValueError(f"grad_clip must be > 0, got {self.grad_clip}.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {self.device!r}.")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    """Resolve 'auto' to CUDA when available, otherwise CPU."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available.")
    return torch.device(requested)


def compute_bpc(loss_nats: float, num_tokens: int, num_chars: int) -> float:
    """Convert average cross-entropy loss (nats/token) into bits-per-character.

    Comparing Char and BPE models by raw loss-per-token is invalid because a
    single BPE token covers more characters. Multiplying bits/token by
    (tokens / chars) puts both tokenizers on the same character-level scale.
    """
    if num_tokens < 1:
        raise ValueError(f"num_tokens must be >= 1, got {num_tokens}.")
    if num_chars < 1:
        raise ValueError(f"num_chars must be >= 1, got {num_chars}.")
    bits_per_token = loss_nats / math.log(2.0)
    return bits_per_token * (num_tokens / num_chars)


def fit_tokenizer(train_text: str, config: TrainConfig) -> Tokenizer:
    """Fit the requested tokenizer strictly on ``train_text`` to avoid val leakage."""
    if config.tokenizer_type == "char":
        return CharacterTokenizer.from_text(train_text)
    tok = BPETokenizer(target_vocab_size=config.bpe_vocab_size)
    tok.train(train_text, verbose=True)
    return tok


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    eval_iters: int,
) -> dict[str, float]:
    """Estimate average train and validation cross-entropy loss (nats/token)."""
    model.eval()
    results: dict[str, float] = {}
    for split, loader in (("train", train_loader), ("val", val_loader)):
        losses = torch.zeros(eval_iters)
        data_iter = iter(loader)
        for k in range(eval_iters):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x, y = next(data_iter)
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            assert loss is not None
            losses[k] = loss.item()
        results[split] = float(losses.mean().item())
    model.train()
    return results


def save_loss_plot(history: dict[str, list[float | int]], output_path: Path, title: str) -> None:
    """Save a two-panel plot of Cross-Entropy Loss and Bits-Per-Character."""
    steps = history["step"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(steps, history["train_loss"], label="Train")
    axes[0].plot(steps, history["val_loss"], label="Val")
    axes[0].set_title(f"{title} — Loss (nats/token)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy (nats/token)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(steps, history["train_bpc"], label="Train")
    axes[1].plot(steps, history["val_bpc"], label="Val")
    axes[1].set_title(f"{title} — Bits per Character (BPC)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("BPC (lower is better)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_training(config: TrainConfig) -> dict[str, Any]:
    """Execute an end-to-end training run and save artifacts to ``output_dir``."""
    set_seed(config.seed)
    device = resolve_device(config.device)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    full_text = load_text(config.data_path)
    train_text, val_text = split_text(full_text, train_ratio=config.train_ratio)

    tokenizer = fit_tokenizer(train_text, config)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    train_loader, val_loader = create_dataloaders(
        train_ids=train_ids,
        val_ids=val_ids,
        block_size=config.block_size,
        batch_size=config.batch_size,
        seed=config.seed,
    )

    model_config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        n_embd=config.n_embd,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        block_size=config.block_size,
        dropout=config.dropout,
        ffn_multiplier=config.ffn_multiplier,
        tie_weights=config.tie_weights,
    )
    model = GPTLanguageModel(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    n_params = model.num_parameters()
    train_tpc = len(train_ids) / len(train_text)
    val_tpc = len(val_ids) / len(val_text)

    print(
        f"Run: {output_dir.name} | device={device} | tok={tokenizer.tokenizer_type} "
        f"(vocab={tokenizer.vocab_size}) | params={n_params:,}"
    )
    print(
        f"Tokens: train={len(train_ids):,} ({train_tpc:.3f} tok/char) | "
        f"val={len(val_ids):,} ({val_tpc:.3f} tok/char)"
    )

    history: dict[str, list[float | int]] = {
        "step": [],
        "train_loss": [],
        "val_loss": [],
        "train_bpc": [],
        "val_bpc": [],
    }
    best_val_loss = float("inf")
    best_step = 0
    best_state_dict: dict[str, torch.Tensor] | None = None

    train_iter = iter(train_loader)
    start_time = time.perf_counter()

    for step in range(config.max_iters):
        if step % config.eval_interval == 0:
            losses = estimate_loss(model, train_loader, val_loader, device, config.eval_iters)
            train_bpc = compute_bpc(losses["train"], len(train_ids), len(train_text))
            val_bpc = compute_bpc(losses["val"], len(val_ids), len(val_text))
            history["step"].append(step)
            history["train_loss"].append(losses["train"])
            history["val_loss"].append(losses["val"])
            history["train_bpc"].append(train_bpc)
            history["val_bpc"].append(val_bpc)
            print(
                f"step {step:5d} | train {losses['train']:.4f} ({train_bpc:.3f} bpc) | "
                f"val {losses['val']:.4f} ({val_bpc:.3f} bpc)"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                best_step = step
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        assert loss is not None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

    elapsed_sec = time.perf_counter() - start_time
    final_losses = estimate_loss(model, train_loader, val_loader, device, config.eval_iters)
    final_train_bpc = compute_bpc(final_losses["train"], len(train_ids), len(train_text))
    final_val_bpc = compute_bpc(final_losses["val"], len(val_ids), len(val_text))

    history["step"].append(config.max_iters)
    history["train_loss"].append(final_losses["train"])
    history["val_loss"].append(final_losses["val"])
    history["train_bpc"].append(final_train_bpc)
    history["val_bpc"].append(final_val_bpc)

    if final_losses["val"] < best_val_loss:
        best_val_loss = final_losses["val"]
        best_step = config.max_iters
        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    checkpoint_payload = {
        "model_state_dict": model.state_dict(),
        "config": model_config.to_dict(),
        "tokenizer_type": tokenizer.tokenizer_type,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "final_train_loss": final_losses["train"],
        "final_val_loss": final_losses["val"],
        "final_train_bpc": final_train_bpc,
        "final_val_bpc": final_val_bpc,
        "best_step": best_step,
        "best_val_loss": best_val_loss,
    }
    torch.save(checkpoint_payload, output_dir / "checkpoint.pt")

    if best_state_dict is not None:
        best_payload = dict(checkpoint_payload)
        best_payload["model_state_dict"] = best_state_dict
        torch.save(best_payload, output_dir / "best_checkpoint.pt")

    tokens_seen = config.max_iters * config.batch_size * config.block_size
    metrics: dict[str, Any] = {
        "train_config": asdict(config),
        "model_config": model_config.to_dict(),
        "device": str(device),
        "torch_version": torch.__version__,
        "num_parameters": n_params,
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "train_tokens_per_char": train_tpc,
        "val_tokens_per_char": val_tpc,
        "tokens_seen": tokens_seen,
        "elapsed_seconds": elapsed_sec,
        "tokens_per_second": tokens_seen / max(elapsed_sec, 1e-9),
        "final_train_loss": final_losses["train"],
        "final_val_loss": final_losses["val"],
        "final_train_bpc": final_train_bpc,
        "final_val_bpc": final_val_bpc,
        "best_step": best_step,
        "best_val_loss": best_val_loss,
        "best_val_bpc": compute_bpc(best_val_loss, len(val_ids), len(val_text)),
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if config.save_plot:
        title = f"{tokenizer.tokenizer_type.upper()} (vocab={tokenizer.vocab_size})"
        save_loss_plot(history, output_dir / "loss_curve.png", title=title)

    print(
        f"Done in {elapsed_sec:.2f}s ({metrics['tokens_per_second']:,.0f} tok/s) | "
        f"final val {final_losses['val']:.4f} ({final_val_bpc:.3f} bpc) | "
        f"best step {best_step} ({metrics['best_val_bpc']:.3f} bpc)"
    )
    return metrics


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train TinyGPT on a text corpus.")
    parser.add_argument("--data-path", default="dataset/input.txt")
    parser.add_argument("--output-dir", default="runs/bpe_default")
    parser.add_argument("--tokenizer", dest="tokenizer_type", choices=("char", "bpe"), default="bpe")
    parser.add_argument("--bpe-vocab-size", type=int, default=512)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--tie-weights", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-iters", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-plot", dest="save_plot", action="store_false")
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()

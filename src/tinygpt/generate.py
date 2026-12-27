"""Text generation and checkpoint loading for TinyGPT.

Enforces strict tokenizer-type and vocab-size matching between every saved
checkpoint and tokenizer file so silent mismatches cannot occur.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from tinygpt.model import GPTConfig, GPTLanguageModel
from tinygpt.tokenizer import Tokenizer, load_tokenizer
from tinygpt.train import resolve_device, set_seed


@torch.no_grad()
def generate_tokens(
    model: GPTLanguageModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    """Autoregressively sample ``max_new_tokens`` continuing prompt ``idx``.

    Args:
        model: Trained ``GPTLanguageModel``.
        idx: Prompt token IDs of shape ``(B, T)``.
        max_new_tokens: Number of new tokens to generate.
        temperature: Softmax temperature (``0.0`` selects greedy argmax).
        top_k: If set, restrict sampling to the ``top_k`` highest-logit tokens.
    """
    if idx.ndim != 2 or idx.shape[1] < 1:
        raise ValueError(f"idx must be 2D (B, T) with T >= 1, got shape {tuple(idx.shape)}.")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}.")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1 or None, got {top_k}.")

    was_training = model.training
    model.eval()
    out = idx

    for _ in range(max_new_tokens):
        idx_cond = out[:, -model.block_size :]
        logits, _ = model(idx_cond)
        last_logits = logits[:, -1, :]

        if temperature == 0.0:
            next_token = torch.argmax(last_logits, dim=-1, keepdim=True)
        else:
            scaled = last_logits / temperature
            if top_k is not None:
                k = min(top_k, scaled.size(-1))
                top_values, _ = torch.topk(scaled, k)
                cutoff = top_values[:, [-1]]
                scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        out = torch.cat((out, next_token), dim=1)

    if was_training:
        model.train()
    return out


def load_checkpoint_and_tokenizer(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> tuple[GPTLanguageModel, Tokenizer, dict[str, Any]]:
    """Load a model checkpoint and tokenizer, failing loudly on any mismatch."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    tok_path = Path(tokenizer_path) if tokenizer_path is not None else ckpt_path.parent / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    tokenizer = load_tokenizer(tok_path)

    ckpt_tok_type = ckpt.get("tokenizer_type")
    ckpt_vocab_size = ckpt.get("tokenizer_vocab_size")
    model_config = GPTConfig.from_dict(ckpt["config"])

    if ckpt_tok_type != tokenizer.tokenizer_type:
        raise ValueError(
            f"Tokenizer type mismatch: checkpoint expects {ckpt_tok_type!r}, "
            f"but {tok_path} is {tokenizer.tokenizer_type!r}."
        )
    if ckpt_vocab_size is not None and ckpt_vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Tokenizer vocab mismatch: checkpoint expects {ckpt_vocab_size}, "
            f"but {tok_path} has {tokenizer.vocab_size}."
        )
    if model_config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Model vocab mismatch: model config expects {model_config.vocab_size}, "
            f"but tokenizer has {tokenizer.vocab_size}."
        )

    model = GPTLanguageModel(model_config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, tokenizer, ckpt


def generate_text(
    checkpoint_path: str | Path,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = 40,
    tokenizer_path: str | Path | None = None,
    device: str = "auto",
    seed: int = 42,
) -> str:
    """High-level helper to load artifacts and return decoded generated text."""
    set_seed(seed)
    resolved_device = resolve_device(device)
    model, tokenizer, _ = load_checkpoint_and_tokenizer(
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        device=resolved_device,
    )
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("Prompt must be non-empty.")

    context = torch.tensor([prompt_ids], dtype=torch.long, device=resolved_device)
    generated = generate_tokens(
        model=model,
        idx=context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return tokenizer.decode(generated[0].tolist())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with a trained TinyGPT model.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint.pt or best_checkpoint.pt")
    parser.add_argument("--tokenizer", default=None, help="Optional path to tokenizer.json")
    parser.add_argument("--prompt", default="ROMEO:", help="Prompt text to continue")
    parser.add_argument("--max-new-tokens", type=int, default=250)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = generate_text(
        checkpoint_path=args.checkpoint,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        tokenizer_path=args.tokenizer,
        device=args.device,
        seed=args.seed,
    )
    print(text)


if __name__ == "__main__":
    main()

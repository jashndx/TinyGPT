"""Decoder-only GPT architecture implemented from scratch in PyTorch.

Mirrors the Pre-LN Transformer design from the archival learning notebooks
(learned token + positional embeddings, causal multi-head self-attention,
ReLU feed-forward network, residual connections, and final LayerNorm), wrapped
with validated configuration and clean buffer management.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class GPTConfig:
    """Hyperparameters defining a TinyGPT model instance."""

    vocab_size: int
    n_embd: int = 128
    n_heads: int = 4
    n_layers: int = 4
    block_size: int = 128
    dropout: float = 0.1
    ffn_multiplier: int = 4
    tie_weights: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}.")
        if self.n_embd < 1:
            raise ValueError(f"n_embd must be >= 1, got {self.n_embd}.")
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {self.n_heads}.")
        if self.n_embd % self.n_heads != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}.")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")
        if self.ffn_multiplier < 1:
            raise ValueError(f"ffn_multiplier must be >= 1, got {self.ffn_multiplier}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GPTConfig:
        return cls(**data)


class InputEmbedding(nn.Module):
    """Sum of learned token embeddings and learned absolute position embeddings."""

    def __init__(self, vocab_size: int, n_embd: int, block_size: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        token_emb = self.token_embedding(idx)
        positions = torch.arange(seq_len, device=idx.device)
        pos_emb = self.position_embedding(positions)
        return token_emb + pos_emb


class Head(nn.Module):
    """Single head of scaled dot-product causal self-attention."""

    def __init__(
        self,
        n_embd: int,
        head_size: int,
        block_size: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        # persistent=False keeps deterministic masks out of saved checkpoints.
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size)),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len, _ = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        scale = k.shape[-1] ** -0.5
        scores = (q @ k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(self.tril[:seq_len, :seq_len] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        return weights @ v


class MultiHeadAttention(nn.Module):
    """Parallel causal self-attention heads followed by output projection."""

    def __init__(
        self,
        n_embd: int,
        n_heads: int,
        block_size: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        head_size = n_embd // n_heads
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout=dropout) for _ in range(n_heads)]
        )
        self.projection = nn.Linear(n_embd, n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        head_outputs = [head(x) for head in self.heads]
        concatenated = torch.cat(head_outputs, dim=-1)
        return self.projection(concatenated)


class FeedForward(nn.Module):
    """Position-wise two-layer MLP with ReLU nonlinearity."""

    def __init__(self, n_embd: int, multiplier: int = 4) -> None:
        super().__init__()
        hidden = n_embd * multiplier
        self.network = nn.Sequential(
            nn.Linear(n_embd, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_embd),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer decoder block with residual connections and dropout."""

    def __init__(
        self,
        n_embd: int,
        n_heads: int,
        block_size: int,
        dropout: float = 0.1,
        ffn_multiplier: int = 4,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attention = MultiHeadAttention(n_embd, n_heads, block_size, dropout=dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, multiplier=ffn_multiplier)
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention_dropout(self.attention(self.ln1(x)))
        x = x + self.ffn_dropout(self.ffn(self.ln2(x)))
        return x


class GPTLanguageModel(nn.Module):
    """Autoregressive decoder-only GPT language model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.block_size = config.block_size

        self.embedding = InputEmbedding(
            vocab_size=config.vocab_size,
            n_embd=config.n_embd,
            block_size=config.block_size,
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    n_embd=config.n_embd,
                    n_heads=config.n_heads,
                    block_size=config.block_size,
                    dropout=config.dropout,
                    ffn_multiplier=config.ffn_multiplier,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)

        if config.tie_weights:
            self.lm_head.weight = self.embedding.token_embedding.weight

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Count unique model parameters (respecting weight tying automatically)."""
        params = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if idx.ndim != 2:
            raise ValueError(f"idx must be 2D (B, T), got shape {tuple(idx.shape)}.")
        batch_size, seq_len = idx.shape
        if seq_len < 1 or seq_len > self.block_size:
            raise ValueError(
                f"Sequence length {seq_len} out of valid range [1, {self.block_size}]."
            )

        x = self.embedding_dropout(self.embedding(idx))
        x = self.blocks(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            if targets.shape != (batch_size, seq_len):
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match idx shape {(batch_size, seq_len)}."
                )
            loss = F.cross_entropy(
                logits.reshape(batch_size * seq_len, self.config.vocab_size),
                targets.reshape(batch_size * seq_len),
            )
        return logits, loss

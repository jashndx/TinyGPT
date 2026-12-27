"""Character-level and byte-level BPE tokenizers with safe persistence.

Every saved tokenizer file records ``tokenizer_type`` ("char" or "bpe") so
training and generation cannot silently mismatch tokenizers.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

PRE_TOKENIZE_PATTERN = re.compile(r"\s+|[^\W\d_]+|\d+|[^\w\s]", flags=re.UNICODE)


def pre_tokenize(text: str) -> list[str]:
    """Split text into whitespace, word, digit, and punctuation chunks."""
    return PRE_TOKENIZE_PATTERN.findall(text)


class CharacterTokenizer:
    """Simple character-level tokenizer with an explicit unknown token."""

    tokenizer_type = "char"

    def __init__(
        self,
        stoi: dict[str, int],
        unk_token: str = "<UNK>",
    ) -> None:
        if unk_token not in stoi:
            raise ValueError(f"Unknown token {unk_token!r} must be present in stoi.")
        ids = set(stoi.values())
        if ids != set(range(len(stoi))):
            raise ValueError("Token IDs in stoi must be contiguous starting at 0.")

        self.stoi = dict(stoi)
        self.itos = {idx: ch for ch, idx in self.stoi.items()}
        self.unk_token = unk_token
        self.unk_id = self.stoi[unk_token]

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @classmethod
    def from_text(cls, text: str, unk_token: str = "<UNK>") -> CharacterTokenizer:
        """Build vocabulary deterministically from sorted unique characters."""
        if not text:
            raise ValueError("Cannot build CharacterTokenizer from empty text.")
        chars = sorted(set(text))
        stoi = {ch: idx for idx, ch in enumerate(chars)}
        if unk_token in stoi:
            raise ValueError(f"unk_token {unk_token!r} collides with corpus character.")
        stoi[unk_token] = len(stoi)
        return cls(stoi=stoi, unk_token=unk_token)

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs, mapping unseen characters to unk_id."""
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: Sequence[int]) -> str:
        """Convert token IDs back into text."""
        chars: list[str] = []
        for token_id in ids:
            if token_id not in self.itos:
                raise ValueError(
                    f"Token ID {token_id} out of range for vocab size {self.vocab_size}."
                )
            chars.append(self.itos[token_id])
        return "".join(chars)

    def save(self, path: str | Path) -> None:
        """Save tokenizer vocabulary and metadata as JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": self.tokenizer_type,
            "unk_token": self.unk_token,
            "stoi": self.stoi,
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> CharacterTokenizer:
        """Load a CharacterTokenizer from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("tokenizer_type") != cls.tokenizer_type:
            raise ValueError(
                f"Expected tokenizer_type={cls.tokenizer_type!r}, "
                f"got {payload.get('tokenizer_type')!r}."
            )
        return cls(stoi=payload["stoi"], unk_token=payload["unk_token"])


class BPETokenizer:
    """Byte-level Byte Pair Encoding (BPE) tokenizer.

    Base vocabulary IDs 0..255 represent raw UTF-8 bytes, so no text input
    can ever produce an out-of-vocabulary error.
    """

    tokenizer_type = "bpe"
    BASE_VOCAB_SIZE = 256

    def __init__(self, target_vocab_size: int = 512) -> None:
        if target_vocab_size < self.BASE_VOCAB_SIZE:
            raise ValueError(
                f"target_vocab_size must be >= {self.BASE_VOCAB_SIZE}, got {target_vocab_size}."
            )
        self.target_vocab_size = target_vocab_size
        self.merges: list[tuple[int, int]] = []
        self._token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(self.BASE_VOCAB_SIZE)}
        self.trained = False

    @property
    def vocab_size(self) -> int:
        """Actual usable vocabulary size (256 + learned merges)."""
        return self.BASE_VOCAB_SIZE + len(self.merges)

    @staticmethod
    def _merge_sequence(
        sequence: Sequence[int],
        pair: tuple[int, int],
        new_id: int,
    ) -> list[int]:
        """Replace all non-overlapping left-to-right occurrences of pair with new_id."""
        result: list[int] = []
        i = 0
        n = len(sequence)
        left, right = pair
        while i < n:
            if i + 1 < n and sequence[i] == left and sequence[i + 1] == right:
                result.append(new_id)
                i += 2
            else:
                result.append(sequence[i])
                i += 1
        return result

    def _rebuild_token_bytes(self) -> None:
        """Cache byte expansion for every token ID so decode() is O(output length)."""
        table = {i: bytes([i]) for i in range(self.BASE_VOCAB_SIZE)}
        for step, (left, right) in enumerate(self.merges):
            table[self.BASE_VOCAB_SIZE + step] = table[left] + table[right]
        self._token_bytes = table

    def train(self, text: str, verbose: bool = False) -> None:
        """Learn BPE merge rules from text using deterministic tie-breaking."""
        if not text:
            raise ValueError("Cannot train BPETokenizer on empty text.")

        chunk_counts = Counter(pre_tokenize(text))
        sequences: dict[tuple[int, ...], int] = {}
        for chunk, count in chunk_counts.items():
            key = tuple(chunk.encode("utf-8"))
            sequences[key] = sequences.get(key, 0) + count

        self.merges = []
        num_merges = self.target_vocab_size - self.BASE_VOCAB_SIZE

        for step in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence, freq in sequences.items():
                for i in range(len(sequence) - 1):
                    pair_counts[(sequence[i], sequence[i + 1])] += freq

            if not pair_counts:
                break

            # Break frequency ties lexicographically for reproducible vocabularies.
            best_pair = min(pair_counts, key=lambda p: (-pair_counts[p], p))
            new_id = self.BASE_VOCAB_SIZE + step

            new_sequences: dict[tuple[int, ...], int] = {}
            for sequence, freq in sequences.items():
                merged = tuple(self._merge_sequence(sequence, best_pair, new_id))
                new_sequences[merged] = new_sequences.get(merged, 0) + freq
            sequences = new_sequences

            self.merges.append(best_pair)

            if verbose and (step + 1) % 50 == 0:
                print(
                    f"Merge {step + 1}/{num_merges} | "
                    f"pair={best_pair} | freq={pair_counts[best_pair]}"
                )

        self._rebuild_token_bytes()
        self.trained = True

    def encode(self, text: str) -> list[int]:
        """Encode text into BPE token IDs using learned merge order."""
        if not self.trained:
            raise RuntimeError("Call train() or load() before encode().")

        encoded: list[int] = []
        for chunk in pre_tokenize(text):
            seq = list(chunk.encode("utf-8"))
            for step, pair in enumerate(self.merges):
                if len(seq) < 2:
                    break
                seq = self._merge_sequence(seq, pair, self.BASE_VOCAB_SIZE + step)
            encoded.extend(seq)
        return encoded

    def decode(self, ids: Sequence[int], errors: str = "replace") -> str:
        """Decode token IDs back to text.

        Uses errors="replace" by default so early/untrained model samples that
        emit incomplete UTF-8 byte sequences do not crash generation.
        Pass errors="strict" when asserting exact round-trip fidelity.
        """
        if not self.trained:
            raise RuntimeError("Call train() or load() before decode().")

        out = bytearray()
        for token_id in ids:
            token = self._token_bytes.get(token_id)
            if token is None:
                raise ValueError(
                    f"Token ID {token_id} out of range for vocab size {self.vocab_size}."
                )
            out.extend(token)
        return out.decode("utf-8", errors=errors)

    def save(self, path: str | Path) -> None:
        """Save merge rules and metadata as JSON."""
        if not self.trained:
            raise RuntimeError("Cannot save an untrained BPETokenizer.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": self.tokenizer_type,
            "target_vocab_size": self.target_vocab_size,
            "actual_vocab_size": self.vocab_size,
            "merges": [[left, right] for left, right in self.merges],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        """Load a BPETokenizer from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("tokenizer_type") != cls.tokenizer_type:
            raise ValueError(
                f"Expected tokenizer_type={cls.tokenizer_type!r}, "
                f"got {payload.get('tokenizer_type')!r}."
            )
        tokenizer = cls(target_vocab_size=payload["target_vocab_size"])
        tokenizer.merges = [(int(left), int(right)) for left, right in payload["merges"]]
        tokenizer._rebuild_token_bytes()
        tokenizer.trained = True
        return tokenizer


Tokenizer = CharacterTokenizer | BPETokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load either a CharacterTokenizer or BPETokenizer based on saved metadata."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tok_type = payload.get("tokenizer_type")
    if tok_type == CharacterTokenizer.tokenizer_type:
        return CharacterTokenizer.load(path)
    if tok_type == BPETokenizer.tokenizer_type:
        return BPETokenizer.load(path)
    raise ValueError(
        f"Unsupported or missing tokenizer_type {tok_type!r} in {Path(path)}."
    )

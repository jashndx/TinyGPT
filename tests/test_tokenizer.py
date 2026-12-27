"""Unit tests for CharacterTokenizer, BPETokenizer, and unified loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tinygpt.tokenizer import BPETokenizer, CharacterTokenizer, load_tokenizer


class TestCharacterTokenizer:
    def test_round_trip(self) -> None:
        sample = "First Citizen:\nBefore we proceed any further, hear me speak."
        tok = CharacterTokenizer.from_text(sample)
        encoded = tok.encode(sample)
        assert tok.decode(encoded) == sample
        assert tok.vocab_size == len(set(sample)) + 1

    def test_unknown_character_maps_to_unk(self) -> None:
        tok = CharacterTokenizer.from_text("abc")
        encoded = tok.encode("azb")
        assert encoded[1] == tok.unk_id
        assert tok.decode(encoded) == "a<UNK>b"

    def test_empty_text_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            CharacterTokenizer.from_text("")

    def test_empty_string_encode_decode(self) -> None:
        tok = CharacterTokenizer.from_text("abc")
        assert tok.encode("") == []
        assert tok.decode([]) == ""

    def test_out_of_range_decode_raises(self) -> None:
        tok = CharacterTokenizer.from_text("abc")
        with pytest.raises(ValueError, match="out of range"):
            tok.decode([tok.vocab_size])

    def test_save_and_load_parity(self, tmp_path: Path) -> None:
        tok = CharacterTokenizer.from_text("I like mangoes!\n")
        save_path = tmp_path / "char_tok.json"
        tok.save(save_path)

        loaded = load_tokenizer(save_path)
        assert isinstance(loaded, CharacterTokenizer)
        assert loaded.vocab_size == tok.vocab_size
        text = "mangoes?"
        assert loaded.encode(text) == tok.encode(text)
        assert loaded.decode(loaded.encode(text)) == "mangoes<UNK>"


class TestBPETokenizer:
    def test_vocab_size_validation(self) -> None:
        with pytest.raises(ValueError, match=">= 256"):
            BPETokenizer(target_vocab_size=128)

    def test_untrained_raises(self) -> None:
        tok = BPETokenizer(target_vocab_size=260)
        with pytest.raises(RuntimeError, match="train"):
            tok.encode("hello")
        with pytest.raises(RuntimeError, match="train"):
            tok.decode([65])

    def test_round_trip_ascii_and_unicode(self) -> None:
        corpus = "low lower lowest café 🚀\n" * 5
        tok = BPETokenizer(target_vocab_size=280)
        tok.train(corpus)

        encoded = tok.encode(corpus)
        assert tok.decode(encoded, errors="strict") == corpus
        # BPE must compress repetitive text relative to raw UTF-8 bytes.
        assert len(encoded) < len(corpus.encode("utf-8"))

    def test_deterministic_tie_breaking(self) -> None:
        corpus = "ab cd ef ab cd ef"
        tok1 = BPETokenizer(target_vocab_size=262)
        tok2 = BPETokenizer(target_vocab_size=262)
        tok1.train(corpus)
        tok2.train(corpus)
        assert tok1.merges == tok2.merges

    def test_early_stop_uses_actual_vocab_size(self) -> None:
        tok = BPETokenizer(target_vocab_size=300)
        tok.train("aaa")
        assert tok.vocab_size < 300
        assert tok.vocab_size == 256 + len(tok.merges)

    def test_save_and_load_parity(self, tmp_path: Path) -> None:
        corpus = "ROMEO: Wherefore art thou Romeo?\n" * 4
        tok = BPETokenizer(target_vocab_size=275)
        tok.train(corpus)

        save_path = tmp_path / "bpe_tok.json"
        tok.save(save_path)

        loaded = load_tokenizer(save_path)
        assert isinstance(loaded, BPETokenizer)
        assert loaded.vocab_size == tok.vocab_size
        assert loaded.merges == tok.merges
        sample = "ROMEO: art thou there?"
        assert loaded.encode(sample) == tok.encode(sample)
        assert loaded.decode(loaded.encode(sample), errors="strict") == sample

    def test_malformed_utf8_replace_vs_strict(self) -> None:
        tok = BPETokenizer(target_vocab_size=260)
        tok.train("hello world")
        # 0xFF is never valid UTF-8 on its own.
        assert tok.decode([0xFF], errors="replace") == "\ufffd"
        with pytest.raises(UnicodeDecodeError):
            tok.decode([0xFF], errors="strict")

    def test_out_of_range_decode_raises(self) -> None:
        tok = BPETokenizer(target_vocab_size=260)
        tok.train("hello world")
        with pytest.raises(ValueError, match="out of range"):
            tok.decode([tok.vocab_size])

    def test_loader_rejects_unknown_type(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"tokenizer_type": "mystery"}), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported"):
            load_tokenizer(bad)

    def test_tiny_shakespeare_slice_if_present(self) -> None:
        data_path = Path(__file__).resolve().parents[1] / "dataset" / "input.txt"
        if not data_path.exists():
            pytest.skip("Tiny Shakespeare dataset not present locally.")
        sample = data_path.read_text(encoding="utf-8")[:20_000]
        char_tok = CharacterTokenizer.from_text(sample)
        bpe_tok = BPETokenizer(target_vocab_size=320)
        bpe_tok.train(sample)

        bpe_ids = bpe_tok.encode(sample)
        assert bpe_tok.decode(bpe_ids, errors="strict") == sample
        assert len(bpe_ids) < len(char_tok.encode(sample))

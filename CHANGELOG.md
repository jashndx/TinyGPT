# Changelog

All notable changes to TinyGPT are documented in this file.

## [0.1.0] - 2026-12-27

### Architectural Decisions & Context
- Audited the original learning notebooks in `notebooks/` (Nov 5–9, 2026) and kept them untouched as an archival trail.
- **Root-cause fix completed:** The original `training.ipynb` trained a `vocab_size=512` model on 65 character-tokenizer IDs (leaving 447 output logits unused), and `10-text-generation.ipynb` decoded those character IDs with `bpe.decode(...)`, producing garbled ASCII/control-character output.
- Refactored into an installable `src/tinygpt/` package with 47 unit/smoke tests, typed checkpoints carrying `tokenizer_type` and `tokenizer_vocab_size`, GitHub Actions CI, and a matched Char vs BPE comparison measured in **bits-per-character (BPC)**.

### Verified Results (Kaggle CUDA, `torch 2.11.0+cu130`, `max_iters=3000`, `batch_size=64`)
- **Char (`vocab=66`, `825,154` params):** `val_loss=1.7164` nats/tok, **`val_bpc=2.476`**, `210,550 tok/s`, `116.7s`.
- **BPE (`vocab=512`, `939,776` params):** `val_loss=2.4626` nats/tok, **`val_bpc=2.267`**, `198,500 tok/s`, `123.8s`.
- Both models now generate readable Shakespeare-formatted dialogue.

### Added
- Repository scaffolding: `.gitignore`, `pyproject.toml`, `LICENSE` (MIT), `CHANGELOG.md`, `src/tinygpt/`.
- `src/tinygpt/tokenizer.py`: `CharacterTokenizer`, `BPETokenizer` (cached `token_bytes`, `save()`/`load()`, safe UTF-8 decoding with configurable `errors`, strict ID validation), and unified `load_tokenizer()`.
- `tests/test_tokenizer.py`: Unit tests covering round-trips, `<UNK>` fallback, Unicode, tie-break determinism, early merge stop, save/load parity, invalid token IDs, and malformed UTF-8 handling.
- `src/tinygpt/data.py` & `tests/test_data.py`: Line-ending normalization, contiguous `split_text()`, sliding-window `LanguageModelDataset`, and reproducible seeded `create_dataloaders()` (validation uses `drop_last=False` so small val sets are never silently empty).
- `scripts/download_data.py`: Reproducible Tiny Shakespeare downloader with SHA-256 reporting.
- `src/tinygpt/model.py` & `tests/test_model.py`: `GPTConfig` + Pre-LN `GPTLanguageModel` matching the archival notebook architecture (exact `939,776` params on default config), added attention dropout, `persistent=False` on causal `tril` buffers, optional weight tying, causal-mask future-leakage test, finite-gradient check, and tiny-batch overfit sanity test.
- `src/tinygpt/train.py` & `tests/test_train.py`: Config-driven CPU/CUDA training CLI saving `tokenizer.json`, `checkpoint.pt`, `best_checkpoint.pt`, `metrics.json`, and `loss_curve.png`; logs both nats/token and fair **bits-per-character (BPC)** with `tokenizer_type` stamped into every checkpoint (`weights_only=True`-safe).
- `src/tinygpt/generate.py` & `tests/test_generate.py`: Autoregressive generation CLI with greedy (`temperature=0.0`), temperature, and `top_k` sampling, context cropping, and strict checkpoint↔tokenizer type/vocab mismatch guards.
- `.github/workflows/ci.yml` & `scripts/compare_runs.py`: GitHub Actions CI matrix (Python 3.11/3.12, CPU PyTorch + pytest) and Char vs BPE comparison script emitting a Markdown metrics table plus dual-panel `comparison_bpc.png`.
- `README.md` & `assets/comparison_bpc.png`: Portfolio documentation with Mermaid architecture diagram, real Kaggle results, methodology caveats, samples, quickstart, and AI assistance disclosure.

### Rollback / Escape Plan
- Original notebooks and local data/checkpoints remain intact and untouched in `notebooks/`, `dataset/`, and `tokenizer/`.

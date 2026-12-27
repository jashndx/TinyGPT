# TinyGPT

[![CI](https://github.com/jashndx/TinyGPT/actions/workflows/ci.yml/badge.svg)](https://github.com/jashndx/TinyGPT/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A clean, from-scratch decoder-only GPT implemented in PyTorch — including both a **character-level tokenizer** and a **byte-level BPE tokenizer** written without `tiktoken` or Hugging Face `tokenizers` — refactored from archival learning notebooks into a tested Python package with a fair **bits-per-character (BPC)** comparison.

---

## Highlights

- **Built from scratch:** `CharacterTokenizer`, byte-level `BPETokenizer`, learned token + positional embeddings, causal multi-head self-attention, Pre-LN Transformer blocks, AdamW training loop, and `temperature` / `top_k` sampling.
- **No silent tokenizer mismatches:** Every saved tokenizer JSON and checkpoint records `tokenizer_type` (`"char"` or `"bpe"`) and `vocab_size`; generation fails loudly on any mismatch.
- **Fair cross-tokenizer evaluation:** Logs both cross-entropy (`nats/token`) and **bits-per-character (BPC)** so Char and BPE runs are compared on the same character-level scale.
- **Tested fundamentals (47 tests):** Causal future-leakage verification, finite gradient checks, tiny-batch overfit sanity test, tokenizer round-trips (ASCII + Unicode + malformed UTF-8), deterministic tie-breaking, and checkpoint↔tokenizer mismatch guards.

---

## Real Bug Postmortem (Why I Refactored the Notebooks)

The original notebooks in [`notebooks/`](notebooks/) produced garbled output like:

```text
ROMEO:+\x01'\x01:.?\x018/-.99\x01,+'29\x012!+9...
```

Auditing the outputs revealed a **silent tokenizer mismatch**:
1. `embedding.ipynb` passed **character-tokenizer IDs (`0..64`)** into training while setting `VOCAB_SIZE = 512` (from BPE), leaving **447 of 512 output logits completely unused**.
2. `10-text-generation.ipynb` then decoded those character IDs using **`bpe.decode(...)`**, mapping char `0` (`'\n'`) → byte `0` (`'\x00'`), char `1` (`' '`) → byte `1` (`'\x01'`), and char `43` (`'e'`) → byte `43` (`'+'`).

Fixing this and adding structural guards (`tokenizer_type` + `vocab_size` assertions on load) turned gibberish into readable Shakespeare dialogue on the exact same Pre-LN architecture.

---

## Char vs BPE Experiment (Tiny Shakespeare, CUDA)

Both runs share the exact same dataset (`input.txt`, `1,115,394` bytes, SHA-256 `86C4E6AA...2DC565ED`), contiguous `90/10` split (`1,003,854` train chars / `111,540` val chars), tokenizers fit **only on `train_text`**, architecture (`n_embd=128`, `n_heads=4`, `n_layers=4`, `block_size=128`, `dropout=0.1`), and optimization (`batch_size=64`, `max_iters=3000`, `lr=3e-4`, `weight_decay=0.01`, `grad_clip=1.0`, `seed=42`).

![Validation Loss vs Bits per Character](assets/comparison_bpc.png)

| Metric | Char | BPE |
|---|---:|---:|
| Tokenizer | Char | BPE |
| Vocab size | 66 | 512 |
| Parameters | 825,154 | 939,776 |
| Train tokens | 1,003,854 | 627,346 |
| Tokens / char (val) | 1.000 | 0.638 |
| Final val loss (nats/tok) | 1.7164 | 2.4626 |
| **Final val BPC** | **2.476** | **2.267** |
| Best val BPC (step) | 2.476 (@3000) | 2.267 (@3000) |
| Throughput (tok/s) | 210,550 | 198,500 |
| Wall time (s) | 116.7 | 123.8 |
| Device | cuda (PyTorch 2.11.0+cu130) | cuda (PyTorch 2.11.0+cu130) |

### Key Takeaway: Why Raw Loss Lies Across Tokenizers

Comparing raw cross-entropy (`nats/token`) makes **Char (`1.7164`) look dramatically better than BPE (`2.4626`)**. That is misleading because each BPE token represents more characters (`1 / 0.638 ≈ 1.57` chars/token on validation). Converting to **bits-per-character**:

$$\text{BPC} = \frac{L_{\text{nats/token}}}{\ln(2)} \times \frac{N_{\text{tokens}}}{N_{\text{chars}}}$$

flips the result completely: **BPE beats Char at every logged step (`2.267` vs `2.476` BPC at step 3000, −0.209 BPC / ~8.4% lower).**

### Methodological Caveats (Honest Accounting)
- Matching `max_iters × batch_size × block_size` gives both runs the same **token compute budget** (`24,576,000` tokens seen), **not** the same character budget: because BPE compresses text (`0.625 tok/char` on train), BPE sees ~1.6× more characters per step and an effective context window of ~205 characters vs 128 for Char.
- BPE also has `114,622` more embedding/head parameters (`939,776` vs `825,154`).
- Both validation BPC curves were still decreasing at step `3000`, so neither run reached full convergence.

---

## Generated Samples (`prompt="ROMEO:"`, `temperature=0.8`, `top_k=40`, `seed=42`)

**Char (`vocab=66`, 300 new tokens, `2.476 bpc`):**
```text
ROMEO:
Far that that done good a mode all of your consues.

KING RICHARD II:
Cless we speoperest.

Cluke:
To you, a king follower, to it thy brother;
When thou hath he more chand preasence in wife,
Whose canse with we as yet now even thou that let hand
Of a be lass of thou know destly here the was down:
T
```

**BPE (`vocab=512`, 200 new tokens, `2.267 bpc`):**
```text
ROMEO:

ESS:
No, sir, I'll day, well, not a king!

Second Servingman:
Some, friend; I will I will be pardon the war,
And he had to him the traitor ten stects;
For there that be is the people, I seees, but so flitt,
Say and your brother himself and sovereign to be die.
Who is since so some and a dead.

LEONTES:
Nay, no splace
```

---

## Architecture & Repository Structure

```text
TinyGPT/
├── src/tinygpt/
│   ├── tokenizer.py      # CharacterTokenizer, byte-level BPETokenizer, unified load_tokenizer()
│   ├── data.py           # Line-ending normalization, contiguous split, sliding-window Dataset
│   ├── model.py          # GPTConfig + Pre-LN GPTLanguageModel (ReLU FFN, persistent=False tril)
│   ├── train.py          # Config-driven CLI, BPC logging, best/final checkpoints, loss plots
│   └── generate.py       # Greedy / temperature / top_k sampling + strict tokenizer guard
├── tests/                # 47 pytest unit, causal-leakage, overfit, and smoke tests
├── scripts/
│   ├── download_data.py  # Reproducible Tiny Shakespeare downloader (SHA-256 reported)
│   └── compare_runs.py   # Generates Markdown comparison table + dual-panel BPC figure
├── assets/
│   └── comparison_bpc.png
├── notebooks/            # Archival Nov 2026 learning notebooks (kept untouched)
└── .github/workflows/ci.yml
```

---

## Quickstart

```bash
git clone https://github.com/jashndx/TinyGPT.git
cd TinyGPT
pip install -e ".[dev]"

# Run full unit & smoke test suite
pytest

# Download Tiny Shakespeare (1,115,394 bytes)
python scripts/download_data.py

# Train Char baseline and BPE model (auto-selects CUDA if available)
python -m tinygpt.train \
  --tokenizer char --output-dir runs/char_shakespeare \
  --batch-size 64 --max-iters 3000 --eval-interval 250 --eval-iters 40 \
  --lr 3e-4 --seed 42 --device auto

python -m tinygpt.train \
  --tokenizer bpe --bpe-vocab-size 512 --output-dir runs/bpe_shakespeare \
  --batch-size 64 --max-iters 3000 --eval-interval 250 --eval-iters 40 \
  --lr 3e-4 --seed 42 --device auto

# Compare both runs fairly in BPC
python scripts/compare_runs.py \
  --char-metrics runs/char_shakespeare/metrics.json \
  --bpe-metrics runs/bpe_shakespeare/metrics.json \
  --plot-out assets/comparison_bpc.png

# Generate text from a saved checkpoint
python -m tinygpt.generate \
  --checkpoint runs/bpe_shakespeare/best_checkpoint.pt \
  --prompt "ROMEO:" --max-new-tokens 200 --temperature 0.8 --top-k 40 --seed 42
```

---

## Limitations & Planned Next Steps

- Run a **character-matched** convergence experiment (plus cosine LR schedule) to separate BPE's compression benefit from its larger effective context window and parameter count.
- Controlled architectural ablations on the same harness: `GELU` vs `ReLU`, `RMSNorm` vs `LayerNorm`, and `--tie-weights`.
- Add a KV-cache decoding benchmark to compare naive `O(T²)` generation against cached step-by-step decoding.

---

## License

MIT — see [`LICENSE`](LICENSE).

# TinyGPT

[![CI](https://github.com/jashndx/TinyGPT/actions/workflows/ci.yml/badge.svg)](https://github.com/jashndx/TinyGPT/actions/workflows/ci.yml)

A minimal decoder-only GPT implemented from scratch in PyTorch, paired with both a character-level tokenizer and a byte-level BPE tokenizer written without external tokenization libraries.

The repository started as a series of learning notebooks (preserved in [`notebooks/`](notebooks/)) and is organized as a small, tested Python package comparing character-level and BPE tokenization in **bits per character (BPC)**.

---

## Architecture

Each input sequence of token IDs passes through learned token and positional embeddings, four Pre-LN Transformer blocks, a final LayerNorm, and a linear language-modeling head.

```mermaid
flowchart TD
    A["Token IDs (B, T)"] --> B["Token + Position Embedding (B, T, 128)"]
    B --> C["Dropout (0.1)"]
    subgraph Block["4x TransformerBlock (Pre-LN)"]
        direction TB
        D1["LayerNorm -> Causal Multi-Head Attention (4 heads, 1/sqrt(d_k)) -> Dropout"] --> D2["Residual Add"]
        D2 --> D3["LayerNorm -> FFN (128 -> 512 -> 128, ReLU) -> Dropout"]
        D3 --> D4["Residual Add"]
    end
    C --> D1
    D4 --> E["Final LayerNorm"]
    E --> F["Linear LM Head (128 -> vocab_size)"]
    F --> G["Logits (B, T, vocab_size)"]
```

Every saved tokenizer JSON and model checkpoint records `tokenizer_type` (`"char"` or `"bpe"`) and `vocab_size`. Loading a mismatched pair raises a `ValueError` immediately.

---

## Char vs. BPE on Tiny Shakespeare

Both experiments use the same corpus (`input.txt`, 1,115,394 bytes, SHA-256 `86C4E6AA9DB7C042EC79F339DCB96D42B0075E16B8FC2E86BF0CA57E2DC565ED`), a contiguous 90/10 split (1,003,854 training characters and 111,540 validation characters), and tokenizers fit strictly on the training split.

Architecture and training settings are held constant across both runs:

- **Model:** 4 Pre-LN Transformer blocks, `n_embd=128`, `n_heads=4`, `block_size=128`, ReLU feed-forward (`4x`), `dropout=0.1`
- **Optimization:** AdamW (`lr=3e-4`, `weight_decay=0.01`), gradient clipping `1.0`, `batch_size=64`, `max_iters=3000`, `seed=42`
- **Hardware:** CUDA (`torch 2.11.0+cu130`)

![Validation loss in nats per token alongside validation bits per character](assets/comparison_bpc.png)

| Metric | Char | BPE |
|---|---:|---:|
| Tokenizer | Char | BPE |
| Vocabulary size | 66 | 512 |
| Parameters | 825,154 | 939,776 |
| Training tokens | 1,003,854 | 627,346 |
| Tokens per character (val) | 1.000 | 0.638 |
| Final val loss (nats/token) | 1.7164 | 2.4626 |
| Final val BPC | 2.476 | 2.267 |
| Best val BPC (step) | 2.476 (step 3000) | 2.267 (step 3000) |
| Throughput (tokens/s) | 210,550 | 198,500 |
| Wall time (s) | 116.7 | 123.8 |

### Reading the comparison

Raw cross-entropy loss (`nats/token`) makes the character model look substantially better (`1.7164` vs. `2.4626`). That comparison is not apples-to-apples because each BPE token represents roughly `1.57` characters on the validation set (`1 / 0.638`). Expressing loss in bits per character puts both tokenizers on the same unit:

$$\text{BPC} = \frac{L_{\text{nats/token}}}{\ln(2)} \times \frac{N_{\text{tokens}}}{N_{\text{chars}}}$$

Under BPC, the ranking reverses: BPE outperforms Char at every evaluation step, finishing **0.209 BPC lower** (`2.267` vs. `2.476`).

### Limitations of this comparison

A few factors are not held equal and should be kept in mind:

- **Character exposure and context:** Matching `max_iters × batch_size × block_size` gives both runs the same token budget (24,576,000 tokens seen), not the same character budget. Because BPE averages `0.625` tokens per character on the training split, it sees roughly 1.6× more characters per step and an effective context window of ~205 characters versus 128 for Char.
- **Parameter count:** The larger vocabulary adds 114,622 parameters to the token embedding table and output projection (939,776 vs. 825,154).
- **Convergence:** Validation BPC was still declining at step 3000 for both models (`best_step = 3000`), so neither run has converged.

---

## Sample outputs

Generated with `prompt="ROMEO:"`, `temperature=0.8`, `top_k=40`, and `seed=42` from each run's `best_checkpoint.pt`.

**Char (300 new tokens, 2.476 BPC):**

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

**BPE (200 new tokens, 2.267 BPC):**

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

## Structure

```text
TinyGPT/
├── src/tinygpt/
│   ├── tokenizer.py      # CharacterTokenizer, byte-level BPETokenizer, load_tokenizer()
│   ├── data.py           # Text loading, contiguous split, Dataset and DataLoader helpers
│   ├── model.py          # GPTConfig and Pre-LN GPTLanguageModel
│   ├── train.py          # Training CLI with BPC tracking, checkpointing, and loss plots
│   └── generate.py       # Greedy / temperature / top-k sampling with mismatch checks
├── tests/                # 47 pytest tests (causal masking, overfit check, round-trips, guards)
├── scripts/
│   ├── download_data.py  # Downloads Tiny Shakespeare and prints SHA-256
│   └── compare_runs.py   # Produces the Markdown table and BPC comparison plot
├── assets/
│   └── comparison_bpc.png
├── notebooks/            # Original archival learning notebooks
└── .github/workflows/ci.yml
```

Notable implementation details:

- **Byte-level safety:** `BPETokenizer.decode()` defaults to `errors="replace"` so incomplete UTF-8 byte sequences emitted early in training do not raise `UnicodeDecodeError`, while tests assert exact round-trips with `errors="strict"`.
- **Clean checkpoints:** Causal masks (`tril`) are registered with `persistent=False` so deterministic lower-triangular tensors are not serialized. Checkpoints load with `weights_only=True`.
- **Deterministic data and vocabulary:** BPE breaks frequency ties lexicographically, training uses a seeded `torch.Generator`, and validation uses `drop_last=False`.

---

## Usage

```bash
git clone https://github.com/jashndx/TinyGPT.git
cd TinyGPT
pip install -e ".[dev]"

pytest
python scripts/download_data.py
```

Train both baselines (auto-selects CUDA when available):

```bash
python -m tinygpt.train \
  --tokenizer char --output-dir runs/char_shakespeare \
  --batch-size 64 --max-iters 3000 --eval-interval 250 --eval-iters 40 \
  --lr 3e-4 --seed 42 --device auto

python -m tinygpt.train \
  --tokenizer bpe --bpe-vocab-size 512 --output-dir runs/bpe_shakespeare \
  --batch-size 64 --max-iters 3000 --eval-interval 250 --eval-iters 40 \
  --lr 3e-4 --seed 42 --device auto
```

Compare runs and generate text:

```bash
python scripts/compare_runs.py \
  --char-metrics runs/char_shakespeare/metrics.json \
  --bpe-metrics runs/bpe_shakespeare/metrics.json \
  --plot-out assets/comparison_bpc.png

python -m tinygpt.generate \
  --checkpoint runs/bpe_shakespeare/best_checkpoint.pt \
  --prompt "ROMEO:" --max-new-tokens 200 --temperature 0.8 --top-k 40 --seed 42
```

---

## Tests

The suite (`pytest`, run on Python 3.11 and 3.12 in CI) covers:

- Tokenizer round-trips (ASCII and Unicode), `<UNK>` handling, tie-break determinism, early merge stopping, save/load parity, and malformed UTF-8 handling.
- Contiguous splitting, next-token shift invariants, and seeded DataLoader determinism.
- Exact parameter count parity with the original notebooks (`939,776` at default config), causal future-leakage invariance, finite gradients on every parameter, weight tying, and a tiny-batch overfit check.
- End-to-end `char` and `bpe` training smoke tests, greedy/temperature/`top_k` sampling, context cropping, and cross-tokenizer checkpoint rejection.

---

## Next steps

- Run a character-matched comparison with a cosine learning-rate schedule to separate tokenization efficiency from character exposure and context length.
- Ablate `GELU` vs. `ReLU`, `RMSNorm` vs. `LayerNorm`, and `--tie-weights` under the same evaluation harness.
- Add a KV-cache implementation and benchmark decoding latency against naive recomputation.

## AI assistance

The core tokenizer, attention, Transformer block, training loop, and generation logic originated in the learning notebooks in [`notebooks/`](notebooks/). AI assistance was used to refactor that code into `src/tinygpt/`, write the test suite and CLI scripts, and edit this README. All reported metrics and sample outputs come directly from runs executed on Kaggle CUDA.

## License

MIT. See [`LICENSE`](LICENSE).

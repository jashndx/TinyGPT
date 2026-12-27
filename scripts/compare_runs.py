"""Compare Char vs BPE TinyGPT runs from their saved metrics.json files.

Prints a Markdown summary table and writes a side-by-side comparison plot of
raw validation loss (nats/token) vs fair validation Bits-Per-Character (BPC).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def format_markdown_table(char_m: dict[str, Any], bpe_m: dict[str, Any]) -> str:
    rows = [
        ("Tokenizer", "Char", "BPE"),
        ("Vocab size", str(char_m["model_config"]["vocab_size"]), str(bpe_m["model_config"]["vocab_size"])),
        ("Parameters", f"{char_m['num_parameters']:,}", f"{bpe_m['num_parameters']:,}"),
        ("Train tokens", f"{char_m['train_tokens']:,}", f"{bpe_m['train_tokens']:,}"),
        ("Tokens / char (val)", f"{char_m['val_tokens_per_char']:.3f}", f"{bpe_m['val_tokens_per_char']:.3f}"),
        ("Final val loss (nats/tok)", f"{char_m['final_val_loss']:.4f}", f"{bpe_m['final_val_loss']:.4f}"),
        ("Final val BPC", f"{char_m['final_val_bpc']:.3f}", f"{bpe_m['final_val_bpc']:.3f}"),
        ("Best val BPC (step)", f"{char_m['best_val_bpc']:.3f} (@{char_m['best_step']})", f"{bpe_m['best_val_bpc']:.3f} (@{bpe_m['best_step']})"),
        ("Throughput (tok/s)", f"{char_m['tokens_per_second']:,.0f}", f"{bpe_m['tokens_per_second']:,.0f}"),
        ("Wall time (s)", f"{char_m['elapsed_seconds']:.1f}", f"{bpe_m['elapsed_seconds']:.1f}"),
        ("Device", char_m["device"], bpe_m["device"]),
    ]
    lines = [
        "| Metric | Char | BPE |",
        "|---|---:|---:|",
    ]
    for metric, char_val, bpe_val in rows:
        lines.append(f"| {metric} | {char_val} | {bpe_val} |")
    return "\n".join(lines)


def save_comparison_plot(
    char_m: dict[str, Any],
    bpe_m: dict[str, Any],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    c_hist = char_m["history"]
    b_hist = bpe_m["history"]

    axes[0].plot(c_hist["step"], c_hist["val_loss"], label=f"Char (vocab={char_m['model_config']['vocab_size']})")
    axes[0].plot(b_hist["step"], b_hist["val_loss"], label=f"BPE (vocab={bpe_m['model_config']['vocab_size']})")
    axes[0].set_title("Validation Loss (nats/token — not directly comparable)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy (nats/token)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(c_hist["step"], c_hist["val_bpc"], label=f"Char (vocab={char_m['model_config']['vocab_size']})")
    axes[1].plot(b_hist["step"], b_hist["val_bpc"], label=f"BPE (vocab={bpe_m['model_config']['vocab_size']})")
    axes[1].set_title("Validation Bits per Character (fair comparison)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("BPC (lower is better)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Char vs BPE TinyGPT metrics.")
    parser.add_argument("--char-metrics", type=Path, required=True)
    parser.add_argument("--bpe-metrics", type=Path, required=True)
    parser.add_argument("--plot-out", type=Path, default=Path("assets/comparison_bpc.png"))
    args = parser.parse_args()

    char_m = load_metrics(args.char_metrics)
    bpe_m = load_metrics(args.bpe_metrics)

    if char_m["val_chars"] != bpe_m["val_chars"]:
        print(
            f"WARNING: val_chars differ ({char_m['val_chars']} vs {bpe_m['val_chars']}). "
            "Ensure both runs used the exact same dataset and --train-ratio."
        )

    print(format_markdown_table(char_m, bpe_m))
    save_comparison_plot(char_m, bpe_m, args.plot_out)
    print(f"\nSaved plot: {args.plot_out}")


if __name__ == "__main__":
    main()

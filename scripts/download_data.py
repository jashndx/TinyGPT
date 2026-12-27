"""Download the Tiny Shakespeare dataset reproducibly."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "dataset" / "input.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def download(output_path: Path, force: bool = False) -> None:
    if output_path.exists() and not force:
        print(f"Already exists: {output_path} ({output_path.stat().st_size:,} bytes)")
        print(f"SHA-256: {sha256_file(output_path)}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Tiny Shakespeare -> {output_path}")
    urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, output_path)
    print(f"Saved {output_path.stat().st_size:,} bytes")
    print(f"SHA-256: {sha256_file(output_path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Tiny Shakespeare dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination path for input.txt",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists",
    )
    args = parser.parse_args()
    download(args.output, force=args.force)


if __name__ == "__main__":
    main()

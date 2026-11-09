"""Rebuild the fast triage CNN — now 8-class via tools/train_extra.py.

This script used to train a 28x28, seven-output HAM10000 model and write
models/derm-cnn. HAM10000 has no SCC, so those weights could never cover
the ISIC2019 taxonomy. The fast tools now serve
models/derm-cnn-8class/best.pt, built from the seeded ISIC2019 split.

Kept as a forwarding entry point: `--epochs`, `--seed` and `--workers`
are passed through; legacy flags with no equivalent are ignored with a
warning instead of silently rebuilding 7-class weights.

Usage:
    .venv/bin/python tools/train_triage_model.py --epochs 15
"""

import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=8)
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring legacy options (unsupported): {' '.join(unknown)}")
    command = [
        sys.executable, str(BASE_DIR / "tools" / "train_extra.py"),
        "--target", "fast",
        "--epochs", str(args.epochs),
        "--seed", str(args.seed),
        "--workers", str(args.workers),
    ]
    return subprocess.call(command, cwd=str(BASE_DIR))


if __name__ == "__main__":
    raise SystemExit(main())

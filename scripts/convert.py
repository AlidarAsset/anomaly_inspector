"""
scripts/convert.py — normalise any dataset into MVTec layout.

Usage:
    python -m scripts.convert --source candle.parquet --category candle
    python -m scripts.convert --source visa_dataset.zip --category candle
    python -m scripts.convert --source /path/to/visa --category candle
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anodet.data import normalise_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True,
                   help="Path to .parquet, .zip, or a folder")
    p.add_argument("--out_root", default="data")
    p.add_argument("--category", required=True)
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out = normalise_dataset(
        source=args.source,
        out_root=args.out_root,
        category=args.category,
        train_ratio=args.train_ratio,
        overwrite=args.overwrite,
    )
    print(f"\nDone. Canonical category root: {out}")


if __name__ == "__main__":
    main()

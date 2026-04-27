"""
scripts/train.py — train selected models on a category.

Usage:
    python -m scripts.train --data_root data --category vial --models all
    python -m scripts.train --data_root data --category candle --models padim
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anodet.training import train_category


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data")
    p.add_argument("--category", required=True)
    p.add_argument("--ckpt_root", default="checkpoints")
    p.add_argument("--models", default="all",
                   help="all | padim | patchcore | efficientad | comma-separated")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if args.models == "all":
        chosen = ("padim", "patchcore", "efficientad")
    else:
        chosen = tuple(s.strip() for s in args.models.split(","))

    summary = train_category(
        data_root=args.data_root,
        category=args.category,
        ckpt_root=args.ckpt_root,
        models=chosen,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        device=args.device,
    )
    print("\n=== Training summary ===")
    for name, info in summary["models"].items():
        print(f"  {name}: {info['elapsed_seconds']}s -> {info['checkpoint']}")


if __name__ == "__main__":
    main()

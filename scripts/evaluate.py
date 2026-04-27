"""
scripts/evaluate.py — evaluate every trained model for a category.

Usage:
    python -m scripts.evaluate --data_root data --category vial
    python -m scripts.evaluate --data_root data --category candle --no_pro
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from anodet.data import GenericTestDataset
from anodet.evaluation import evaluate_all
from anodet.inference import load_models_for_category
from anodet.utils.paths import (
    category_dataset_dir, category_results_dir,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data")
    p.add_argument("--category", required=True)
    p.add_argument("--ckpt_root", default="checkpoints")
    p.add_argument("--results_root", default="results")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no_pro", action="store_true")
    args = p.parse_args()

    data_path = category_dataset_dir(args.data_root, args.category)
    results_dir = category_results_dir(args.results_root, args.category)

    test_ds = GenericTestDataset(data_path, img_size=args.img_size)
    if len(test_ds) == 0:
        print("[!] Empty test set.")
        return

    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    models = list(load_models_for_category(
        args.ckpt_root, args.category,
        img_size=args.img_size, device=args.device,
    ).values())
    if not models:
        print("[!] No checkpoints found for this category.")
        return

    evaluate_all(models, test_loader, results_dir, compute_pro=not args.no_pro)


if __name__ == "__main__":
    main()

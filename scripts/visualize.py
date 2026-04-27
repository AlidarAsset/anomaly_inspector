"""
scripts/visualize.py — generate prediction panels, ROC, and score
distribution plots for every trained model in a category.

Usage:
    python -m scripts.visualize --data_root data --category vial
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from anodet.data import GenericTestDataset
from anodet.inference import load_models_for_category
from anodet.utils.paths import (
    category_dataset_dir, category_results_dir,
)
from anodet.utils.visualisation import (
    plot_roc_curves, plot_score_distribution, plot_sample_predictions,
)


def collect(model, loader):
    rows = []
    for imgs, labels, masks, defects, paths in tqdm(loader, desc=f"  [{model.name}]"):
        imgs = imgs.to(model.device)
        scores, maps = model.predict(imgs)
        for i in range(len(imgs)):
            rows.append({
                "img":       imgs[i].cpu(),
                "label":     int(labels[i]),
                "score_map": maps[i, 0],
                "img_score": float(scores[i]),
            })
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data")
    p.add_argument("--category", required=True)
    p.add_argument("--ckpt_root", default="checkpoints")
    p.add_argument("--results_root", default="results")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_samples", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    data_path   = category_dataset_dir(args.data_root, args.category)
    results_dir = category_results_dir(args.results_root, args.category)

    test_ds = GenericTestDataset(data_path, img_size=args.img_size)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=2)
    models = load_models_for_category(args.ckpt_root, args.category,
                                       img_size=args.img_size, device=args.device)
    if not models:
        print("[!] No checkpoints found.")
        return

    by_model: dict[str, dict] = {}
    random.seed(args.seed)
    pred_dir = results_dir / "predictions"
    pred_dir.mkdir(exist_ok=True, parents=True)

    for name, m in models.items():
        rows = collect(m, test_loader)
        anom = [r for r in rows if r["label"] == 1]
        if anom:
            samples = random.sample(anom, min(args.n_samples, len(anom)))
            plot_sample_predictions(samples, name, args.category,
                                    pred_dir / f"{name}_predictions.png")
        by_model[name] = {
            "labels": [r["label"]     for r in rows],
            "scores": [r["img_score"] for r in rows],
        }

    plot_roc_curves(by_model,
                    title=f"ROC Curves -- {args.category}",
                    save_path=results_dir / "roc_curves.png")
    plot_score_distribution(by_model,
                            title=f"Score Distributions -- {args.category}",
                            save_path=results_dir / "score_distribution.png")
    print(f"All visuals -> {results_dir}/")


if __name__ == "__main__":
    main()

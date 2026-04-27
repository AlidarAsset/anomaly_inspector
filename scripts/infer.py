"""
scripts/infer.py — run inference on a single image for a given category.

Usage:
    python -m scripts.infer --image my.png --category candle
    python -m scripts.infer --image my.png --category candle --model padim --save_dir out/
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import torch

from anodet.inference import (
    load_models_for_category, load_thresholds, prepare_image,
    run_inference, verdict,
)
from anodet.utils.visualisation import denormalize, draw_contours, to_heatmap


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--ckpt_root", default="checkpoints")
    p.add_argument("--results_root", default="results")
    p.add_argument("--model", default="all",
                   choices=["all", "padim", "patchcore", "efficientad"])
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threshold_pct", type=int, default=93)
    p.add_argument("--save_dir", default=None)
    p.add_argument("--no_show", action="store_true")
    args = p.parse_args()

    only = None if args.model == "all" else [args.model]
    models = load_models_for_category(args.ckpt_root, args.category,
                                      img_size=args.img_size,
                                      device=args.device, only=only)
    if not models:
        sys.exit(f"[!] No checkpoints for category {args.category}")
    thresholds = load_thresholds(args.results_root, args.category)

    tensor, _ = prepare_image(args.image, args.img_size)
    img_np = denormalize(tensor)

    n = len(models)
    fig, axes = plt.subplots(n, 3, figsize=(13, 4 * n + 0.5))
    if n == 1:
        axes = [axes]

    for ax_row, (name, model) in zip(axes, models.items()):
        score, score_map = run_inference(model, tensor)
        thr = thresholds.get(name)
        v = verdict(score, thr)
        title = f"{name} -- {v}"
        print(f"  {name}  score={score:.4f}  thr={thr}  verdict={v}")

        ax_row[0].imshow(img_np); ax_row[0].axis("off"); ax_row[0].set_title(title)
        ax_row[1].imshow(to_heatmap(score_map)); ax_row[1].axis("off")
        ax_row[1].set_title(f"Score: {score:.4f}")
        ax_row[2].imshow(draw_contours(img_np, score_map, percentile=args.threshold_pct))
        ax_row[2].axis("off"); ax_row[2].set_title("Detected region")

    fig.suptitle(f"Inspection -- {Path(args.image).name}",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.04, 1, 1])

    if args.save_dir:
        save = Path(args.save_dir)
        save.mkdir(parents=True, exist_ok=True)
        out = save / f"{Path(args.image).stem}_inspection.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"saved -> {out}")
    if not args.no_show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()

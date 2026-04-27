"""
anodet.utils.visualisation


Heatmaps, contour overlays, ROC curves, score-distribution plots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from ..data.datasets import IMAGENET_MEAN, IMAGENET_STD


def denormalize(tensor) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN)
    std  = np.array(IMAGENET_STD)
    img = tensor.permute(1, 2, 0).numpy()
    return np.clip(img * std + mean, 0, 1)


def to_heatmap(score_map: np.ndarray) -> np.ndarray:
    norm = (score_map - score_map.min()) / (score_map.max() - score_map.min() + 1e-8)
    return cm.jet(norm)[:, :, :3]


def draw_contours(
    img_np: np.ndarray,
    score_map: np.ndarray,
    percentile: int = 93,
    color: tuple[float, float, float] = (1.0, 0.1, 0.1),
    thickness: int = 2,
) -> np.ndarray:
    thresh = np.percentile(score_map, percentile)
    binary = (score_map >= thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = (img_np * 255).astype(np.uint8).copy()
    c8 = tuple(int(v * 255) for v in color)
    cv2.drawContours(out, contours, -1, c8, thickness)
    overlay = out.copy()
    cv2.drawContours(overlay, contours, -1, c8, cv2.FILLED)
    out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
    return out.astype(np.float32) / 255.0


def plot_roc_curves(
    by_model: dict[str, dict],
    title: str,
    save_path: str | Path,
) -> None:
    """`by_model[name] = {"labels": np.ndarray, "scores": np.ndarray}`"""
    plt.figure(figsize=(8, 6.5))
    palette = {"PatchCore": "steelblue", "EfficientAD": "tomato", "PaDiM": "seagreen"}

    for name, d in by_model.items():
        labels = np.asarray(d["labels"])
        scores = np.asarray(d["scores"])
        if len(np.unique(labels)) < 2:
            continue
        fpr, tpr, _ = roc_curve(labels, scores)
        plt.plot(fpr, tpr, lw=2.5, color=palette.get(name, "black"),
                 label=f"{name}  (AUROC = {auc(fpr, tpr):.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_score_distribution(
    by_model: dict[str, dict],
    title: str,
    save_path: str | Path,
) -> None:
    n = len(by_model)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, (name, d) in zip(axes, by_model.items()):
        labels = np.asarray(d["labels"])
        scores = np.asarray(d["scores"])
        normal  = scores[labels == 0]
        anomaly = scores[labels == 1]
        ax.hist(normal,  bins=30, alpha=0.6, color="steelblue",
                density=True, label="Normal")
        ax.hist(anomaly, bins=30, alpha=0.6, color="tomato",
                density=True, label="Anomaly")
        ax.set_title(name)
        ax.set_xlabel("Anomaly score")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_sample_predictions(
    samples: list[dict],
    model_name: str,
    category: str,
    save_path: str | Path,
    threshold_pct: int = 93,
) -> None:
    """`samples` is a list of {"img": tensor, "score_map": np, "img_score": float}"""
    n = len(samples)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = [axes]

    titles = ["Original Image", "Anomaly Heatmap", "Detected Region"]
    for c, t in enumerate(titles):
        axes[0][c].set_title(t, fontsize=13, fontweight="bold", pad=10)

    for r, s in enumerate(samples):
        img_np = denormalize(s["img"])
        axes[r][0].imshow(img_np);                              axes[r][0].axis("off")
        axes[r][1].imshow(to_heatmap(s["score_map"]));          axes[r][1].axis("off")
        axes[r][1].set_xlabel(f"Score {s['img_score']:.4f}", fontsize=9)
        axes[r][2].imshow(draw_contours(img_np, s["score_map"], percentile=threshold_pct))
        axes[r][2].axis("off")

    fig.suptitle(f"{model_name} -- {category}",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.02, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

"""
anodet.evaluation.metrics


Standard anomaly-detection metrics: image-level AUROC, pixel-level
AUROC, F1 at the optimal threshold, and Per-Region Overlap (PRO).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, score_maps: np.ndarray) -> float:
    flat_gt = masks.flatten().astype(int)
    flat_sc = score_maps.flatten()
    if flat_gt.sum() == 0:
        return float("nan")
    return float(roc_auc_score(flat_gt, flat_sc))


def per_region_overlap(masks: np.ndarray, score_maps: np.ndarray,
                       num_thresholds: int = 100) -> float:
    from skimage.measure import label as sk_label

    thresholds = np.linspace(score_maps.min(), score_maps.max(), num_thresholds)
    pros: list[float] = []
    fprs: list[float] = []

    for thr in thresholds:
        pred_bin = score_maps >= thr
        tp_pro_sum, region_count = 0.0, 0
        fp = tn = 0
        for gt_mask, pm in zip(masks, pred_bin):
            labeled = sk_label(gt_mask)
            for rid in range(1, labeled.max() + 1):
                region = labeled == rid
                if region.sum() == 0:
                    continue
                tp_pro_sum += (pm & region).sum() / region.sum()
                region_count += 1
            bg = ~gt_mask.astype(bool)
            fp += int((pm & bg).sum())
            tn += int((~pm & bg).sum())

        pros.append(tp_pro_sum / max(region_count, 1))
        fprs.append(fp / max(fp + tn, 1))

    pros_arr = np.array(pros)
    fprs_arr = np.array(fprs)
    keep = fprs_arr <= 0.3
    if keep.sum() < 2:
        return float("nan")
    return float(auc(fprs_arr[keep], pros_arr[keep]) / 0.3)


def optimal_f1(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    best = int(np.argmax(f1))
    thr = float(thresholds[best]) if best < len(thresholds) else float(scores.max())
    return float(f1[best]), thr


def evaluate_model(
    name: str,
    labels: np.ndarray,
    image_scores: np.ndarray,
    masks: np.ndarray,
    score_maps: np.ndarray,
    compute_pro: bool = True,
) -> dict:
    img_auc = image_auroc(labels, image_scores)
    pix_auc = pixel_auroc(masks, score_maps)
    f1, thr = optimal_f1(labels, image_scores)
    result = {
        "model":       name,
        "image_auroc": round(img_auc, 4),
        "pixel_auroc": round(pix_auc, 4),
        "f1_score":    round(f1, 4),
        "threshold":   round(thr, 6),
    }
    if compute_pro:
        result["pro_score"] = round(per_region_overlap(masks, score_maps), 4)
    return result


def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(results)

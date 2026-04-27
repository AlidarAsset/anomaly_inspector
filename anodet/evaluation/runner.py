"""
anodet.evaluation.runner

Run inference over a test loader and compute metrics for every model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models import BaseAnomalyModel
from .metrics import evaluate_model, results_to_dataframe


def collect_predictions(
    model: BaseAnomalyModel,
    test_loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels, scores, masks, maps = [], [], [], []
    for imgs, lbl, msk, _defect, _path in tqdm(test_loader,
                                                desc=f"  [{model.name}]"):
        imgs = imgs.to(model.device)
        s, m = model.predict(imgs)
        labels.append(lbl.numpy())
        scores.append(s)
        masks.append(msk.squeeze(1).numpy())
        maps.append(m.squeeze(1))
    return (np.concatenate(labels), np.concatenate(scores),
            np.concatenate(masks),  np.concatenate(maps))


def evaluate_all(
    models: Iterable[BaseAnomalyModel],
    test_loader: DataLoader,
    results_dir: str | Path,
    compute_pro: bool = True,
) -> dict:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    thresholds: dict[str, float] = {}

    for model in models:
        labels, img_scores, masks, score_maps = collect_predictions(model, test_loader)
        res = evaluate_model(model.name, labels, img_scores, masks, score_maps,
                             compute_pro=compute_pro)
        rows.append(res)
        thresholds[model.name] = float(res["threshold"])
        print(f"  {model.name}: img-AUROC={res['image_auroc']:.4f}  "
              f"px-AUROC={res['pixel_auroc']:.4f}  F1={res['f1_score']:.4f}")

    df = results_to_dataframe(rows)
    csv_path = results_dir / "metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"[evaluate] metrics  -> {csv_path}")

    thr_path = results_dir / "thresholds.json"
    with open(thr_path, "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"[evaluate] thresholds -> {thr_path}")

    return {"results": rows, "thresholds": thresholds, "csv": str(csv_path)}

"""
anodet.inference.single_image


Utilities for running inference on a single image, used by both the CLI
script and the Streamlit application.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from ..data.datasets import build_eval_transform
from ..models import BaseAnomalyModel, build_model, CHECKPOINT_FILENAMES
from ..utils.paths import category_checkpoint_dir, category_results_dir


def load_models_for_category(
    ckpt_root: str | Path,
    category: str,
    img_size: int = 256,
    device: str = "cuda",
    only: Optional[list[str]] = None,
) -> dict[str, BaseAnomalyModel]:
    """Instantiate every model that has a checkpoint for the category."""
    ckpt_dir = category_checkpoint_dir(ckpt_root, category)
    models: dict[str, BaseAnomalyModel] = {}

    for key in ("padim", "patchcore", "efficientad"):
        if only is not None and key not in only:
            continue
        cls_name = {"padim": "PaDiM",
                    "patchcore": "PatchCore",
                    "efficientad": "EfficientAD"}[key]
        ckpt = ckpt_dir / CHECKPOINT_FILENAMES[cls_name]
        if not ckpt.exists():
            continue
        try:
            m = build_model(key, device=device, img_size=img_size)
            m.load(ckpt)
            models[m.name] = m
        except Exception as e:
            print(f"  [warn] failed to load {key}: {e}")
    return models


def load_thresholds(results_root: str | Path, category: str) -> dict[str, float]:
    p = category_results_dir(results_root, category) / "thresholds.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


def prepare_image(image_path: str | Path, img_size: int = 256):
    pil = Image.open(image_path).convert("RGB")
    tensor = build_eval_transform(img_size)(pil)
    return tensor, pil


def run_inference(
    model: BaseAnomalyModel,
    tensor: torch.Tensor,
) -> tuple[float, np.ndarray]:
    batch = tensor.unsqueeze(0)
    scores, maps = model.predict(batch)
    return float(scores[0]), maps[0, 0]


def verdict(score: float, threshold: Optional[float]) -> str:
    if threshold is None:
        return "UNKNOWN"
    return "ANOMALY" if score > threshold else "NORMAL"

"""
anodet.training.runner


End-to-end training entry point used by both the CLI and the Streamlit
application. Wraps dataset construction, model construction, training,
and checkpoint saving into a single ``train_category`` call.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Optional

import torch
from torch.utils.data import DataLoader

from ..data import GenericTrainDataset
from ..models import BaseAnomalyModel, build_model, CHECKPOINT_FILENAMES
from ..models.base import ProgressCallback
from ..utils.paths import category_checkpoint_dir, category_dataset_dir


def _make_loader(
    data_path: str | Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    ds = GenericTrainDataset(data_path, img_size=img_size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(num_workers > 0),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )


def train_one_model(
    model_name: str,
    data_path: str | Path,
    ckpt_dir: str | Path,
    img_size: int = 256,
    batch_size: int = 8,
    num_workers: int = 4,
    epochs: int = 50,
    device: str = "cuda",
    progress: Optional[ProgressCallback] = None,
    **model_kwargs,
) -> tuple[BaseAnomalyModel, Path, float]:
    """Train a single model. Returns (model, ckpt_path, elapsed_seconds)."""
    loader = _make_loader(data_path, img_size, batch_size, num_workers)
    model = build_model(model_name, device=device, img_size=img_size, **model_kwargs)

    t0 = time.time()
    model.fit(loader, progress=progress, epochs=epochs)
    elapsed = time.time() - t0

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ckpt_dir / CHECKPOINT_FILENAMES[model.name]
    model.save(out_path)
    return model, out_path, elapsed


def train_category(
    data_root: str | Path,
    category: str,
    ckpt_root: str | Path,
    models: Iterable[str] = ("padim", "patchcore", "efficientad"),
    img_size: int = 256,
    batch_size: int = 8,
    num_workers: int = 4,
    epochs: int = 50,
    device: str = "cuda",
    progress: Optional[ProgressCallback] = None,
    **model_kwargs,
) -> dict:
    data_path = category_dataset_dir(data_root, category)
    ckpt_dir  = category_checkpoint_dir(ckpt_root, category)

    summary: dict = {"category": category, "models": {}}
    models = list(models)

    for i, m in enumerate(models):
        if progress is not None:
            progress(i, len(models), f"Starting {m}")

        def step_progress(s, t, msg, _i=i, _total=len(models)):
            if progress is not None:
                progress(_i + (s / max(t, 1)), _total, f"{m}: {msg}")

        model, ckpt_path, elapsed = train_one_model(
            m, data_path, ckpt_dir,
            img_size=img_size, batch_size=batch_size,
            num_workers=num_workers, epochs=epochs,
            device=device, progress=step_progress,
            **model_kwargs,
        )
        summary["models"][model.name] = {
            "checkpoint": str(ckpt_path),
            "elapsed_seconds": round(elapsed, 2),
            "state": model.state_summary(),
        }
        print(f"  {model.name} done in {elapsed:.1f}s -> {ckpt_path}")

    if progress is not None:
        progress(len(models), len(models), "All models trained")
    return summary

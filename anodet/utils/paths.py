"""
anodet.utils.paths


Single source of truth for project paths. Each category gets its own
checkpoint and results subfolder so multiple datasets coexist.
"""

from __future__ import annotations

from pathlib import Path


def category_dataset_dir(data_root: str | Path, category: str) -> Path:
    return Path(data_root) / category


def category_checkpoint_dir(ckpt_root: str | Path, category: str) -> Path:
    p = Path(ckpt_root) / category
    p.mkdir(parents=True, exist_ok=True)
    return p


def category_results_dir(results_root: str | Path, category: str) -> Path:
    p = Path(results_root) / category
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_categories(ckpt_root: str | Path) -> list[str]:
    """Categories that have at least one trained model."""
    root = Path(ckpt_root)
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and any(p.iterdir()))

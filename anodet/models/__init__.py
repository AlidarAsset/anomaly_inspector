"""Anomaly detection models with a unified interface."""

from .base import BaseAnomalyModel
from .patchcore import PatchCore
from .efficientad import EfficientAD
from .padim import PaDiM


MODEL_REGISTRY = {
    "patchcore":   PatchCore,
    "efficientad": EfficientAD,
    "padim":       PaDiM,
}


def build_model(name: str, **kwargs) -> BaseAnomalyModel:
    """Factory: ``build_model('padim', img_size=256)`` -> PaDiM instance."""
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {name}. Available: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[key](**kwargs)


CHECKPOINT_FILENAMES = {
    "PatchCore":   "patchcore.pkl",
    "EfficientAD": "efficientad.pt",
    "PaDiM":       "padim.pkl",
}


__all__ = [
    "BaseAnomalyModel",
    "PatchCore",
    "EfficientAD",
    "PaDiM",
    "MODEL_REGISTRY",
    "build_model",
    "CHECKPOINT_FILENAMES",
]

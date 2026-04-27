"""
anodet.models.base


Abstract base class that defines the unified interface every anomaly
detection model in the package must implement.

Having a single contract for all models lets the rest of the system —
training runner, evaluation, Streamlit application, single-image
inference — treat any model interchangeably.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader


ProgressCallback = Callable[[int, int, str], None]


class BaseAnomalyModel(ABC):
    """
    Abstract interface implemented by PatchCore, EfficientAD, and PaDiM.

    The four-method contract is:
      fit(loader, progress=...)         -> trains / fits the model
      predict(images)                   -> (image_scores, anomaly_maps)
      save(path)                        -> serialises to disk
      load(path)                        -> restores from disk

    Models also expose `name` and `device` properties used for logging.
    """

    name: str = "BaseAnomalyModel"

    def __init__(self, device: str = "cuda", img_size: int = 256):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.img_size = img_size

    @abstractmethod
    def fit(
        self,
        train_loader: DataLoader,
        progress: Optional[ProgressCallback] = None,
        **kwargs,
    ) -> None:
        """
        Train / fit the model on a loader of normal images.

        Parameters
        ----------
        train_loader : DataLoader
            Yields image tensors of shape ``[B, 3, H, W]`` or ``(image,)``
            tuples.
        progress : optional callable
            Called with ``(current_step, total_steps, message)``. Used by
            the Streamlit UI to draw a live progress bar.
        kwargs :
            Method-specific options forwarded by the runner.
        """

    @abstractmethod
    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on a batch of images.

        Parameters
        ----------
        images : torch.Tensor of shape [B, 3, H, W]

        Returns
        -------
        image_scores : np.ndarray of shape [B]
        anomaly_maps : np.ndarray of shape [B, 1, H, W]
        """

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Serialise the fitted model to disk."""

    @abstractmethod
    def load(self, path: str | Path) -> None:
        """Restore a previously serialised model from disk."""

    
    # Optional hooks
    

    def state_summary(self) -> dict:
        """
        Return a JSON-serialisable summary of the model state. Used by the
        evaluation report and the Streamlit UI to display per-model
        metadata such as backbone, parameter count, memory footprint.
        """
        return {"name": self.name, "img_size": self.img_size,
                "device": str(self.device)}

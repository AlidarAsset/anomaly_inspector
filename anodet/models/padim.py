"""
anodet.models.padim


PaDiM (Defard et al., ICPR 2021). At each spatial position the
distribution of pretrained patch features over the training set is
modelled as a multivariate Gaussian. Anomaly score is the Mahalanobis
distance from that Gaussian.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import (
    resnet18, ResNet18_Weights,
    wide_resnet50_2, Wide_ResNet50_2_Weights,
)
from tqdm import tqdm

from .base import BaseAnomalyModel, ProgressCallback


class PaDiM(BaseAnomalyModel):
    name = "PaDiM"

    def __init__(
        self,
        backbone: str = "resnet18",
        layers: tuple[str, ...] = ("layer1", "layer2", "layer3"),
        d_reduced: int = 100,
        device: str = "cuda",
        img_size: int = 256,
    ):
        super().__init__(device=device, img_size=img_size)
        self.layers = list(layers)
        self.d_reduced = d_reduced
        self.backbone_name = backbone

        self.mean: Optional[torch.Tensor] = None
        self.cov_inv: Optional[torch.Tensor] = None
        self.idx_select: Optional[torch.Tensor] = None
        self.feature_size: Optional[tuple[int, int]] = None

        self._build_backbone(backbone)
        print(f"[PaDiM] device={self.device} backbone={backbone}")

    

    def _build_backbone(self, backbone: str) -> None:
        if backbone == "resnet18":
            model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            channels = {"layer1": 64, "layer2": 128, "layer3": 256}
        elif backbone == "wide_resnet50":
            model = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
            channels = {"layer1": 256, "layer2": 512, "layer3": 1024}
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.total_channels = sum(channels[l] for l in self.layers)

        rng = np.random.default_rng(seed=42)
        idx = rng.choice(self.total_channels, self.d_reduced, replace=False)
        self.idx_select = torch.tensor(idx, dtype=torch.long).to(self.device)

        self.features: dict[str, torch.Tensor] = {}
        self.hooks = []

        def make_hook(name):
            def _hook(_m, _i, output):
                self.features[name] = output
            return _hook

        for name, module in model.named_modules():
            if name in self.layers:
                self.hooks.append(module.register_forward_hook(make_hook(name)))

        self.model = model.to(self.device)
        self.model.eval()

    

    def _extract(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.features = {}
            _ = self.model(x)

        target = self.features[self.layers[0]].shape[-2:]
        maps = []
        for name in self.layers:
            f = self.features[name]
            if f.shape[-2:] != target:
                f = F.interpolate(f, size=target, mode="bilinear", align_corners=False)
            maps.append(f)
        combined = torch.cat(maps, dim=1)
        combined = combined[:, self.idx_select, :, :]
        self.feature_size = combined.shape[-2:]
        return combined

    

    def fit(
        self,
        train_loader: DataLoader,
        progress: Optional[ProgressCallback] = None,
        **kwargs,
    ) -> None:
        feats: list[torch.Tensor] = []
        total = len(train_loader)

        for i, batch in enumerate(tqdm(train_loader, desc="[PaDiM] features")):
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            x = x.to(self.device)
            feats.append(self._extract(x).cpu())
            if progress is not None:
                progress(i + 1, total + 2, "Extracting features")

        all_feats = torch.cat(feats, dim=0)
        N, C, h, w = all_feats.shape
        feats_flat = all_feats.permute(1, 0, 2, 3).reshape(C, N, h * w)
        mean = feats_flat.mean(dim=1)

        if progress is not None:
            progress(total + 1, total + 2, "Computing covariance matrices")

        cov = torch.zeros(h * w, C, C)
        I = torch.eye(C) * 0.01
        for p in tqdm(range(h * w), desc="[PaDiM] covariance"):
            x_p = feats_flat[:, :, p]
            x_c = x_p - x_p.mean(dim=1, keepdim=True)
            cov[p] = (x_c @ x_c.T) / (N - 1) + I

        if progress is not None:
            progress(total + 2, total + 2, "Inverting covariances")

        cov_inv = torch.linalg.inv(cov)
        self.mean = mean.to(self.device)
        self.cov_inv = cov_inv.to(self.device)

    

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        x = images.to(self.device)
        feats = self._extract(x)
        B, C, h, w = feats.shape
        f = feats.reshape(B, C, h * w)
        delta = f - self.mean.unsqueeze(0)

        delta_perm = delta.permute(2, 0, 1)
        intermediate = torch.bmm(delta_perm, self.cov_inv)
        sq = (intermediate * delta_perm).sum(dim=2).T
        dist = torch.sqrt(torch.clamp(sq, min=0))
        score = dist.reshape(B, 1, h, w)

        anomaly_maps = F.interpolate(
            score, size=(self.img_size, self.img_size),
            mode="bilinear", align_corners=False,
        )
        anomaly_maps = F.avg_pool2d(anomaly_maps, kernel_size=5, stride=1, padding=2)
        image_scores = anomaly_maps.reshape(B, -1).max(dim=1).values
        return image_scores.cpu().numpy(), anomaly_maps.cpu().numpy()

   

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "backbone":     self.backbone_name,
            "layers":       self.layers,
            "d_reduced":    self.d_reduced,
            "img_size":     self.img_size,
            "mean":         self.mean.cpu(),
            "cov_inv":      self.cov_inv.cpu(),
            "idx_select":   self.idx_select.cpu(),
            "feature_size": self.feature_size,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        print(f"[PaDiM] saved -> {path}")

    def load(self, path: str | Path) -> None:
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.backbone_name = state["backbone"]
        self.layers        = state["layers"]
        self.d_reduced     = state["d_reduced"]
        self.img_size      = state["img_size"]
        self.feature_size  = state["feature_size"]
        self.mean          = state["mean"].to(self.device)
        self.cov_inv       = state["cov_inv"].to(self.device)
        self.idx_select    = state["idx_select"].to(self.device)
        print(f"[PaDiM] loaded <- {path}")

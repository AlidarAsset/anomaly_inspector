"""
anodet.models.patchcore


PatchCore (Roth et al., CVPR 2022). A pretrained backbone produces patch
features; a coreset of those features is stored as a memory bank; at
test time the anomaly score is the distance to the nearest neighbour in
that bank.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights
from tqdm import tqdm

from .base import BaseAnomalyModel, ProgressCallback


class PatchCore(BaseAnomalyModel):
    """PatchCore with greedy coreset subsampling and GPU-resident search."""

    name = "PatchCore"

    def __init__(
        self,
        backbone: str = "wide_resnet50",
        layers: tuple[str, ...] = ("layer2", "layer3"),
        patch_size: int = 3,
        coreset_ratio: float = 0.10,
        device: str = "cuda",
        img_size: int = 256,
    ):
        super().__init__(device=device, img_size=img_size)
        self.layers = list(layers)
        self.patch_size = patch_size
        self.coreset_ratio = coreset_ratio
        self.backbone_name = backbone

        self.memory_bank: Optional[np.ndarray] = None
        self.memory_bank_gpu: Optional[torch.Tensor] = None
        self.feature_map_size: Optional[Tuple[int, int]] = None

        self._build_backbone(backbone)
        print(f"[PatchCore] device={self.device} backbone={backbone}")

    

    def _build_backbone(self, backbone: str) -> None:
        if backbone == "wide_resnet50":
            model = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.features: dict[str, torch.Tensor] = {}
        self.hooks = []

        def make_hook(name):
            def _hook(_module, _input, output):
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

        target_size = self.features[self.layers[0]].shape[-2:]
        maps = []
        for name in self.layers:
            f = self.features[name]
            if f.shape[-2:] != target_size:
                f = F.interpolate(f, size=target_size, mode="bilinear",
                                  align_corners=False)
            maps.append(f)

        combined = torch.cat(maps, dim=1)
        if self.patch_size > 1:
            combined = F.avg_pool2d(combined, kernel_size=self.patch_size,
                                    stride=1, padding=self.patch_size // 2)
        combined = F.normalize(combined, p=2, dim=1)
        self.feature_map_size = combined.shape[-2:]
        return combined

    

    @staticmethod
    def _greedy_coreset(features: np.ndarray, ratio: float) -> np.ndarray:
        n = len(features)
        k = max(1, int(n * ratio))
        rng = np.random.default_rng(42)
        selected = [int(rng.integers(n))]
        min_dists = np.full(n, np.inf, dtype=np.float32)

        for _ in tqdm(range(k - 1), desc="  coreset", leave=False):
            last = features[selected[-1]]
            dists = np.linalg.norm(features - last, axis=1)
            min_dists = np.minimum(min_dists, dists)
            selected.append(int(np.argmax(min_dists)))

        return features[selected]

    

    def fit(
        self,
        train_loader: DataLoader,
        progress: Optional[ProgressCallback] = None,
        **kwargs,
    ) -> None:
        all_patches: list[np.ndarray] = []
        total = len(train_loader)
        for i, batch in enumerate(tqdm(train_loader, desc="[PatchCore] features")):
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            x = x.to(self.device)
            feats = self._extract(x)
            all_patches.append(
                feats.permute(0, 2, 3, 1)
                     .reshape(-1, feats.shape[1])
                     .cpu().numpy()
            )
            if progress is not None:
                progress(i + 1, total, "Extracting patch features")

        bank = np.concatenate(all_patches, axis=0).astype(np.float32)
        print(f"[PatchCore] patches before coreset: {len(bank):,}")

        if progress is not None:
            progress(total, total, "Greedy coreset subsampling")

        self.memory_bank = self._greedy_coreset(bank, self.coreset_ratio)
        print(f"[PatchCore] memory bank size: {len(self.memory_bank):,}")
        self._cache_bank_on_gpu()

    def _cache_bank_on_gpu(self) -> None:
        self.memory_bank_gpu = torch.tensor(
            self.memory_bank, dtype=torch.float32
        ).to(self.device)

    

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        x = images.to(self.device)
        feats = self._extract(x)
        B, C, h, w = feats.shape
        patches = feats.permute(0, 2, 3, 1).reshape(-1, C)

        memory = self.memory_bank_gpu
        chunk = 2048
        nn_dists = []
        for i in range(0, len(patches), chunk):
            q = patches[i:i + chunk]
            d = torch.cdist(q.unsqueeze(0), memory.unsqueeze(0))[0]
            nn_dists.append(d.min(dim=1).values)
        nn_dists = torch.cat(nn_dists)

        score_map = nn_dists.reshape(B, 1, h, w)
        anomaly_maps = F.interpolate(
            score_map, size=(self.img_size, self.img_size),
            mode="bilinear", align_corners=False,
        )
        image_scores = anomaly_maps.reshape(B, -1).max(dim=1).values

        return image_scores.cpu().numpy(), anomaly_maps.cpu().numpy()

    

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "memory_bank":      self.memory_bank,
                "feature_map_size": self.feature_map_size,
                "coreset_ratio":    self.coreset_ratio,
                "img_size":         self.img_size,
                "backbone":         self.backbone_name,
                "layers":           self.layers,
            }, f)
        print(f"[PatchCore] saved -> {path}")

    def load(self, path: str | Path) -> None:
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.memory_bank      = state["memory_bank"]
        self.feature_map_size = state["feature_map_size"]
        self.coreset_ratio    = state["coreset_ratio"]
        self.img_size         = state["img_size"]
        self._cache_bank_on_gpu()
        print(f"[PatchCore] loaded <- {path}  "
              f"(memory bank: {len(self.memory_bank):,})")

    def state_summary(self) -> dict:
        return {
            **super().state_summary(),
            "backbone":       self.backbone_name,
            "layers":         self.layers,
            "coreset_ratio":  self.coreset_ratio,
            "memory_bank":    int(0 if self.memory_bank is None else len(self.memory_bank)),
        }

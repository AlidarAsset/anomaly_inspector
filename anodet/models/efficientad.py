"""
anodet.models.efficientad


EfficientAD (Batzner et al., WACV 2024). Lightweight Patch Description
Network used as both teacher and student, supplemented by an
autoencoder branch that captures global / logical anomalies that
patch-level distillation misses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .base import BaseAnomalyModel, ProgressCallback



# Building blocks


class PatchDescriptionNetwork(nn.Module):
    """
    Lightweight four-layer CNN. Each output spatial location describes a
    33x33 receptive field, hence the name patch-description network.
    """

    def __init__(self, out_channels: int = 384):
        super().__init__()
        self.conv1   = nn.Conv2d(3,   128, kernel_size=4, stride=1, padding=3)
        self.conv2   = nn.Conv2d(128, 256, kernel_size=4, stride=1, padding=3)
        self.conv3   = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv4   = nn.Conv2d(256, out_channels, kernel_size=4, stride=1, padding=0)
        self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2, padding=1)
        self.bn      = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = self.avgpool(x)
        x = F.relu(self.conv2(x))
        x = self.avgpool(x)
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        return self.bn(x)


class AnomalyAutoencoder(nn.Module):
    """Encoder-decoder over the teacher feature space (global branch)."""

    def __init__(self, channels: int = 384):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(channels, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 64,  3, padding=1), nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(64,  32,  3, padding=1), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(32, 64, kernel_size=2, stride=2), nn.ReLU(),
            nn.Conv2d(64,  128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))



# Model


class EfficientAD(BaseAnomalyModel):
    name = "EfficientAD"

    def __init__(
        self,
        out_channels: int = 384,
        device: str = "cuda",
        img_size: int = 256,
        lr: float = 1e-4,
        use_autoencoder: bool = True,
    ):
        super().__init__(device=device, img_size=img_size)
        self.lr = lr
        self.use_autoencoder = use_autoencoder
        self.out_channels = out_channels

        self.teacher = PatchDescriptionNetwork(out_channels).to(self.device)
        self._init_teacher()
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

        self.student = PatchDescriptionNetwork(out_channels).to(self.device)
        if use_autoencoder:
            self.autoencoder = AnomalyAutoencoder(out_channels).to(self.device)

        self.teacher_mean: Optional[torch.Tensor] = None
        self.teacher_std:  Optional[torch.Tensor] = None
        print(f"[EfficientAD] device={self.device}")

    def _init_teacher(self) -> None:
        for m in self.teacher.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    

    def _compute_teacher_stats(self, loader: DataLoader) -> None:
        feats = []
        with torch.no_grad():
            for batch in loader:
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                feats.append(self.teacher(x.to(self.device)))
        f = torch.cat(feats, dim=0)
        self.teacher_mean = f.mean(dim=(0, 2, 3), keepdim=True)
        self.teacher_std  = f.std(dim=(0, 2, 3), keepdim=True)

    

    def fit(
        self,
        train_loader: DataLoader,
        progress: Optional[ProgressCallback] = None,
        epochs: int = 50,
        **kwargs,
    ) -> None:
        params = list(self.student.parameters())
        if self.use_autoencoder:
            params += list(self.autoencoder.parameters())
        opt = torch.optim.Adam(params, lr=self.lr)

        if progress is not None:
            progress(0, epochs, "Computing teacher statistics")
        self._compute_teacher_stats(train_loader)

        self.student.train()
        if self.use_autoencoder:
            self.autoencoder.train()

        for epoch in range(epochs):
            running = 0.0
            for batch in train_loader:
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                x = x.to(self.device)

                with torch.no_grad():
                    t = self.teacher(x)
                    t = (t - self.teacher_mean) / (self.teacher_std + 1e-8)

                s = self.student(x)
                loss = F.mse_loss(s, t)
                if self.use_autoencoder:
                    ae = self.autoencoder(t.detach())
                    loss = loss + F.mse_loss(ae, t.detach())

                opt.zero_grad()
                loss.backward()
                opt.step()
                running += loss.item()

            avg = running / max(len(train_loader), 1)
            if progress is not None:
                progress(epoch + 1, epochs, f"Epoch {epoch + 1}/{epochs}  loss={avg:.4f}")
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"[EfficientAD] epoch {epoch + 1:3d}/{epochs}  loss={avg:.6f}")

        self.student.eval()
        if self.use_autoencoder:
            self.autoencoder.eval()

    

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        x = images.to(self.device)
        t = self.teacher(x)
        t = (t - self.teacher_mean) / (self.teacher_std + 1e-8)
        s = self.student(x)

        st_map = (s - t).pow(2).mean(dim=1, keepdim=True)
        if self.use_autoencoder:
            ae = self.autoencoder(t)
            ae_map = (ae - t).pow(2).mean(dim=1, keepdim=True)
            score_map = (st_map + ae_map) / 2.0
        else:
            score_map = st_map

        anomaly_maps = F.interpolate(
            score_map, size=(self.img_size, self.img_size),
            mode="bilinear", align_corners=False,
        )
        image_scores = anomaly_maps.reshape(len(x), -1).max(dim=1).values
        return image_scores.cpu().numpy(), anomaly_maps.cpu().numpy()

   

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "student":       self.student.state_dict(),
            "teacher_mean":  self.teacher_mean.cpu() if self.teacher_mean is not None else None,
            "teacher_std":   self.teacher_std.cpu()  if self.teacher_std  is not None else None,
            "img_size":      self.img_size,
            "out_channels":  self.out_channels,
            "use_autoencoder": self.use_autoencoder,
        }
        if self.use_autoencoder:
            state["autoencoder"] = self.autoencoder.state_dict()
        torch.save(state, path)
        print(f"[EfficientAD] saved -> {path}")

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu")
        self.student.load_state_dict(state["student"])
        self.img_size = state["img_size"]
        self.teacher_mean = (state["teacher_mean"].to(self.device)
                             if state.get("teacher_mean") is not None else None)
        self.teacher_std = (state["teacher_std"].to(self.device)
                            if state.get("teacher_std")  is not None else None)
        if self.use_autoencoder and "autoencoder" in state:
            self.autoencoder.load_state_dict(state["autoencoder"])
        self.student.eval()
        if self.use_autoencoder:
            self.autoencoder.eval()
        print(f"[EfficientAD] loaded <- {path}")

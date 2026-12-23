"""Patch-memory anomaly detector (PatchCore-style) trained on defect-free products only.

Fit: collect patch features from conforming crops (only patches on or next to the product), keep a greedy k-centre
subset (the "memory bank"). Score: each patch of a new crop gets its distance to the nearest memory patch; the
distance map, upsampled and smoothed, is the anomaly map; the crop's score is its maximum inside the product area.

No defect examples are needed, which is the point: on a real line they are rare, varied and arrive late.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .features import ResNetFeatures

DILATE_PX = 6
SMOOTH_SIGMA = 2.0


def _coreset(x: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """Greedy k-centre selection in a random 64-d projection."""
    if n >= len(x):
        return torch.arange(len(x))
    g = torch.Generator().manual_seed(seed)
    z = x @ torch.randn(x.shape[1], 64, generator=g)
    sel = [int(torch.randint(len(x), (1,), generator=g))]
    d = torch.cdist(z, z[sel[0]][None]).squeeze(1)
    for _ in range(n - 1):
        i = int(torch.argmax(d))
        sel.append(i)
        d = torch.minimum(d, torch.cdist(z, z[i][None]).squeeze(1))
    return torch.tensor(sel)


def _region(masks: np.ndarray, stride: int) -> np.ndarray:
    """Which feature cells lie on or next to the product, from pixel masks (N, H, W) -> (N, h, w) bool."""
    k = np.ones((2 * DILATE_PX + 1, 2 * DILATE_PX + 1), np.uint8)
    out = []
    for m in masks:
        d = cv2.dilate(m.astype(np.uint8), k)
        h, w = d.shape
        cells = d.reshape(h // stride, stride, w // stride, stride).mean(axis=(1, 3))
        out.append(cells > 0.25)
    return np.stack(out)


class PatchMemoryDetector:
    def __init__(self, extractor: ResNetFeatures, coreset_ratio: float = 0.1, max_bank: int = 6000, seed: int = 0):
        self.extractor = extractor
        self.coreset_ratio = coreset_ratio
        self.max_bank = max_bank
        self.seed = seed
        self.bank: torch.Tensor | None = None
        self.n_train_patches = 0

    # ----- training ---------------------------------------------------------------------------------------
    def fit(self, crops: np.ndarray, masks: np.ndarray, batch: int = 32) -> PatchMemoryDetector:
        feats = []
        for i in range(0, len(crops), batch):
            f = self.extractor(crops[i:i + batch])
            reg = _region(masks[i:i + batch], self.extractor.stride)
            feats.append(torch.from_numpy(f[reg]))
        x = torch.cat(feats)
        self.n_train_patches = len(x)
        n = min(self.max_bank, max(int(len(x) * self.coreset_ratio), 256))
        self.bank = x[_coreset(x, n, self.seed)].contiguous()
        return self

    # ----- scoring ----------------------------------------------------------------------------------------
    @torch.no_grad()
    def score(self, crops: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (scores (N,), anomaly maps (N, H, W) at crop resolution; zero outside the product region)."""
        assert self.bank is not None, "fit() first"
        f = torch.from_numpy(self.extractor(crops))
        n, h, w, c = f.shape
        d = torch.cdist(f.reshape(-1, c), self.bank).min(dim=1).values.reshape(n, h, w).numpy()
        region = _region(masks, self.extractor.stride)
        k = np.ones((2 * DILATE_PX + 1, 2 * DILATE_PX + 1), np.uint8)
        maps = np.zeros((n, *masks.shape[1:]), np.float32)
        scores = np.zeros(n, np.float32)
        for i in range(n):
            m = cv2.resize(d[i] * region[i], masks.shape[2:0:-1], interpolation=cv2.INTER_LINEAR)
            m = cv2.GaussianBlur(m, (0, 0), SMOOTH_SIGMA)
            roi = cv2.dilate(masks[i].astype(np.uint8), k) > 0
            m = m * roi
            maps[i] = m
            scores[i] = float(m.max())
        return scores, maps

    # ----- persistence (plain .npz: no pickle, so a model file cannot run code when loaded) -----------------
    def save(self, path: str | Path) -> None:
        assert self.bank is not None
        np.savez_compressed(path, bank=self.bank.numpy(), n_train_patches=self.n_train_patches)

    @classmethod
    def load(cls, path: str | Path, extractor: ResNetFeatures) -> PatchMemoryDetector:
        blob = np.load(path, allow_pickle=False)
        det = cls(extractor)
        det.bank = torch.from_numpy(blob["bank"])
        det.n_train_patches = int(blob["n_train_patches"])
        return det

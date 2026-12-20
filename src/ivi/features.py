"""Patch features from a ResNet-18: layer2 + layer3, locally averaged, concatenated (PatchCore-style)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from pytorchcv.models.resnet import resnet18

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ResNetFeatures:
    """Maps BGR float crops (N, H, W, 3; 0..255) to patch features (N, H/8, W/8, 384)."""

    stride = 8
    dim = 384

    def __init__(self, weights_path: str | None, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.net = resnet18(pretrained=False)
        self.pretrained = weights_path is not None
        if weights_path is not None:
            self.net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.net.eval()

    @torch.no_grad()
    def __call__(self, crops: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(crops[..., ::-1])).permute(0, 3, 1, 2).float() / 255.0
        x = (x - _MEAN) / _STD
        f = self.net.features
        f2 = f.stage2(f.stage1(f.init_block(x)))
        f3 = f.stage3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1).permute(0, 2, 3, 1).contiguous().numpy()

"""Write simulated products as an MVTec-layout dataset (images + pixel masks), so the dataset loader and the
metrics can be tested without the licensed data."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..imageio import write_image
from .conveyor import FRAME_H, FRAME_W, Conveyor, ConveyorConfig
from .product import DEFECT_TYPES

SIZE = 224


def _grab(cfg: ConveyorConfig, n: int, with_masks: bool) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
    """Yield (crop, defect mask or None) for n products, one centred SIZE x SIZE crop each."""
    conv = Conveyor(cfg)
    seen: set[int] = set()
    got = 0
    for img, tr in conv.frames(n * 60 + 400, with_masks=with_masks):
        for it in tr.items:
            if it.item_id in seen or not (SIZE / 2 + 5 < it.x < FRAME_W - SIZE / 2 - 5):
                continue
            seen.add(it.item_id)
            y0 = int(np.clip(round(it.y) - SIZE // 2, 0, FRAME_H - SIZE))
            x0 = int(round(it.x)) - SIZE // 2
            crop = img[y0:y0 + SIZE, x0:x0 + SIZE]
            mask = None
            if with_masks:
                dm = it.defect_mask_frame
                mask = dm[y0:y0 + SIZE, x0:x0 + SIZE] if dm is not None else np.zeros((SIZE, SIZE), bool)
            yield crop, mask
            got += 1
            if got >= n:
                return


def _write(path: Path, img: np.ndarray) -> None:
    write_image(path, img)


def export_mvtec_layout(root: str | Path, category: str = "cheese", n_train: int = 120, n_test_good: int = 40,
                        n_test_per_defect: int = 12, seed: int = 500) -> Path:
    base = Path(root) / category
    for i, (crop, _) in enumerate(_grab(ConveyorConfig(seed=seed, defect_rate=0.0), n_train, False)):
        _write(base / "train" / "good" / f"{i:04d}.png", crop)
    for i, (crop, _) in enumerate(_grab(ConveyorConfig(seed=seed + 1, defect_rate=0.0), n_test_good, False)):
        _write(base / "test" / "good" / f"{i:04d}.png", crop)
    for k, kind in enumerate(DEFECT_TYPES):
        cfg = ConveyorConfig(seed=seed + 10 + k, defect_rate=1.0, defect_kinds=(kind,))
        for i, (crop, mask) in enumerate(_grab(cfg, n_test_per_defect, True)):
            _write(base / "test" / kind / f"{i:04d}.png", crop)
            _write(base / "ground_truth" / kind / f"{i:04d}_mask.png", mask.astype(np.uint8) * 255)
    return base


def export_folder_layout(root: str | Path, n_reference: int = 80, n_defect_per_kind: int = 12, seed: int = 700) -> Path:
    """Write simulated products in the folder-mode layout (reference_samples/, defect_samples/<kind>/), the same
    layout a user fills with photos of their own product."""
    from ..folder import DEFECT_DIR, REFERENCE_DIR
    base = Path(root)
    for i, (crop, _) in enumerate(_grab(ConveyorConfig(seed=seed, defect_rate=0.0), n_reference, False)):
        _write(base / REFERENCE_DIR / f"{i:04d}.png", crop)
    for k, kind in enumerate(DEFECT_TYPES):
        cfg = ConveyorConfig(seed=seed + 10 + k, defect_rate=1.0, defect_kinds=(kind,))
        for i, (crop, _) in enumerate(_grab(cfg, n_defect_per_kind, False)):
            _write(base / DEFECT_DIR / kind / f"{i:04d}.png", crop)
    return base

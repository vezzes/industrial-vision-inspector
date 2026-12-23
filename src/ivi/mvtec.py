"""Evaluate the detector on a dataset in the MVTec AD directory layout:

    <root>/<category>/train/good/*.png
    <root>/<category>/test/good/*.png
    <root>/<category>/test/<defect>/*.png
    <root>/<category>/ground_truth/<defect>/<name>_mask.png

This is the path for real data. MVTec AD itself is licensed CC BY-NC-SA 4.0 and must be downloaded by the user
from the dataset's own page; nothing here downloads or redistributes it. The loader and the metrics are exercised in
the test-suite on a synthetic dataset written in the same layout (`ivi export-synthetic`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .detector import PatchMemoryDetector
from .evaluate import auroc
from .features import ResNetFeatures
from .imageio import read_bgr, read_gray

SIZE = 224


@dataclass
class TestItem:
    path: Path
    kind: str                    # "good" or the defect name
    mask_path: Path | None


def load_category(root: str | Path, category: str) -> tuple[list[Path], list[TestItem]]:
    base = Path(root) / category
    train = sorted((base / "train" / "good").glob("*.png"))
    if not train:
        raise FileNotFoundError(f"no training images in {base / 'train' / 'good'}")
    test: list[TestItem] = []
    for kind_dir in sorted((base / "test").iterdir()):
        if not kind_dir.is_dir():
            continue
        for img in sorted(kind_dir.glob("*.png")):
            mask = None
            if kind_dir.name != "good":
                mask = base / "ground_truth" / kind_dir.name / f"{img.stem}_mask.png"
                if not mask.exists():
                    raise FileNotFoundError(f"missing ground-truth mask {mask}")
            test.append(TestItem(img, kind_dir.name, mask))
    if not any(t.kind == "good" for t in test) or not any(t.kind != "good" for t in test):
        raise ValueError("the test split needs both good and defective images")
    return train, test


def read_image(path: Path, size: int = SIZE) -> np.ndarray:
    img = read_bgr(path)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def read_mask(path: Path | None, size: int = SIZE) -> np.ndarray:
    if path is None:
        return np.zeros((size, size), bool)
    m = read_gray(path)
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) > 0


def evaluate_category(root: str | Path, category: str, weights_path: str | None, coreset_ratio: float = 0.1,
                      max_bank: int = 6000, batch: int = 16, max_train: int | None = None) -> dict:
    train_paths, test = load_category(root, category)
    if max_train:
        train_paths = train_paths[:max_train]
    full = np.ones((SIZE, SIZE), bool)
    ext = ResNetFeatures(weights_path)
    det = PatchMemoryDetector(ext, coreset_ratio, max_bank)
    det.fit(np.stack([read_image(p) for p in train_paths]), np.stack([full] * len(train_paths)))

    scores, maps = [], []
    for i in range(0, len(test), batch):
        imgs = np.stack([read_image(t.path) for t in test[i:i + batch]])
        s, m = det.score(imgs, np.stack([full] * len(imgs)))
        scores.extend(float(x) for x in s)
        maps.extend(m)
    kinds = [t.kind for t in test]
    good = [s for s, k in zip(scores, kinds, strict=True) if k == "good"]
    bad = [s for s, k in zip(scores, kinds, strict=True) if k != "good"]

    # pixel-level AUROC over all pixels of all defective test images (rank-based, on a fixed random subsample)
    rng = np.random.default_rng(0)
    px_s, px_y = [], []
    for t, m in zip(test, maps, strict=True):
        gt = read_mask(t.mask_path)
        idx = rng.choice(gt.size, size=min(4000, gt.size), replace=False)
        px_s.append(m.reshape(-1)[idx])
        px_y.append(gt.reshape(-1)[idx])
    ps, py = np.concatenate(px_s), np.concatenate(px_y)
    pixel_auroc = auroc(list(ps[py]), list(ps[~py])) if py.any() and (~py).any() else float("nan")

    per_kind = {k: auroc([s for s, kk in zip(scores, kinds, strict=True) if kk == k], good)
                for k in sorted(set(kinds) - {"good"})}
    return {"category": category, "train_images": len(train_paths), "test_images": len(test),
            "test_good": len(good), "test_defective": len(bad), "pretrained_backbone": ext.pretrained,
            "image_auroc": auroc(bad, good), "pixel_auroc_subsampled": pixel_auroc, "image_auroc_by_defect": per_kind}


def list_categories(root: str | Path) -> list[str]:
    """Sub-folders of `root` that look like MVTec categories (they hold train/good)."""
    return sorted(d.name for d in Path(root).iterdir() if (d / "train" / "good").is_dir())


def evaluate_all(root: str | Path, weights_path: str | None, max_train: int | None = None,
                 progress=None) -> dict:
    """Run every category found under `root` and average the image-level and pixel-level AUROC. A category that cannot
    be evaluated is recorded with its error and left out of the averages, not silently dropped."""
    cats = list_categories(root)
    if not cats:
        raise FileNotFoundError(f"no MVTec-style categories (folders with train/good) found in {root}")
    out: dict = {"categories": {}, "errors": {}}
    for c in cats:
        if progress:
            progress(f"category {c}")
        try:
            out["categories"][c] = evaluate_category(root, c, weights_path, max_train=max_train)
        except (FileNotFoundError, ValueError, OSError) as e:
            out["errors"][c] = str(e)
    ok = out["categories"].values()
    if ok:
        out["mean_image_auroc"] = float(np.mean([r["image_auroc"] for r in ok]))
        out["mean_pixel_auroc_subsampled"] = float(np.mean([r["pixel_auroc_subsampled"] for r in ok]))
    out["n_categories_evaluated"] = len(out["categories"])
    return out


def write(result: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, indent=2))

"""Folder mode: bring your own product.

    my_product/
        reference_samples/     photos of conforming product (the only thing the model learns from)
        defect_samples/        optional: photos of defective product, flat or one sub-folder per kind of defect

No defect photos are needed to train, and none are used for training or for the reject threshold. Defect samples only
measure how much the model catches. The detector is the same patch-memory detector as on the simulated line; nothing in
this module knows about cheese.

Three things are done, in this order, on reference samples:
  * train: the patch memory is built from the "train" part;
  * calibrate: the reject threshold is the (1 - target false-reject rate) quantile of the scores of the "calibration"
    part, which the model has never seen;
  * test (`evaluate_folder` only): a third part, never seen either, measures the false-reject rate that the threshold
    really gives.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .detector import PatchMemoryDetector
from .evaluate import _rate, auroc
from .features import ResNetFeatures
from .imageio import read_bgr, write_image
from .store import evidence_panel

REFERENCE_DIR = "reference_samples"
DEFECT_DIR = "defect_samples"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
MIN_REFERENCE = 10
STRIDE = ResNetFeatures.stride

ROI = tuple[float, float, float, float]
FULL_FRAME: ROI = (0.0, 0.0, 1.0, 1.0)

GUIDE = """Samples for the ivi inspector
=============================

reference_samples/
    Photos of CONFORMING product: no visible defect, normal variation of the product (size, colour, position).
    At least 10 are required; 50 to 200 is a good start. The model learns only from these.

defect_samples/
    Optional. Photos of DEFECTIVE product, either directly in this folder or in one sub-folder per kind of defect
    (for example defect_samples/crack/, defect_samples/mould/). They are never used for training and never used to set
    the threshold: they only measure how many defects the model catches. More is better: with 20 per kind the
    95% interval on recall is still about +-20 points. Start with none if you have none, and add photos as defects
    are found on the line; run eval-folder again to see the updated catch rate.

Taking the photos
    * Same camera, lens, height, lighting and background as on the line where the model will run.
    * Each file is one product (or one fixed field of view). Do not photograph several products per file unless that is
      exactly what the camera sees in production.
    * Do not use consecutive frames of a video of the same product: near-identical photos in training and in the test
      part make the results look better than they are.
    * File types: png, jpg, jpeg, bmp, tif, tiff. Sub-folders inside reference_samples/ are not read.
    * Do not put the same product in both folders.

Commands (run them from the folder that contains this one):
    ivi eval-folder  <this folder>     measure on photos the model has not seen; writes ivi_report/
    ivi fit-folder   <this folder>     build the model to use (writes model/)
    ivi score-folder <new photos> --model <this folder>/model
"""


# ----- discovery ------------------------------------------------------------------------------------------------
def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def init_folder(root: str | Path) -> Path:
    root = Path(root)
    (root / REFERENCE_DIR).mkdir(parents=True, exist_ok=True)
    (root / DEFECT_DIR).mkdir(parents=True, exist_ok=True)
    (root / "README.txt").write_text(GUIDE, encoding="utf-8")
    return root


def discover(root: str | Path) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Returns (reference images, [(defect image, kind)]). Defect kind is the sub-folder name, or "defect"."""
    root = Path(root)
    ref_dir = root / REFERENCE_DIR
    if not ref_dir.is_dir():
        raise FileNotFoundError(f"expected a folder {REFERENCE_DIR!r} inside {root} (run `ivi init-folder {root}` to "
                                f"create the layout)")
    reference = list_images(ref_dir)
    if len(reference) < MIN_REFERENCE:
        raise ValueError(f"{ref_dir} holds {len(reference)} images; at least {MIN_REFERENCE} are required "
                         f"(50 to 200 recommended)")
    defects: list[tuple[Path, str]] = []
    d_dir = root / DEFECT_DIR
    if d_dir.is_dir():
        defects += [(p, "defect") for p in list_images(d_dir)]
        for sub in sorted(x for x in d_dir.iterdir() if x.is_dir()):
            defects += [(p, sub.name) for p in list_images(sub)]
    return reference, defects


def parse_roi(text: str | None) -> ROI:
    if not text:
        return FULL_FRAME
    try:
        x0, y0, x1, y1 = (float(v) for v in text.split(","))
    except ValueError as e:
        raise ValueError("roi must be four numbers x0,y0,x1,y1 (fractions of the image, e.g. 0.1,0.1,0.9,0.9)") from e
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("roi needs 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return (x0, y0, x1, y1)


# ----- pre-processing ---------------------------------------------------------------------------------------------
def _box(h: int, w: int, roi: ROI) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = roi
    return int(round(y0 * h)), int(round(y1 * h)), int(round(x0 * w)), int(round(x1 * w))


@dataclass(frozen=True)
class Prep:
    """Crop to the region of interest, resize to a fixed size (a multiple of the feature stride), BGR float32."""
    width: int
    height: int
    roi: ROI = FULL_FRAME

    def __post_init__(self):
        if self.width % STRIDE or self.height % STRIDE:
            raise ValueError(f"width and height must be multiples of {STRIDE}")

    def __call__(self, img: np.ndarray) -> np.ndarray:
        ya, yb, xa, xb = _box(*img.shape[:2], self.roi)
        crop = img[ya:yb, xa:xb]
        if crop.size == 0:
            raise ValueError("the region of interest is empty for this image")
        return cv2.resize(crop, (self.width, self.height), interpolation=cv2.INTER_AREA).astype(np.float32)


def pick_prep(paths: list[Path], longer_side: int, roi: ROI, warnings: list[str]) -> Prep:
    """Output size from the median shape of up to 20 reference images: the longer side is `longer_side` pixels."""
    shapes = []
    for p in paths[:20]:
        h, w = read_bgr(p).shape[:2]
        ya, yb, xa, xb = _box(h, w, roi)
        shapes.append((yb - ya, xb - xa))
    h, w = (float(np.median([s[i] for s in shapes])) for i in (0, 1))
    if h < 16 or w < 16:
        raise ValueError(f"the images are too small after cropping ({int(w)} x {int(h)} px)")
    aspects = [s[1] / s[0] for s in shapes]
    if max(aspects) / min(aspects) > 1.1:
        warnings.append("reference images have different aspect ratios; each is stretched to one common size")
    scale = longer_side / max(h, w)
    return Prep(max(STRIDE * 4, round(w * scale / STRIDE) * STRIDE), max(STRIDE * 4, round(h * scale / STRIDE) * STRIDE), roi)


def load_prepared(paths: list[Path], prep: Prep) -> np.ndarray:
    return np.stack([prep(read_bgr(p)) for p in paths])


# ----- the model ------------------------------------------------------------------------------------------------
@dataclass
class FolderModel:
    detector: PatchMemoryDetector
    prep: Prep
    threshold: float
    meta: dict

    def score_prepared(self, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        masks = np.ones(imgs.shape[:3], bool)
        return self.detector.score(imgs, masks)

    def iter_scores(self, paths: list[Path], batch: int = 16, want_maps: bool = False
                    ) -> Iterator[tuple[Path, float, np.ndarray, np.ndarray | None]]:
        """Yields (path, score, prepared image, anomaly map or None) in order, reading `batch` files at a time."""
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            imgs = load_prepared(chunk, self.prep)
            scores, maps = self.score_prepared(imgs)
            for j, p in enumerate(chunk):
                yield p, float(scores[j]), imgs[j], (maps[j] if want_maps else None)

    def scores(self, paths: list[Path], batch: int = 16) -> list[float]:
        return [s for _, s, _, _ in self.iter_scores(paths, batch)]

    def verdict(self, score: float) -> str:
        return "reject" if score > self.threshold else "pass"

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.detector.save(d / "memory.npz")
        meta = {**self.meta, "kind": "folder", "version": __version__, "threshold": self.threshold,
                "width": self.prep.width, "height": self.prep.height, "roi": list(self.prep.roi),
                "pretrained_backbone": self.detector.extractor.pretrained}
        (d / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path, extractor: ResNetFeatures) -> FolderModel:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("kind") != "folder":
            raise ValueError(f"{d} is not a folder-mode model (it was made by `ivi train`; use `ivi run` with it)")
        if bool(meta.get("pretrained_backbone")) != bool(extractor.pretrained):
            raise ValueError("this model was trained with " + ("pretrained" if meta.get("pretrained_backbone") else "random")
                             + " backbone weights but the extractor given is not the same kind; scores would be meaningless")
        prep = Prep(int(meta["width"]), int(meta["height"]), tuple(meta["roi"]))
        det = PatchMemoryDetector.load(d / "memory.npz", extractor)
        return cls(det, prep, float(meta["threshold"]), meta)


def split_reference(paths: list[Path], cal_frac: float, test_frac: float, seed: int
                    ) -> tuple[list[Path], list[Path], list[Path]]:
    """Random, reproducible split into (train, calibration, test); calibration and test get at least one image each
    when their share is above zero."""
    if cal_frac <= 0 or test_frac < 0 or cal_frac + test_frac > 0.8:
        raise ValueError("need cal_frac > 0, test_frac >= 0 and cal_frac + test_frac <= 0.8")
    n = len(paths)
    order = np.random.default_rng(seed).permutation(n)
    n_cal = max(1, round(n * cal_frac))
    n_test = max(1, round(n * test_frac)) if test_frac > 0 else 0
    def pick(idx) -> list[Path]:
        return [paths[i] for i in idx]

    return pick(order[n_cal + n_test:]), pick(order[:n_cal]), pick(order[n_cal:n_cal + n_test])


def calibrate(cal_scores: list[float], target_frr: float) -> float:
    """Threshold = the (1 - target) quantile of the calibration scores, rounded up to an observed score."""
    if not 0 < target_frr < 1:
        raise ValueError("target false-reject rate must be between 0 and 1")
    return float(np.quantile(np.asarray(cal_scores), 1.0 - target_frr, method="higher"))


def _calibration_warnings(n_cal: int, target_frr: float, warnings: list[str]) -> None:
    need = math.ceil(1.0 / target_frr)
    if n_cal < need:
        warnings.append(f"only {n_cal} calibration images: a {target_frr:.1%} false-reject target needs about {need} to "
                        f"be resolved, so the threshold is the highest calibration score and the real false-reject "
                        f"rate on new product can be higher than the target")


def build_model(train: list[Path], cal: list[Path], extractor: ResNetFeatures, *, size: int = 256,
                roi: ROI = FULL_FRAME, target_frr: float = 0.01, coreset_ratio: float = 0.1, max_bank: int = 6000,
                max_train: int = 300, seed: int = 0, warnings: list[str] | None = None,
                progress: Callable[[str], None] | None = None) -> FolderModel:
    warnings = warnings if warnings is not None else []
    say = progress or (lambda _m: None)
    if len(train) > max_train:
        keep = np.random.default_rng(seed + 1).permutation(len(train))[:max_train]
        warnings.append(f"{len(train)} training images; a random {max_train} were used (raise --max-train to use more)")
        train = [train[i] for i in sorted(keep)]
    prep = pick_prep(train, size, roi, warnings)
    say(f"image size {prep.width} x {prep.height}; reading {len(train)} training images")
    detector = PatchMemoryDetector(extractor, coreset_ratio, max_bank, seed)
    imgs = load_prepared(train, prep)
    say("building the patch memory")
    detector.fit(imgs, np.ones(imgs.shape[:3], bool))
    del imgs
    model = FolderModel(detector, prep, float("inf"), {})
    say(f"calibrating on {len(cal)} images the model has not seen")
    cal_scores = model.scores(cal)
    model.threshold = calibrate(cal_scores, target_frr)
    _calibration_warnings(len(cal), target_frr, warnings)
    model.meta = {"target_false_reject": target_frr, "n_train": len(train), "n_calibration": len(cal),
                  "cal_score_max": float(max(cal_scores)), "cal_score_median": float(np.median(cal_scores)),
                  "bank_size": int(detector.bank.shape[0]), "seed": seed, "warnings": list(warnings)}
    return model


# ----- reports ----------------------------------------------------------------------------------------------------
def _clean(x):
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _recall_block(scores: list[float], thr: float) -> dict:
    return _rate(sum(s > thr for s in scores), len(scores))


def write_evidence(model: FolderModel, items: list[tuple[Path, str]], out_dir: Path) -> list[str]:
    """Panels (image + where the detector looked) for the given (path, tag) pairs; returns the written file names."""
    names = []
    paths = [p for p, _ in items]
    tags = {p: t for p, t in items}
    for rank, (p, score, img, amap) in enumerate(model.iter_scores(paths, want_maps=True), 1):
        name = f"{rank:02d}_{tags[p]}_{p.stem}.png"
        write_image(out_dir / name, evidence_panel(img, amap, score, model.threshold))
        names.append(name)
    return names


def evaluate_folder(root: str | Path, extractor: ResNetFeatures, out_dir: str | Path | None = None, *,
                    size: int = 256, roi: ROI = FULL_FRAME, train_frac: float = 0.6, cal_frac: float = 0.2,
                    target_frr: float = 0.01, coreset_ratio: float = 0.1, max_bank: int = 6000, max_train: int = 300,
                    seed: int = 0, evidence_top: int = 8, progress: Callable[[str], None] | None = None) -> dict:
    """Train on part of the reference samples, calibrate on a second part, and measure on a third part plus every
    defect sample. Nothing used for measuring was used for training or for the threshold."""
    root = Path(root)
    say = progress or (lambda _m: None)
    reference, defects = discover(root)
    warnings: list[str] = []
    test_frac = 1.0 - train_frac - cal_frac
    if test_frac <= 0.01:
        raise ValueError("train_frac + cal_frac must leave some reference images for testing")
    train, cal, test = split_reference(reference, cal_frac, test_frac, seed)
    model = build_model(train, cal, extractor, size=size, roi=roi, target_frr=target_frr, coreset_ratio=coreset_ratio,
                        max_bank=max_bank, max_train=max_train, seed=seed, warnings=warnings, progress=say)
    thr = model.threshold

    say(f"scoring {len(test)} held-out reference images and {len(defects)} defect samples")
    ref_scores = model.scores(test)
    def_scores = model.scores([p for p, _ in defects])
    kinds = [k for _, k in defects]

    if len(test) < 20:
        warnings.append(f"only {len(test)} held-out reference images: the false-reject rate is poorly estimated "
                        f"(see its confidence interval)")
    if not defects:
        warnings.append(f"no images in {DEFECT_DIR}/: only the false-reject rate could be measured")
    elif len(defects) < 20:
        warnings.append(f"only {len(defects)} defect samples: recall is poorly estimated (see its confidence interval)")
    if len(reference) < 50:
        warnings.append(f"only {len(reference)} reference images; 50 to 200 are recommended")

    by_kind = {}
    for k in sorted(set(kinds)):
        s = [x for x, kk in zip(def_scores, kinds, strict=True) if kk == k]
        by_kind[k] = {"n": len(s), "recall": _recall_block(s, thr), "auroc": auroc(s, ref_scores)}

    order_ref = sorted(range(len(test)), key=lambda i: -ref_scores[i])
    order_def = sorted(range(len(defects)), key=lambda i: def_scores[i])
    result = {
        "mode": "evaluate-folder", "version": __version__, "folder": root.name,
        "backbone_pretrained": bool(extractor.pretrained),
        "preprocessing": {"width": model.prep.width, "height": model.prep.height, "roi": list(model.prep.roi)},
        "split": {"reference_total": len(reference), "train": len(train), "calibration": len(cal),
                  "held_out_reference": len(test), "defect_samples": len(defects)},
        "threshold": thr, "target_false_reject": target_frr,
        "false_reject": _rate(sum(s > thr for s in ref_scores), len(ref_scores)),
        "defect_recall": _recall_block(def_scores, thr) if defects else None,
        "auroc": auroc(def_scores, ref_scores) if defects else None,
        "by_kind": by_kind,
        "held_out_reference_score_max": float(max(ref_scores)),
        "held_out_reference_score_median": float(np.median(ref_scores)),
        "highest_scoring_reference": [{"file": test[i].name, "score": ref_scores[i]} for i in order_ref[:5]],
        "lowest_scoring_defects": [{"file": defects[i][0].name, "kind": kinds[i], "score": def_scores[i]}
                                   for i in order_def[:5]],
        "warnings": warnings,
    }

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save(out / "model")
        rows = [("calibration", p, "reference", s) for p, s in zip(cal, model.scores(cal), strict=True)]
        rows += [("held_out", p, "reference", s) for p, s in zip(test, ref_scores, strict=True)]
        rows += [("defect_sample", p, k, s) for (p, k), s in zip(defects, def_scores, strict=True)]
        with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["part", "file", "kind", "score", "verdict"])
            for part, p, k, s in rows:
                w.writerow([part, p.name if part != "defect_sample" else str(p.relative_to(root / DEFECT_DIR)), k,
                            f"{s:.4f}", model.verdict(s)])
        want = [(test[i], "false_reject_candidate") for i in order_ref[:evidence_top] if ref_scores[i] > thr]
        want += [(defects[i][0], "missed_defect") for i in order_def[:evidence_top] if def_scores[i] <= thr]
        say(f"writing {len(want)} evidence images")
        if want:
            write_evidence(model, want, out / "evidence")
        (out / "report.json").write_text(json.dumps(_clean(result), indent=2), encoding="utf-8")
    return result


def fit_folder(root: str | Path, out_dir: str | Path, extractor: ResNetFeatures, *, size: int = 256,
               roi: ROI = FULL_FRAME, cal_frac: float = 0.2, target_frr: float = 0.01, coreset_ratio: float = 0.1,
               max_bank: int = 6000, max_train: int = 300, seed: int = 0,
               progress: Callable[[str], None] | None = None) -> dict:
    """Build the model to use: all reference samples except a calibration part are the training set. Defect samples,
    when present, are scored afterwards as a sanity check only."""
    root = Path(root)
    reference, defects = discover(root)
    warnings: list[str] = []
    train, cal, _ = split_reference(reference, cal_frac, 0.0, seed)
    model = build_model(train, cal, extractor, size=size, roi=roi, target_frr=target_frr, coreset_ratio=coreset_ratio,
                        max_bank=max_bank, max_train=max_train, seed=seed, warnings=warnings, progress=progress)
    if len(reference) < 50:
        model.meta["warnings"].append(f"only {len(reference)} reference images; 50 to 200 are recommended")
    model.save(out_dir)
    summary = {"model": str(out_dir), "threshold": model.threshold, "n_train": model.meta["n_train"],
               "n_calibration": model.meta["n_calibration"], "image_size": [model.prep.width, model.prep.height],
               "warnings": model.meta["warnings"]}
    if defects:
        s = model.scores([p for p, _ in defects])
        summary["defect_samples_flagged"] = _recall_block(s, model.threshold)
        summary["defect_samples_note"] = ("defect samples were not used for training or for the threshold; "
                                          "run `ivi eval-folder` for a full measurement on held-out photos")
    return _clean(summary)


def score_folder(images: str | Path, model: FolderModel, out_csv: str | Path, evidence_dir: str | Path | None = None,
                 evidence_max: int = 200) -> dict:
    """Score every image directly inside `images`; write a CSV and, for rejects, evidence panels."""
    paths = list_images(Path(images))
    if not paths:
        raise FileNotFoundError(f"no images ({', '.join(IMAGE_SUFFIXES)}) in {images}")
    rows = []
    for p, s, _, _ in model.iter_scores(paths):
        rows.append((p, s, model.verdict(s)))
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "score", "threshold", "verdict"])
        for p, s, v in rows:
            w.writerow([p.name, f"{s:.4f}", f"{model.threshold:.4f}", v])
    rejected = [(p, "reject") for p, _, v in rows if v == "reject"]
    if evidence_dir is not None and rejected:
        write_evidence(model, rejected[:evidence_max], Path(evidence_dir))
    n_rej = len(rejected)
    return {"images": len(rows), "pass": len(rows) - n_rej, "reject": n_rej, "threshold": model.threshold}


def format_report(res: dict) -> str:
    """Plain-text summary of an `evaluate_folder` result."""
    def pct(r):
        return f"{r['rate']:.1%} ({r['k']}/{r['n']}; 95% CI {r['ci95'][0]:.1%} to {r['ci95'][1]:.1%})"
    sp = res["split"]
    lines = [f"Folder: {res['folder']}   image size {res['preprocessing']['width']} x {res['preprocessing']['height']}",
             f"Reference samples: {sp['reference_total']} ({sp['train']} train / {sp['calibration']} calibration / "
             f"{sp['held_out_reference']} held out)   defect samples: {sp['defect_samples']}",
             f"Threshold {res['threshold']:.3f} (target false-reject rate {res['target_false_reject']:.1%})",
             f"False rejects on held-out reference samples: {pct(res['false_reject'])}"]
    if res["defect_recall"]:
        lines.append(f"Defect samples caught: {pct(res['defect_recall'])}   AUROC {res['auroc']:.3f}")
        for k, v in res["by_kind"].items():
            lines.append(f"    {k}: {v['recall']['k']}/{v['n']} caught, AUROC "
                         + ("n/a" if v["auroc"] is None or v["auroc"] != v["auroc"] else f"{v['auroc']:.3f}"))
    for w in res["warnings"]:
        lines.append(f"WARNING: {w}")
    return "\n".join(lines)

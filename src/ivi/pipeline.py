"""Train and calibrate a line model, save it, load it, and run it on a frame source.

Training needs defect-free production only:
  1. run the line on good product, collect views, fit the patch memory;
  2. run the line again on a SEPARATE stretch of good product through the full pipeline (tracking, pooling) and set
     the reject threshold at the (1 - target false-reject rate) quantile of those item scores.
Calibrating on item scores from the real pipeline, not on single-crop scores, is what makes the false-reject rate
the operator asked for the false-reject rate they get.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .detector import PatchMemoryDetector
from .features import ResNetFeatures
from .line import LineConfig, LineRunner
from .segment import belt_level, detect_items
from .sim.conveyor import Conveyor, ConveyorConfig

FRAMES_PER_ITEM = 30          # about one product per this many frames at the default belt speed and spacing


@dataclass
class TrainConfig:
    n_train_items: int = 150
    n_cal_items: int = 500
    target_false_reject: float = 0.01
    train_seed: int = 1000
    cal_seed: int = 1001
    coreset_ratio: float = 0.05
    max_bank: int = 6000
    view_subsample: int = 2        # use every n-th collected view for the memory bank


@dataclass
class Model:
    detector: PatchMemoryDetector
    threshold: float
    ref_level: tuple[float, float, float]
    line: LineConfig
    meta: dict = field(default_factory=dict)

    def runner(self, keep_views: bool = False) -> LineRunner:
        cfg = LineConfig(**{**asdict(self.line), "ref_level": self.ref_level})
        return LineRunner(self.detector, self.threshold, cfg, keep_views=keep_views)

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.detector.save(d / "memory.npz")
        meta = {"version": __version__, "threshold": self.threshold, "ref_level": list(self.ref_level),
                "line": {**asdict(self.line), "ref_level": None}, "pretrained_backbone": self.detector.extractor.pretrained,
                **self.meta}
        (d / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path, extractor: ResNetFeatures) -> Model:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        line = LineConfig(**{**meta["line"], "zone_x": tuple(meta["line"]["zone_x"])})
        if bool(meta.get("pretrained_backbone")) != bool(extractor.pretrained):
            raise ValueError("this model was trained with " + ("pretrained" if meta.get("pretrained_backbone") else "random")
                             + " backbone weights but the extractor given is not the same kind; scores would be meaningless")
        det = PatchMemoryDetector.load(d / "memory.npz", extractor)
        extra = {k: v for k, v in meta.items() if k not in ("threshold", "ref_level", "line")}
        return cls(det, float(meta["threshold"]), tuple(meta["ref_level"]), line, extra)


def estimate_ref_level(conveyor: Conveyor, n_frames: int = 120) -> tuple[float, float, float]:
    levels = []
    for img, _ in conveyor.frames(n_frames):
        _, labels = detect_items(img)
        levels.append(belt_level(img, labels))
    return tuple(float(v) for v in np.median(levels, axis=0))


def _drive(runner: LineRunner, conveyor: Conveyor, n_items: int, progress: Callable[[str], None] | None = None):
    """Run the conveyor until `n_items` decisions were made."""
    out = []
    budget = int(n_items * FRAMES_PER_ITEM * 1.6) + 400
    for img, tr in conveyor.frames(budget):
        d, _ = runner.process(img, tr.index)
        out += d
        if len(out) >= n_items:
            break
    return out


def train_model(weights_path: str | None, cfg: TrainConfig | None = None, line: LineConfig | None = None,
                progress: Callable[[str], None] | None = None, conveyor_cfg: ConveyorConfig | None = None,
                extractor: ResNetFeatures | None = None) -> Model:
    cfg = cfg or TrainConfig()
    line = line or LineConfig()
    say = progress or (lambda _m: None)
    base = conveyor_cfg or ConveyorConfig()

    say("estimating reference belt level")
    ref = estimate_ref_level(Conveyor(_with(base, seed=cfg.train_seed, defect_rate=0.0)))
    line_ref = LineConfig(**{**asdict(line), "ref_level": ref})

    say(f"collecting views of {cfg.n_train_items} good products")
    collector = LineRunner(None, None, line_ref, keep_views=True)
    dec = _drive(collector, Conveyor(_with(base, seed=cfg.train_seed, defect_rate=0.0)), cfg.n_train_items)
    views = [v for d in dec for v in d.views[:: cfg.view_subsample]]
    crops, masks = np.stack([v[0] for v in views]), np.stack([v[1] for v in views])

    say(f"fitting patch memory on {len(crops)} crops")
    detector = PatchMemoryDetector(extractor or ResNetFeatures(weights_path), cfg.coreset_ratio,
                                   cfg.max_bank).fit(crops, masks)

    say(f"calibrating threshold on {cfg.n_cal_items} separate good products")
    probe = LineRunner(detector, None, line_ref)
    cal = _drive(probe, Conveyor(_with(base, seed=cfg.cal_seed, defect_rate=0.0)), cfg.n_cal_items)
    scores = np.array([d.score for d in cal if d.decision != "unverified"])
    threshold = float(np.quantile(scores, 1.0 - cfg.target_false_reject))
    meta = {"train": asdict(cfg), "n_cal_scores": int(len(scores)),
            "cal_score_quantiles": {str(q): float(np.quantile(scores, q)) for q in (0.5, 0.9, 0.99)},
            "cal_score_mean": float(scores.mean()), "cal_score_std": float(scores.std()),
            "n_train_patches": detector.n_train_patches, "bank_size": int(detector.bank.shape[0])}
    return Model(detector, threshold, ref, line, meta)


def _with(cfg: ConveyorConfig, **kw) -> ConveyorConfig:
    return ConveyorConfig(**{**cfg.__dict__, **kw})

"""The inspection line: frames in, one decision per physical product out, reject fired at the right moment.

    frame -> segment -> track -> collect views while the product is inside the inspection zone
          -> when it leaves the zone: score all its views in one batch, pool them into one item score,
             compare with the calibrated threshold, schedule the reject for when it reaches the gate.

The detector is injected, so the same runner is used for training (collect views), calibration (item scores of
healthy production) and live operation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Protocol

import numpy as np

from .segment import DEFAULT_SEGMENT, SegmentConfig, belt_level, detect_items, extract_crop
from .track import Track, Tracker


class Scorer(Protocol):
    def score(self, crops: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass
class LineConfig:
    zone_x: tuple[float, float] = (150.0, 430.0)    # a product is inspected while its centre is in this x range
    view_stride: int = 5                             # frames between two collected views of the same product
    min_views: int = 3
    gate_x: float = 590.0                            # x position of the reject actuator
    pooling: str = "median"                          # how views are combined into one item score
    unverified_policy: str = "reject"                # product lost or too few views: "reject" (fail-safe) or "pass"
    ref_level: tuple[float, float, float] | None = None   # reference belt level for flat-field gain correction
    segment: SegmentConfig = DEFAULT_SEGMENT         # how products are found and cropped
    track_gate_px: float = 30.0                      # largest jump of a product between two frames that still counts as the same product
    track_max_misses: int = 4                        # frames a product may vanish before its track is closed

    def with_ref_level(self, ref: tuple[float, float, float] | None) -> LineConfig:
        return replace(self, ref_level=ref)

    @classmethod
    def from_dict(cls, d: dict) -> LineConfig:
        """Build from plain data (a YAML file or a saved model). Unknown keys are an error, so a typo is not ignored."""
        allowed = {f.name for f in fields(cls)}
        bad = sorted(set(d) - allowed)
        if bad:
            raise ValueError(f"unknown line setting(s) {bad}; allowed: {sorted(allowed)}")
        seg_allowed = {f.name for f in fields(SegmentConfig)}
        seg = dict(d.get("segment") or {})
        bad = sorted(set(seg) - seg_allowed)
        if bad:
            raise ValueError(f"unknown segment setting(s) {bad}; allowed: {sorted(seg_allowed)}")
        kw = {k: v for k, v in d.items() if k != "segment"}
        if kw.get("zone_x") is not None:
            kw["zone_x"] = tuple(float(v) for v in kw["zone_x"])
        if kw.get("ref_level") is not None:
            kw["ref_level"] = tuple(float(v) for v in kw["ref_level"])
        cfg = cls(**kw, segment=SegmentConfig(**seg))
        if len(cfg.zone_x) != 2 or not cfg.zone_x[0] < cfg.zone_x[1] < cfg.gate_x:
            raise ValueError("need zone_x = [start, end] with start < end < gate_x (products move towards larger x)")
        if cfg.pooling not in ("median", "max") or cfg.unverified_policy not in ("reject", "pass"):
            raise ValueError("pooling must be median or max; unverified_policy must be reject or pass")
        return cfg


@dataclass
class ItemDecision:
    track_id: int
    frame: int                       # frame at which the decision was made
    n_views: int
    view_scores: list[float]
    score: float
    decision: str                    # "pass" | "reject" | "unverified"
    reject_frame: int | None         # frame at which the actuator should fire
    x_at_decision: float
    y_at_decision: float
    first_frame: int
    best_view: tuple[np.ndarray, np.ndarray] | None = None     # (crop, anomaly map) of the most anomalous view
    views: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)   # only when keep_views


class LineRunner:
    def __init__(self, scorer: Scorer | None, threshold: float | None, cfg: LineConfig | None = None,
                 keep_views: bool = False):
        self.cfg = cfg or LineConfig()
        self.scorer = scorer
        self.threshold = threshold
        self.keep_views = keep_views
        self.tracker = Tracker(gate_px=self.cfg.track_gate_px, max_misses=self.cfg.track_max_misses)
        self._views: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        self._last_view: dict[int, int] = {}
        self._decided: set[int] = set()
        self.verdicts: dict[int, str] = {}              # track id -> final decision, for display
        self._pending: list[tuple[int, int]] = []        # (fire_frame, track_id)
        self.fired: list[tuple[int, int]] = []

    # ----- one frame --------------------------------------------------------------------------------------
    def process(self, frame: np.ndarray, idx: int) -> tuple[list[ItemDecision], list[tuple[int, int]]]:
        """Returns (decisions made on this frame, rejects fired on this frame as (track_id, frame))."""
        cfg = self.cfg
        dets, labels = detect_items(frame, cfg.segment)
        level = belt_level(frame, labels) if cfg.ref_level is not None else None
        ref = np.asarray(cfg.ref_level, np.float32) if cfg.ref_level is not None else None
        matched, ended = self.tracker.update(idx, dets)

        for t in matched:
            if not t.confirmed or t.touches_border or t.last_det is None or t.id in self._decided:
                continue
            if cfg.zone_x[0] <= t.x <= cfg.zone_x[1] and idx - self._last_view.get(t.id, -10**9) >= cfg.view_stride:
                self._views.setdefault(t.id, []).append(extract_crop(frame, labels, t.last_det, ref, level, cfg.segment.crop))
                self._last_view[t.id] = idx

        decisions: list[ItemDecision] = []
        for t in list(self.tracker.tracks):
            if t.confirmed and t.id not in self._decided and t.x > cfg.zone_x[1]:
                decisions.append(self._decide(t, idx))
        for t in ended:
            if t.confirmed and t.id not in self._decided and t.id in self._views:
                decisions.append(self._decide(t, idx))

        fired = [(tid, idx) for f, tid in self._pending if f <= idx]
        self._pending = [(f, tid) for f, tid in self._pending if f > idx]
        self.fired.extend(fired)
        return decisions, fired

    # ----- decision ---------------------------------------------------------------------------------------
    def _decide(self, t: Track, idx: int) -> ItemDecision:
        cfg = self.cfg
        self._decided.add(t.id)
        views = self._views.pop(t.id, [])
        self._last_view.pop(t.id, None)
        best = None
        scores: list[float] = []
        if len(views) >= cfg.min_views and self.scorer is not None:
            crops = np.stack([v[0] for v in views])
            masks = np.stack([v[1] for v in views])
            s, maps = self.scorer.score(crops, masks)
            scores = [float(x) for x in s]
            i = int(np.argmax(s))
            best = (crops[i], maps[i])
            agg = float(np.median(s)) if cfg.pooling == "median" else float(np.max(s))
            decision = "reject" if self.threshold is not None and agg > self.threshold else "pass"
        else:
            agg = float("nan")
            decision = "reject" if cfg.unverified_policy == "reject" else "pass"
            decision = "unverified" if decision == "reject" else "pass"
        reject_frame = None
        if decision in ("reject", "unverified") and (decision == "reject" or cfg.unverified_policy == "reject"):
            # the product's own velocity once it has been followed long enough, else the belt's; its position is
            # extrapolated to "now" because a lost track was last seen some frames ago
            vx = max(t.vx if t.hits >= 10 else self.tracker.belt_velocity(), 1e-3)
            x_now = t.x + vx * (idx - t.last_frame)
            reject_frame = idx + max(int(round((cfg.gate_x - x_now) / vx)), 0)
            self._pending.append((reject_frame, t.id))
        self.verdicts[t.id] = decision
        return ItemDecision(t.id, idx, len(views), scores, agg, decision, reject_frame, t.x, t.y, t.first_frame,
                            best, list(views) if self.keep_views else [])

    def flush(self, idx: int) -> list[ItemDecision]:
        """End of stream: decide everything still being tracked."""
        out = [self._decide(t, idx) for t in list(self.tracker.tracks)
               if t.confirmed and t.id not in self._decided and t.id in self._views]
        return out

"""Evaluation of the whole line on simulated production, with a protocol fixed before the test streams were run.

PROTOCOL (frozen; changing it means a new version and a new results file, not a quiet edit)
  model       : `train_model` defaults - 150 good products for the memory, 500 other good products for the threshold
                (train seed 1000, calibration seed 1001, target false-reject rate 1 %).
  development : seeds < 1000 were used while writing the code. Nothing below was tuned on the test seeds.
  test        : seeds 2000..2005, 200 products each, 15 % defective (mould, crack, chip, blow-hole, discolouration, foreign; severity
                0.1..1.0 uniform; the lower bound was 0.3 until development runs showed that range saturated at 100 %
                recall, so it was widened to show where detection actually stops), every stream with its own belt texture, products, noise and speed jitter.
  stress      : seeds 3000+, 250 products each, one condition at a time (illumination wobble and constant dimming,
                each with and without flat-field correction; belt-speed jitter, dense spacing, strong motion blur).
                The dimming cases were added after a smoke run with a small model showed that +-20 % wobble did not
                separate flat-field on from off; they are reported next to the wobble cases, not instead of them.
  scoring     : a decision is matched to a ground-truth product by tracking-centroid vote; reject timing is checked
                against the true position of every product at the frame the actuator fires.

All numbers describe SIMULATED products. They show the software works and where it breaks; they say nothing
about real inspection performance, which needs real images (see `ivi mvtec`).
"""

from __future__ import annotations

import collections
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .line import ItemDecision
from .monitor import LineMonitor
from .pipeline import FRAMES_PER_ITEM, Model, _with
from .sim.conveyor import Conveyor, ConveyorConfig

TEST_SEEDS = tuple(range(2000, 2006))
ITEMS_PER_TEST_STREAM = 200
STRESS_ITEMS = 250
FIRE_TOLERANCE_PX = 20.0
SEVERITY_BINS = ((0.1, 0.3), (0.3, 0.5), (0.5, 0.75), (0.75, 1.0001))


@dataclass
class ItemRecord:
    decision: ItemDecision
    gt_id: int | None
    kind: str | None            # defect kind, None for a good product
    severity: float | None


@dataclass
class StreamResult:
    records: list[ItemRecord] = field(default_factory=list)
    fires: list[dict] = field(default_factory=list)
    n_frames: int = 0
    seconds: float = 0.0
    traversed_ids: set[int] = field(default_factory=set)
    monitor_alerts: list[dict] = field(default_factory=list)


def run_stream(model: Model, ccfg: ConveyorConfig, n_items: int, use_flat_field: bool = True,
               monitor: LineMonitor | None = None) -> StreamResult:
    runner = model.runner()
    if not use_flat_field:
        runner.cfg.ref_level = None
    conveyor = Conveyor(ccfg)
    res = StreamResult()
    votes: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    max_x: dict[int, float] = {}
    t0 = time.time()
    budget = int(n_items * FRAMES_PER_ITEM * 1.6) + 400
    decided = 0
    for img, tr in conveyor.frames(budget):
        decisions, fired = runner.process(img, tr.index)
        res.n_frames += 1
        for it in tr.items:
            max_x[it.item_id] = max(max_x.get(it.item_id, -1e9), it.x)
        for t in runner.tracker.tracks:
            if t.last_frame == tr.index and not t.touches_border:
                for it in tr.items:
                    if abs(it.x - t.x) < 15 and abs(it.y - t.y) < 15:
                        votes[t.id][it.item_id] += 1
        for d in decisions:
            gid = votes[d.track_id].most_common(1)[0][0] if votes[d.track_id] else None
            df = conveyor.item_truth.get(gid) if gid is not None else None
            res.records.append(ItemRecord(d, gid, df.kind if df else None, df.severity if df else None))
            decided += 1
            if monitor is not None:
                for a in monitor.update(d.score, d.decision):
                    res.monitor_alerts.append({"kind": a.kind, "item": a.item_index, "detail": a.detail})
        for tid, _frame in fired:
            near = min(tr.items, key=lambda it: abs(it.x - runner.cfg.gate_x), default=None)
            gid = votes[tid].most_common(1)[0][0] if votes[tid] else None
            res.fires.append({"track": tid, "intended_gt": gid, "nearest_gt": near.item_id if near else None,
                              "dx": float(near.x - runner.cfg.gate_x) if near else None,
                              "intended_defective": conveyor.item_truth.get(gid) is not None if gid is not None else None})
        if decided >= n_items:
            break
    res.seconds = time.time() - t0
    res.traversed_ids = {i for i, x in max_x.items() if x > runner.cfg.zone_x[1] + 20}
    return res


# ----- metrics --------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    p, n = np.asarray(pos), np.asarray(neg)
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else float("nan"), "ci95": [lo, hi]}


def summarise(results: list[StreamResult], threshold: float, gate_tolerance: float = FIRE_TOLERANCE_PX) -> dict:
    recs = [r for res in results for r in res.records if r.decision.decision != "unverified" or r.gt_id is not None]
    scored = [r for r in recs if r.decision.decision != "unverified"]
    good = [r for r in scored if r.kind is None and r.gt_id is not None]
    bad = [r for r in scored if r.kind is not None]
    gs = [r.decision.score for r in good]
    out: dict = {"n_scored_items": len(scored), "n_good": len(good), "n_defective": len(bad)}

    out["false_reject"] = _rate(sum(s > threshold for s in gs), len(gs))
    out["defect_recall"] = _rate(sum(r.decision.score > threshold for r in bad), len(bad))
    tp = sum(r.decision.score > threshold for r in bad)
    fp = sum(s > threshold for s in gs)
    out["precision_at_test_prevalence"] = tp / (tp + fp) if tp + fp else float("nan")
    out["auroc_item"] = auroc([r.decision.score for r in bad], gs)

    by_kind = {}
    for kind in sorted({r.kind for r in bad}):
        sc = [r.decision.score for r in bad if r.kind == kind]
        by_kind[kind] = {"n": len(sc), "auroc": auroc(sc, gs), "recall": _rate(sum(s > threshold for s in sc), len(sc))}
    out["by_defect"] = by_kind
    by_sev = {}
    for lo, hi in SEVERITY_BINS:
        sc = [r.decision.score for r in bad if lo <= (r.severity or 0) < hi]
        by_sev[f"{lo:g}-{min(hi, 1.0):g}"] = {"n": len(sc), "auroc": auroc(sc, gs),
                                              "recall": _rate(sum(s > threshold for s in sc), len(sc))}
    out["by_severity"] = by_sev

    # pooling ablation, threshold-free: single view (the middle one) vs median over all views
    def _oracle_recall(pos: list[float], neg: list[float], frr: float = 0.01) -> float:
        thr = float(np.quantile(neg, 1 - frr))
        return float(np.mean(np.asarray(pos) > thr)) if pos else float("nan")

    mid = lambda r: r.decision.view_scores[len(r.decision.view_scores) // 2]      # noqa: E731
    g1, b1 = [mid(r) for r in good if r.decision.view_scores], [mid(r) for r in bad if r.decision.view_scores]
    gmax = [max(r.decision.view_scores) for r in good if r.decision.view_scores]
    bmax = [max(r.decision.view_scores) for r in bad if r.decision.view_scores]
    out["pooling"] = {
        "single_view": {"auroc": auroc(b1, g1), "recall_at_1pct_frr_oracle": _oracle_recall(b1, g1)},
        "max_over_views": {"auroc": auroc(bmax, gmax), "recall_at_1pct_frr_oracle": _oracle_recall(bmax, gmax)},
        "median_over_views": {"auroc": out["auroc_item"], "recall_at_1pct_frr_oracle":
                              _oracle_recall([r.decision.score for r in bad], gs)},
        "note": "oracle = threshold taken from the test goods themselves; only for comparing pooling rules",
    }

    # tracking and counting. Ground-truth ids restart in every stream, so they are counted per stream. A product
    # is only expected to have a decision if it is no later in the stream than the last one that got a decision
    # (the run stops when enough decisions exist, so products still on the belt at that moment are not "missed").
    expected = missing = multi = unmatched = unverified = decisions = 0
    for res in results:
        ids = collections.Counter(r.gt_id for r in res.records if r.gt_id is not None)
        upto = max(ids) if ids else -1
        exp = {i for i in res.traversed_ids if i <= upto}
        expected += len(exp)
        missing += len(exp - set(ids))
        multi += sum(1 for c in ids.values() if c > 1)
        unmatched += sum(1 for r in res.records if r.gt_id is None)
        unverified += sum(1 for r in res.records if r.decision.decision == "unverified")
        decisions += len(res.records)
    out["tracking"] = {
        "products_expected_to_have_a_decision": expected, "decisions": decisions,
        "products_without_decision": missing,
        "products_with_more_than_one_decision": multi,
        "decisions_not_matched_to_a_product": unmatched,
        "unverified_decisions": unverified,
    }

    # reject timing
    fires = [f for res in results for f in res.fires]
    hit = [f for f in fires if f["nearest_gt"] is not None and f["nearest_gt"] == f["intended_gt"]
           and abs(f["dx"]) <= gate_tolerance]
    out["reject_timing"] = {"fired": len(fires), "on_the_intended_product": _rate(len(hit), len(fires)),
                            "tolerance_px": gate_tolerance,
                            "dx_px_median_abs": float(np.median([abs(f["dx"]) for f in fires if f["dx"] is not None]))
                            if fires else float("nan")}

    frames = sum(res.n_frames for res in results)
    secs = sum(res.seconds for res in results)
    out["throughput"] = {"frames": frames, "seconds_including_simulation": secs,
                         "frames_per_second_including_simulation": frames / secs if secs else float("nan"),
                         "note": "the simulator renders the frames in the same process, so this under-states the "
                                 "pipeline's own speed"}
    return out


# ----- protocol -------------------------------------------------------------------------------------------------
STRESS_CASES: dict[str, dict] = {
    "illumination_wobble_20pct__flat_field_on": {"cfg": {"gain_wobble": 0.2}, "flat_field": True},
    "illumination_wobble_20pct__flat_field_off": {"cfg": {"gain_wobble": 0.2}, "flat_field": False},
    # added after a smoke run showed +-20 % did not separate the two settings (see README, "How the protocol evolved")
    "illumination_dim_35pct__flat_field_on": {"cfg": {"gain": 0.65}, "flat_field": True},
    "illumination_dim_35pct__flat_field_off": {"cfg": {"gain": 0.65}, "flat_field": False},
    "belt_speed_jitter_10pct": {"cfg": {"speed_jitter": 0.10}, "flat_field": True},
    "dense_spacing_8px_gaps": {"cfg": {"min_gap_px": 8.0, "mean_extra_gap_px": 4.0}, "flat_field": True},
    "strong_motion_blur_9px": {"cfg": {"blur_px": 9}, "flat_field": True},
}


def run_protocol(model: Model, progress: Callable[[str], None] | None = None, quick: bool = False) -> dict:
    say = progress or (lambda _m: None)
    seeds = TEST_SEEDS[:2] if quick else TEST_SEEDS
    n_items = 60 if quick else ITEMS_PER_TEST_STREAM
    base = ConveyorConfig(defect_rate=0.15)
    cal_med = model.meta.get("cal_score_quantiles", {}).get("0.5", 0.0)
    cal_std = model.meta.get("cal_score_std", 1.0)

    streams = []
    for s in seeds:
        say(f"test stream seed {s}")
        streams.append(run_stream(model, _with(base, seed=s), n_items,
                                  monitor=LineMonitor(cal_med, cal_std)))
    out = {"protocol": {"test_seeds": list(seeds), "items_per_stream": n_items, "defect_rate": 0.15,
                        "severity_range": [0.1, 1.0], "quick": quick},
           "threshold": model.threshold, "main": summarise(streams, model.threshold),
           "monitor_alerts_main": [a for s in streams for a in s.monitor_alerts]}

    stress = {}
    for i, (name, case) in enumerate(STRESS_CASES.items()):
        say(f"stress: {name}")
        cfg = _with(base, seed=3000 + i, **case["cfg"])
        r = run_stream(model, cfg, 40 if quick else STRESS_ITEMS, use_flat_field=case["flat_field"],
                       monitor=LineMonitor(cal_med, cal_std))
        stress[name] = {**summarise([r], model.threshold), "monitor_alerts": r.monitor_alerts}
    out["stress"] = stress
    return out

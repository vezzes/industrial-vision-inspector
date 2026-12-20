"""Command line: fetch-weights, train, run, evaluate, mvtec, export-synthetic."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from . import __version__
from .features import ResNetFeatures
from .monitor import LineMonitor
from .pipeline import Model, TrainConfig, train_model
from .render import annotate
from .sim.conveyor import Conveyor, ConveyorConfig
from .store import EventStore


def _weights_path(args) -> str | None:
    if getattr(args, "no_pretrained", False):
        print("WARNING: random-initialised backbone (no pretrained weights). Scores are not comparable with a "
              "pretrained model.", file=sys.stderr)
        return None
    if getattr(args, "weights", None):
        return args.weights
    from .weights import ensure_resnet18
    return str(ensure_resnet18())


def _extractor(args) -> ResNetFeatures:
    return ResNetFeatures(_weights_path(args))


def _cmd_fetch_weights(args) -> int:
    from .weights import SHA256, ensure_resnet18
    p = ensure_resnet18(Path(args.dir) if args.dir else None)
    print(f"{p}\nsha256 {SHA256} (verified)")
    return 0


def _cmd_train(args) -> int:
    ext = _extractor(args)
    cfg = TrainConfig(n_train_items=args.n_train, n_cal_items=args.n_cal, target_false_reject=args.target_frr)
    model = train_model(None, cfg, progress=lambda m: print(f"[train] {m}", flush=True), extractor=ext)
    model.save(args.out)
    print(f"saved {args.out}: threshold {model.threshold:.3f}, bank {model.meta['bank_size']} patches")
    return 0


def _cmd_run(args) -> int:
    model = Model.load(args.model, _extractor(args))
    runner = model.runner()
    store = EventStore(args.db, args.evidence)
    store.start_run(model.threshold, {"seed": args.seed, "defect_rate": args.defect_rate, "source": args.video or "sim"})
    q = model.meta.get("cal_score_quantiles", {})
    monitor = LineMonitor(q.get("0.5", 0.0), model.meta.get("cal_score_std", 1.0))

    def frames():
        if args.video:
            cap = cv2.VideoCapture(args.video)
            i = 0
            while cap.isOpened():
                ok, img = cap.read()
                if not ok:
                    break
                yield img, i
                i += 1
            cap.release()
        else:
            cv = Conveyor(ConveyorConfig(seed=args.seed, defect_rate=args.defect_rate, gain_wobble=args.gain_wobble))
            for img, tr in cv.frames(int(args.items * 32) + 400):
                yield img, tr.index

    n, snap_at, last = 0, None, 0
    for img, idx in frames():
        decisions, fired = runner.process(img, idx)
        last = idx
        for d in decisions:
            store.log_decision(d, model.threshold)
            n += 1
            for a in monitor.update(d.score, d.decision):
                print(f"[monitor] {a.kind}: {a.detail}")
            if d.decision != "pass" and snap_at is None and args.snapshot:
                snap_at = idx + 8
        for tid, f in fired:
            store.log_fired(tid, f)
            print(f"[actuator] fire reject for item #{tid} at frame {f}")
        if snap_at is not None and idx == snap_at:
            cv2.imwrite(args.snapshot, annotate(img, runner, idx))
            snap_at = None
        if not args.video and n >= args.items:
            break
    for d in runner.flush(last):
        store.log_decision(d, model.threshold)
    s = store.summary()
    store.close()
    print(json.dumps(s))
    return 0


def _cmd_evaluate(args) -> int:
    from .evaluate import run_protocol
    model = Model.load(args.model, _extractor(args))
    res = run_protocol(model, progress=lambda m: print(f"[eval] {m}", flush=True), quick=args.quick)
    res["model"] = {"threshold": model.threshold, "pretrained_backbone": model.detector.extractor.pretrained,
                    **{k: v for k, v in model.meta.items() if k in ("train", "bank_size", "n_cal_scores")}}
    res["software_version"] = __version__
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    m = res["main"]
    print(f"false reject {m['false_reject']['rate']:.3f}  recall {m['defect_recall']['rate']:.3f}  "
          f"AUROC {m['auroc_item']:.3f}  -> {args.out}")
    return 0


def _cmd_mvtec(args) -> int:
    from .mvtec import evaluate_category, write
    res = evaluate_category(args.root, args.category, _weights_path(args), max_train=args.max_train)
    write(res, args.out)
    print(json.dumps({k: v for k, v in res.items() if k != "image_auroc_by_defect"}, indent=2))
    return 0


def _cmd_export(args) -> int:
    from .sim.export import export_mvtec_layout
    p = export_mvtec_layout(args.out, args.category, args.n_train, args.n_test_good, args.n_test_per_defect)
    print(f"wrote {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ivi", description="Industrial vision inspector")
    ap.add_argument("--version", action="version", version=f"ivi {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def backbone(p):
        p.add_argument("--weights", help="path to ResNet-18 weights (default: download and verify)")
        p.add_argument("--no-pretrained", action="store_true", help="random-initialised backbone (tests only)")

    p = sub.add_parser("fetch-weights", help="download and verify the pinned ResNet-18 weights")
    p.add_argument("--dir")
    p.set_defaults(fn=_cmd_fetch_weights)

    p = sub.add_parser("train", help="fit the memory on good products and calibrate the reject threshold")
    backbone(p)
    p.add_argument("--out", default="models/demo")
    p.add_argument("--n-train", type=int, default=150)
    p.add_argument("--n-cal", type=int, default=500)
    p.add_argument("--target-frr", type=float, default=0.01)
    p.set_defaults(fn=_cmd_train)

    p = sub.add_parser("run", help="run the line (simulated belt or a video file) and log every decision")
    backbone(p)
    p.add_argument("--model", default="models/demo")
    p.add_argument("--items", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--defect-rate", type=float, default=0.15)
    p.add_argument("--gain-wobble", type=float, default=0.0)
    p.add_argument("--video")
    p.add_argument("--db", default="runs/line.db")
    p.add_argument("--evidence", default="runs/evidence")
    p.add_argument("--snapshot", default="runs/snapshot.png")
    p.set_defaults(fn=_cmd_run)

    p = sub.add_parser("evaluate", help="run the frozen evaluation protocol on simulated production")
    backbone(p)
    p.add_argument("--model", default="models/demo")
    p.add_argument("--out", default="results/evaluation.json")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(fn=_cmd_evaluate)

    p = sub.add_parser("mvtec", help="evaluate on a dataset in MVTec AD layout (image and pixel AUROC)")
    backbone(p)
    p.add_argument("--root", required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--out", default="results/mvtec.json")
    p.add_argument("--max-train", type=int)
    p.set_defaults(fn=_cmd_mvtec)

    p = sub.add_parser("export-synthetic", help="write simulated products in MVTec AD layout")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--category", default="cheese")
    p.add_argument("--n-train", type=int, default=120)
    p.add_argument("--n-test-good", type=int, default=40)
    p.add_argument("--n-test-per-defect", type=int, default=12)
    p.set_defaults(fn=_cmd_export)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())

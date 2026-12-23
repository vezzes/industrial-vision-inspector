"""Command line: fetch-weights, train, run, evaluate, mvtec, export-synthetic, and the folder mode
(init-folder, eval-folder, fit-folder, score-folder)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .features import ResNetFeatures
from .imageio import write_image
from .line import LineConfig
from .monitor import LineMonitor
from .pipeline import Model, TrainConfig, train_from_frames, train_model
from .render import annotate
from .sim.conveyor import Conveyor, ConveyorConfig
from .store import EventStore
from .video import frames_from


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


def _line_config(args) -> LineConfig:
    path = getattr(args, "line_config", None)
    if not path:
        return LineConfig()
    import yaml
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of line settings (see docs/ADAPTING.md)")
    return LineConfig.from_dict(data)


def _cmd_train(args) -> int:
    ext = _extractor(args)
    cfg = TrainConfig(n_train_items=args.n_train, n_cal_items=args.n_cal, target_false_reject=args.target_frr)
    line = _line_config(args)
    say = lambda m: print(f"[train] {m}", flush=True)  # noqa: E731
    if args.train_video or args.cal_video:
        if not (args.train_video and args.cal_video):
            raise SystemExit("--train-video and --cal-video must be given together: two different stretches of "
                             "defect-free production (the second one sets the reject threshold)")
        rot, st = args.rotate, args.frame_stride
        model = train_from_frames(lambda: frames_from(args.train_video, rot, st), lambda: frames_from(args.cal_video, rot, st),
                                  cfg, line, say, extractor=ext, min_items=args.min_items)
    else:
        model = train_model(None, cfg, line=line, progress=say, extractor=ext)
    model.save(args.out)
    for w in model.meta.get("warnings", []):
        print(f"WARNING: {w}")
    print(f"saved {args.out}: threshold {model.threshold:.3f}, bank {model.meta['bank_size']} patches")
    return 0


def _cmd_preview(args) -> int:
    from .preview import preview_segmentation
    seg = _line_config(args).segment
    step = max(1, args.scan // max(args.frames, 1))
    picked = [img for i, img in enumerate(frames_from(args.source, args.rotate, args.frame_stride, args.scan))
              if i % step == 0][: args.frames]
    montage, stats = preview_segmentation(picked, seg)
    write_image(args.out, montage)
    print(json.dumps(stats, indent=2))
    print(f"preview written to {args.out}")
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
            yield from ((img, i) for i, img in enumerate(frames_from(args.video, args.rotate, args.frame_stride)))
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
            write_image(args.snapshot, annotate(img, runner, idx))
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
    from .mvtec import evaluate_all, evaluate_category, write
    if args.category == "all":
        res = evaluate_all(args.root, _weights_path(args), max_train=args.max_train,
                           progress=lambda m: print(f"[mvtec] {m}", flush=True))
        write(res, args.out)
        for c, r in res["categories"].items():
            print(f"{c:14s} image AUROC {r['image_auroc']:.3f}   pixel AUROC {r['pixel_auroc_subsampled']:.3f}")
        for c, e in res["errors"].items():
            print(f"{c:14s} NOT EVALUATED: {e}")
        if res["n_categories_evaluated"]:
            print(f"mean over {res['n_categories_evaluated']} categories: image AUROC {res['mean_image_auroc']:.3f}, "
                  f"pixel AUROC {res['mean_pixel_auroc_subsampled']:.3f}  -> {args.out}")
        return 0
    res = evaluate_category(args.root, args.category, _weights_path(args), max_train=args.max_train)
    write(res, args.out)
    print(json.dumps({k: v for k, v in res.items() if k != "image_auroc_by_defect"}, indent=2))
    return 0


def _cmd_export(args) -> int:
    from .sim.export import export_folder_layout, export_mvtec_layout
    if args.layout == "folder":
        p = export_folder_layout(Path(args.out) / args.category, args.n_train, args.n_test_per_defect)
    else:
        p = export_mvtec_layout(args.out, args.category, args.n_train, args.n_test_good, args.n_test_per_defect)
    print(f"wrote {p}")
    return 0


def _say(prefix: str):
    return lambda m: print(f"[{prefix}] {m}", flush=True)


def _cmd_init_folder(args) -> int:
    from .folder import DEFECT_DIR, REFERENCE_DIR, init_folder
    root = init_folder(args.path)
    print(f"created {root / REFERENCE_DIR} and {root / DEFECT_DIR}, and {root / 'README.txt'} with instructions")
    return 0


def _cmd_eval_folder(args) -> int:
    from .folder import evaluate_folder, format_report, parse_roi
    out = Path(args.out) if args.out else Path(args.root) / "ivi_report"
    res = evaluate_folder(args.root, _extractor(args), out, size=args.size, roi=parse_roi(args.roi),
                          train_frac=args.train_frac, cal_frac=args.cal_frac, target_frr=args.target_frr,
                          max_train=args.max_train, seed=args.seed, progress=_say("eval-folder"))
    print(format_report(res))
    print(f"report, scores, evidence images and the evaluation model are in {out}")
    return 0


def _cmd_fit_folder(args) -> int:
    from .folder import fit_folder, parse_roi
    out = Path(args.out) if args.out else Path(args.root) / "model"
    res = fit_folder(args.root, out, _extractor(args), size=args.size, roi=parse_roi(args.roi), cal_frac=args.cal_frac,
                     target_frr=args.target_frr, max_train=args.max_train, seed=args.seed, progress=_say("fit-folder"))
    print(json.dumps(res, indent=2))
    return 0


def _cmd_score_folder(args) -> int:
    from .folder import FolderModel, score_folder
    model = FolderModel.load(args.model, _extractor(args))
    res = score_folder(args.images, model, args.out, args.evidence)
    print(json.dumps(res))
    print(f"scores written to {args.out}" + (f", evidence images for rejects in {args.evidence}" if args.evidence else ""))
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

    p = sub.add_parser("train", help="fit the memory on conforming products and calibrate the reject threshold")
    backbone(p)
    p.add_argument("--out", default="models/demo")
    p.add_argument("--n-train", type=int, default=150)
    p.add_argument("--n-cal", type=int, default=500)
    p.add_argument("--target-frr", type=float, default=0.01)
    p.add_argument("--line-config", help="YAML file with line settings (zone, gate, segmentation); default: the simulated line")
    p.add_argument("--train-video", help="video file or folder of frames with defect-free production (instead of the simulator)")
    p.add_argument("--cal-video", help="a DIFFERENT stretch of defect-free production; sets the reject threshold")
    p.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270), help="turn frames so products move towards larger x")
    p.add_argument("--frame-stride", type=int, default=1, help="keep every n-th frame of the footage")
    p.add_argument("--min-items", type=int, default=20, help="fewest products accepted from the footage")
    p.set_defaults(fn=_cmd_train)

    p = sub.add_parser("preview-segmentation", help="outline what the segmentation finds in a video or folder of frames")
    p.add_argument("source", help="video file or folder of frames")
    p.add_argument("--line-config")
    p.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270))
    p.add_argument("--frame-stride", type=int, default=1)
    p.add_argument("--frames", type=int, default=6, help="how many frames to show")
    p.add_argument("--scan", type=int, default=600, help="look at the first this many frames")
    p.add_argument("--out", default="runs/segmentation_preview.png")
    p.set_defaults(fn=_cmd_preview)

    p = sub.add_parser("run", help="run the line (simulated belt or a video file) and log every decision")
    backbone(p)
    p.add_argument("--model", default="models/demo")
    p.add_argument("--items", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--defect-rate", type=float, default=0.15)
    p.add_argument("--gain-wobble", type=float, default=0.0)
    p.add_argument("--video", help="video file or folder of frames instead of the simulated belt")
    p.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270))
    p.add_argument("--frame-stride", type=int, default=1)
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
    p.add_argument("--category", required=True, help="a category folder name, or \"all\" for every category under --root")
    p.add_argument("--out", default="results/mvtec.json")
    p.add_argument("--max-train", type=int)
    p.set_defaults(fn=_cmd_mvtec)

    p = sub.add_parser("export-synthetic", help="write simulated products in MVTec AD layout")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--category", default="cheese")
    p.add_argument("--n-train", type=int, default=120)
    p.add_argument("--n-test-good", type=int, default=40)
    p.add_argument("--n-test-per-defect", type=int, default=12)
    p.add_argument("--layout", choices=("mvtec", "folder"), default="mvtec",
                   help="mvtec: train/test/ground_truth; folder: reference_samples/ + defect_samples/<kind>/ "
                        "(--n-train is then the number of reference samples)")
    p.set_defaults(fn=_cmd_export)

    def folder_opts(p):
        backbone(p)
        p.add_argument("--size", type=int, default=256, help="longer side of the working image in px (raise for small defects)")
        p.add_argument("--roi", help="region of interest as fractions x0,y0,x1,y1 of each image, e.g. 0.1,0.1,0.9,0.9")
        p.add_argument("--target-frr", type=float, default=0.01, help="target false-reject rate for the threshold")
        p.add_argument("--max-train", type=int, default=300, help="most reference images used to build the memory")
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("init-folder", help="create reference_samples/ and defect_samples/ (+ instructions) for your product")
    p.add_argument("path")
    p.set_defaults(fn=_cmd_init_folder)

    p = sub.add_parser("eval-folder", help="measure on reference and defect samples the model has not seen")
    folder_opts(p)
    p.add_argument("root", help="folder holding reference_samples/ and, optionally, defect_samples/")
    p.add_argument("--out", help="default: <root>/ivi_report")
    p.add_argument("--train-frac", type=float, default=0.6)
    p.add_argument("--cal-frac", type=float, default=0.2)
    p.set_defaults(fn=_cmd_eval_folder)

    p = sub.add_parser("fit-folder", help="build the model to use from your reference samples")
    folder_opts(p)
    p.add_argument("root")
    p.add_argument("--out", help="default: <root>/model")
    p.add_argument("--cal-frac", type=float, default=0.2)
    p.set_defaults(fn=_cmd_fit_folder)

    p = sub.add_parser("score-folder", help="score every photo in a folder with a model from fit-folder")
    backbone(p)
    p.add_argument("images", help="folder of photos")
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="scores.csv")
    p.add_argument("--evidence", help="folder for image + heat-map panels of rejected photos")
    p.set_defaults(fn=_cmd_score_folder)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())

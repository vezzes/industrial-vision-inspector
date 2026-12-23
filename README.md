# Industrial Vision Inspector

Defect inspection for products moving on a conveyor: find each product, follow it, judge it from several views,
fire the reject at the right moment, and log why.

It is the **line-level system around a defect detector**, not only the detector:

```mermaid
flowchart LR
    F[Camera frame] --> S[Segment products]
    S --> T[Track: one ID per product]
    T --> V[Collect ~10 views<br/>inside the inspection zone]
    V --> D[Patch-memory anomaly score<br/>per view]
    D --> P[Pool views: median<br/>= one score per product]
    P --> C{score > calibrated<br/>threshold?}
    C -- yes --> R[Schedule reject for the<br/>moment it reaches the gate]
    C -- no --> OK[Pass]
    P --> L[(SQLite log +<br/>evidence image)]
    L --> M[Monitor: more defects<br/>or drifting camera/light?]
    classDef default fill:#eef3f1,stroke:#1b6b5c,stroke-width:1.5px,color:#12201c
    classDef bad fill:#f8e3df,stroke:#a3361f,stroke-width:1.5px,color:#3a130b
    classDef good fill:#dff1e8,stroke:#1b6b5c,stroke-width:1.5px,color:#0f2a21
    class R bad
    class OK good
```

## Scope

- **Everything measured here is on simulated products**: a procedurally rendered cheese euro-block (a rectangular
  block seen from above, with random skew and flip, about 80 x 42 px in a 640 x 240 frame) with six defect kinds on a
  simulated blue belt.
- The backbone is an ImageNet ResNet-18 from the imgclsmob release (a GitHub release asset, pinned by SHA-256), not the
  torchvision weights.
- Not built: camera drivers, PLC/GPIO actuator code (the reject is a callback that prints), a dashboard, multi-camera
  stitching, product changeover handling.
- **Known limitation, found by the stress test:** two products that touch are segmented as one blob and are not split
  (see "Tight spacing" below).

## How it works, and why

| Decision | Why |
|---|---|
| **Train on conforming products only** (patch memory of ResNet-18 features, PatchCore-style, scored by nearest-neighbour distance) | On a real line, defects are rare, varied and arrive late. Nobody has a labelled set for the defect that will show up next month. |
| **Track products, decide once per product** | One product gets one identity, so the reject is aimed at *that* product, and ~10 views are pooled (median) into one score so that one blurred or glared frame cannot decide alone. The tracking part is demonstrated below; **a benefit of pooling was not measurable** in this simulation. |
| **Calibrate the threshold on item scores from the full pipeline**, on separate conforming production | The false-reject rate you ask for is then the one you get, because the threshold was set where it is measured: after tracking and pooling, not on single crops. |
| **Reject timing from the product's own tracked speed** | The reject fires when the product reaches the gate, using its measured velocity, not a fixed delay. |
| **Fail-safe for products that could not be judged** (lost track, too few views) | They are rejected and logged as `unverified`, never silently passed. Configurable (`unverified_policy`). |
| **Flat-field gain correction** of every crop by the belt level in the same frame | Meant to remove global lighting changes before scoring. Its measured benefit here is mixed and inconsistent (see results); it can be switched off by leaving `ref_level` unset. |
| **A monitor that separates two situations** | "Reject rate went up" (look upstream) is different from "scores of products that *passed* drifted" (the camera, lighting or a product variant changed: re-check and re-calibrate). |
| **Model files are `.npz` + JSON, never pickle** | A model file cannot execute code when loaded. A model trained with pretrained weights refuses to load against a random-initialised backbone, and the other way round. |

## Quick start

```bash
pip install -e ".[dev]"            # installs torch from PyPI (large)
ivi fetch-weights                  # downloads the pinned ResNet-18 weights, verifies SHA-256
ivi train --out models/demo        # fit on conforming products + calibrate the reject threshold (~5 min on 2 CPU cores)
ivi run --model models/demo --items 100        # simulated belt; writes runs/line.db, runs/evidence/*.png
ivi evaluate --model models/demo               # the frozen evaluation protocol (~25-30 min on 2 CPU cores), writes results/evaluation.json
python -m pytest                   # 126 tests (~3.5 min), no network and no weights needed
```

On real data (you download MVTec AD yourself; it is CC BY-NC-SA 4.0 and is not redistributed here):

```bash
ivi mvtec --root /path/to/mvtec_ad --category hazelnut --out results/mvtec_hazelnut.json
```

`ivi run --video file.mp4` feeds a recorded video (or a folder of frames) through the same line logic. To use the
inspector on your own product, see the next section.

## Use it on your own product

The detector is not specific to cheese: it learns what a product looks like from photos of conforming samples and
flags what differs. Training needs only photos of conforming product; photos of defects are optional and are used to
measure how many defects get caught, so they can be added as defects turn up on the line. Two ways in; the full guide is
[docs/ADAPTING.md](docs/ADAPTING.md).

**From photos** (no belt, no camera integration):

```bash
ivi init-folder my_product          # creates my_product/reference_samples/ and my_product/defect_samples/
# put 50-200 photos of conforming product into reference_samples/
# optional: photos of defective product into defect_samples/ (or defect_samples/<kind>/)
ivi eval-folder my_product          # measures on photos the model has not seen -> my_product/ivi_report/
ivi fit-folder  my_product          # builds the model to use -> my_product/model/
ivi score-folder new_photos/ --model my_product/model --out scores.csv --evidence rejects/
```

| Folder | Holds | Used for |
|---|---|---|
| `reference_samples/` | conforming product | training, the reject threshold, and the false-reject measurement (three separate parts) |
| `defect_samples/` | defective product, optionally one sub-folder per defect kind | measurement only: never training, never the threshold. Add to it as defects are found, then run `eval-folder` again |

`eval-folder` prints and saves the false-reject rate and the share of defect samples caught (with 95 % intervals),
AUROC per defect kind, the highest-scoring conforming photos and the lowest-scoring defects (as evidence images), and
warnings when there are too few photos to trust a number. Images of any size, in any folder or file name, are accepted
(a non-ASCII path used to break OpenCV on Windows; images are now decoded in memory).

**From line footage** (a fixed camera over a belt):

```bash
ivi preview-segmentation footage.mp4 --line-config line.yaml        # outlines what is found; prints area statistics
ivi train --train-video good_1.mp4 --cal-video good_2.mp4 --line-config line.yaml --out models/my_line
ivi run --video test.mp4 --model models/my_line
```

`line.yaml` (see `examples/line.yaml`) sets the inspection zone, reject-gate position, tracker and segmentation
(two methods: chromaticity for a warm product on a cool belt, or distance from the belt colour for any colours).

**On public data:** `ivi mvtec --root /path/to/mvtec_ad --category all --out results/mvtec_all.json` runs every
category of MVTec AD and prints image and pixel AUROC per category and on average.

## What it looks like

![Simulated cheese euro-blocks: one conforming block and the six defect kinds, at severity 0.8 (top) and 0.3 (bottom)](docs/simulated_products.png)

*The simulated product: a conforming block (normal variation includes size, ripeness tint, skew of up to 10 degrees, a
180-degree flip, pressed-edge shading, faint film wrinkles and a few small eyes) and the six defect kinds: mould, crack,
chip, blow-hole, discolouration, foreign object.*

![One frame of the line: tracked products, inspection zone, reject gate](docs/line_snapshot.png)

*One frame: every block has its ID; #62 and #61 were judged `reject` (red) and will be blown off at the gate; #63 and #64
are still being observed (yellow).*

![Evidence images for rejected products: the view and where the detector looked](docs/evidence.png)

*What the operator gets for each rejected product (the most anomalous view, with the anomaly map, score and limit). Left
to right, top to bottom: crack, foreign object, blow-hole, crack, mould, blow-hole.*

## Results (simulated euro-blocks, frozen protocol)

Protocol: `src/ivi/evaluate.py` (module docstring). Raw numbers: `results/evaluation.json`. Model: 150 conforming products for
the memory (3220 patches after subsampling), 500 other conforming products for the threshold, ImageNet ResNet-18 features.

Threshold 8.76 (calibrated for a 1 % false-reject rate on 500 separate conforming products). Test: 1028 conforming and 172 defective simulated products in 6 independent streams.

| Metric | Value |
|---|---|
| False rejects (conforming product rejected) | 1.4 % (14/1028; 95 % CI 0.8-2.3 %) |
| Defect recall at that threshold | 78.5 % (135/172; 95 % CI 71.8-84.0 %) |
| Item-level AUROC (threshold-free) | 0.973 |
| Precision at 15 % defect prevalence | 0.906 |
| Products that never got a decision / got two | 0 / 0 of 1194 |
| Reject fired on the intended product, within 20 px of the gate | 100.0 % (149/149; 95 % CI 97.5-100.0 %); median error 2.3 px |

**By defect kind**

| Kind | n | AUROC | Recall at threshold |
|---|---|---|---|
| blowhole | 24 | 0.993 | 79 % (19/24) |
| chip | 35 | 0.998 | 94 % (33/35) |
| crack | 35 | 0.985 | 83 % (29/35) |
| discoloration | 24 | 0.865 | 29 % (7/24) |
| foreign | 28 | 0.990 | 82 % (23/28) |
| mold | 26 | 0.988 | 92 % (24/26) |

**By defect severity** (0.1 barely visible .. 1.0 obvious)

| Severity | n | AUROC | Recall at threshold |
|---|---|---|---|
| 0.1-0.3 | 46 | 0.940 | 41 % (19/46) |
| 0.3-0.5 | 26 | 0.935 | 77 % (20/26) |
| 0.5-0.75 | 47 | 0.997 | 94 % (44/47) |
| 0.75-1 | 53 | 0.999 | 98 % (52/53) |

**Does pooling views help?** (threshold-free; the oracle threshold comes from the test goods themselves)

| Rule | AUROC | Recall at 1 % false rejects (oracle) |
|---|---|---|
| one view (the middle one) | 0.972 | 77 % |
| maximum over views | 0.972 | 78 % |
| median over views (used) | 0.973 | 77 % |

**Stress conditions** (250 products each, 15 % defective, same model and threshold)

| Condition | Conforming | False rejects | Defect recall | AUROC | Monitor alarms (item no.) |
|---|---|---|---|---|---|
| illumination wobble 20pct, flat field on | 208 | 3.4 % (7/208) | 88 % (37/42) | 0.978 | none |
| illumination wobble 20pct, flat field off | 212 | 1.9 % (4/212) | 97 % (37/38) | 0.996 | none |
| illumination dim 35pct, flat field on | 215 | 0.5 % (1/215) | 89 % (31/35) | 0.994 | none |
| illumination dim 35pct, flat field off | 213 | 0.5 % (1/213) | 73 % (27/37) | 0.994 | none |
| belt speed jitter 10pct | 206 | 1.9 % (4/206) | 82 % (36/44) | 0.994 | none |
| dense spacing 8px gaps | 207 | 3.4 % (7/207) | 85 % (29/34) | 0.960 | reject_rate (141) |
| strong motion blur 9px | 216 | 67.1 % (145/216) | 100 % (34/34) | 0.924 | reject_rate (100), score_drift (171) |

**Tracking under stress**

| Condition | Expected | Without decision | Two decisions | Decisions not matched | Unverified | Reject on the right product |
|---|---|---|---|---|---|---|
| illumination wobble 20pct, flat field on | 249 | 0 | 0 | 0 | 0 | 44/44 |
| illumination wobble 20pct, flat field off | 249 | 0 | 0 | 0 | 0 | 41/41 |
| illumination dim 35pct, flat field on | 249 | 0 | 0 | 0 | 0 | 32/32 |
| illumination dim 35pct, flat field off | 249 | 0 | 0 | 0 | 0 | 28/28 |
| belt speed jitter 10pct | 249 | 0 | 0 | 0 | 0 | 40/40 |
| dense spacing 8px gaps | 242 | 2 | 2 | 6 | 7 | 39/45 |
| strong motion blur 9px | 249 | 0 | 0 | 0 | 0 | 178/178 |

Speed: 36758 frames in 524 s including rendering them (70 frames/s on 2 CPU cores, no GPU); the simulator shares the process, so the pipeline alone is faster.


### How to read these numbers

- **The pipeline mechanics work in simulation under normal conditions.** No product was missed or judged twice (0 of
  1194), and the reject hit the intended product 149 times out of 149. No monitor alarm fired on the six main test
  streams.
- **The false-reject rate came out at 1.4 % (95 % CI 0.8-2.3 %) for a 1 % target**: consistent with the target, but
  the interval does not prove it is exactly met.
- **Where detection is weak:** discolouration (29 % recall, AUROC 0.87: a pale blotch is low in contrast) and subtle
  defects of any kind (41 % recall at severity 0.1-0.3). Overall recall is 78.5 % (CI 71.8-84.0 %), so roughly one
  defective block in five passes. A line owner needs to decide whether that is acceptable.
- **Pooling views showed no measurable gain.** AUROC is 0.972 / 0.972 / 0.973 for single view / maximum / median, and
  recall at 1 % false rejects is 77 / 78 / 77 % with 172 defects (a 95 % interval is about +-6 points). The rationale
  for pooling (one blurred or glared frame should not decide) is sound but is **not demonstrated** here: the simulator
  has no glare. The median stays because it is harmless and costs nothing, not because it was shown to help.
- **Flat-field correction: mixed, no consistent benefit.** With a 35 % dimmer scene it raised recall from 73 % to 89 %
  (27/37 vs 31/35) at the same 0.5 % false rejects; with +-20 % wobble it did the opposite, 3.4 % vs 1.9 % false
  rejects and 88 % vs 97 % recall. Each of these rows has only 35-42 defects, so these differences are within noise and point in
  opposite directions. A possible reason for the wobble result, not checked for this product: a saturated channel at
  +20 % gain cannot be restored by a gain correction. Practical reading: fix the exposure first; the correction is not
  a substitute.
- **Strong motion blur breaks the model**: 67 % of conforming products were rejected (all defective ones too). The monitor
  raised a reject-rate alarm, but only after 100 products, and a score-drift alarm after 171, which is late; focus or
  exposure problems should be caught faster.
- **Tight spacing breaks tracking.** With 8 px between blocks, 2 of 242 products got no decision, 2 got two, 6
  decisions could not be matched to a product, 7 were `unverified`, and the reject hit the intended product 39 times
  out of 45 (87 %). The cause was checked in a diagnostic run **outside the frozen protocol** (it changed nothing
  and tuned nothing): in 900 frames at this spacing 94 detections were two touching blocks merged into one blob of
  about 6400 px (a block is about 3100 px; the area limit is 7000, so the blob is not discarded), against none at
  normal spacing. A fix (split blobs by area or shape, or send them to `unverified`) is **not implemented**, because
  it would change the code after the final run.
- **Sample sizes in the stress rows are small** (34-44 defects each); differences of a few points between rows are
  noise.
- **The simulated block is much simpler than a real euro-block** (no vacuum film, label, glare, condensation or
  batch-to-batch variation). Treat the absolute numbers as an upper bound for the mechanics, not a forecast.

Protocol details and history: [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).

## Using it on a real line: what is left to do

1. **Segmentation** (`segment.py`) ships two methods (chromaticity, distance from the belt colour). A backlit, glossy or
   belt-coloured product needs another (backlight, trigger sensor, line-scan camera, a learned segmenter): replace
   `detect_items`, the rest of the system only needs a centroid and a mask per product.
2. **Touching products** are merged into one blob today (see "Tight spacing"): add splitting, or a trigger that
   guarantees a gap, before trusting a dense line.
3. **Geometry and tracker** are settings now (`line.yaml`), in the pixels of your camera; the belt must move towards
   larger x (`--rotate` otherwise).
4. **Actuator**: replace the printing callback in `ivi run` with the PLC/GPIO call, and measure the real latency
   between the command and the air blast; the simulator has none.
5. **Calibration data**: a few hundred *verified-conforming* products, photographed by the production camera, in
   production lighting. The quality of this set limits everything else.
6. **Validation**: a labelled set of real defects, even a small one, to measure recall; the false-reject rate can be
   measured on conforming product alone, recall cannot. Run in shadow mode first (see docs/ADAPTING.md).

## Project layout

```
src/ivi/
  sim/product.py, conveyor.py, export.py   procedural product, belt video with ground truth, dataset export
  segment.py     products out of a frame (two methods), flat-field crops
  track.py       centroid tracker (constant velocity + Hungarian assignment)
  features.py    ResNet-18 patch features          weights.py   pinned, hash-checked weights download
  detector.py    patch memory, anomaly maps        pipeline.py  train (simulator or footage), calibrate, save/load
  line.py        views -> one decision per product -> reject schedule, line settings
  folder.py      folder mode: reference_samples/ + defect_samples/ -> model, report, scoring
  video.py       frames from a video or a folder of images       preview.py   segmentation preview
  imageio.py     image reading/writing that works with any path
  store.py       SQLite log + evidence images      monitor.py   reject-rate and score-drift alarms
  evaluate.py    frozen protocol and metrics       mvtec.py     evaluation on MVTec-layout datasets
docs/            ADAPTING.md (your product), EVALUATION_PROTOCOL.md, figures
examples/        line.yaml
tests/           simulator, segmentation, tracker, line logic, detector, folder mode, footage, store, monitor, metrics, CLI, repo files
```

## Licence and provenance

MIT (see `LICENSE`). ResNet-18 weights: imgclsmob release v0.0.478 (MIT licensed code, ImageNet-trained
weights). MVTec AD is not included and has its own licence.

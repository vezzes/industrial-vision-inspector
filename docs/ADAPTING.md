# Using the inspector on your own product

## What transfers and what does not

| Part | Product-specific? |
|---|---|
| Detector (patch memory on ImageNet features), threshold calibration, report | No. It learns from photos of conforming product and flags what differs. No defect photos are needed to train. |
| Folder mode (`init-folder`, `eval-folder`, `fit-folder`, `score-folder`) | No. |
| Line layer: tracking, several views per product, one decision per product, reject timing, log, monitor | No, but it needs settings for your camera and belt (`examples/line.yaml`). |
| Segmentation (finding products in a frame) | Two methods ship: colour-chromaticity (warm product on a cool belt) and distance from the belt colour (any colours). A backlit, glossy or belt-coloured product needs its own. |
| The simulator, the euro-block, the numbers in the README | Yes. They describe simulated euro-blocks only. |

The numbers for your product come from running the commands below on your photos. Nothing in this repository has been
measured on your product.

## A. From photos (no line setup)

Use this first. It needs a folder of photos, no camera integration and no belt.

```bash
ivi init-folder my_product            # creates the two folders and a README.txt with these rules
```

```
my_product/
    reference_samples/     photos of conforming product
    defect_samples/        optional: photos of defective product, flat or one sub-folder per defect kind
```

1. Put **50 to 200** photos of conforming product in `reference_samples/` (at least 10 are required). They should show
   the normal variation: batches, positions, lighting you expect in production.
2. Optional: put photos of defective product in `defect_samples/`, in sub-folders named after the defect
   (`defect_samples/crack/`, `defect_samples/mould/`). More is better: with 20 per kind the 95 % interval on recall is still about +-20 points. **They are never used
   for training or for the threshold**, only to measure how many defects the model catches. You can start with none and
   add photos as defects are found on the line; run `eval-folder` again to see the updated catch rate.
3. `ivi eval-folder my_product` trains on 60 % of the reference photos, sets the threshold on 20 % and measures on the
   remaining 20 % plus all defect samples. Results go to `my_product/ivi_report/`: `report.json`, `scores.csv`,
   `evidence/` (images with the anomaly map) and the evaluation model.
4. `ivi fit-folder my_product` builds the model to use (80 % train, 20 % calibration) in `my_product/model/`.
5. `ivi score-folder new_photos/ --model my_product/model --out scores.csv --evidence rejects/` scores any folder of
   photos and writes an evidence image for each reject.

Useful options: `--size 384` (longer side of the working image; raise it for small defects, it costs time),
`--roi 0.2,0.2,0.8,0.8` (analyse only this part of each photo, as fractions), `--target-frr 0.05` (accept more false
rejects to catch more defects), `--weights file.pth` (use a local copy of the ResNet-18 weights; otherwise they are
downloaded once and verified).

### Taking the photos

* Same camera, lens, distance, lighting and background as where the model will run.
* One product, or one fixed field of view, per photo, framed the same way every time.
* Do not use consecutive frames of a video of the same product: near-duplicates in training and in the test part make
  the results look better than they are.
* Crop away what is not the product. Background that varies (neighbouring items, belt marks) makes conforming photos
  differ from each other and hides real defects. In a simulated example, the same photos scored image AUROC 0.90
  with the whole frame and 0.98 after a region of interest around the block was set (same split, defect recall at the
  threshold 46 % and 70 %; the region was chosen by hand after seeing the first result, so read it as an illustration of
  framing, not as an unbiased estimate).
* Photos with Cyrillic or other non-ASCII names and folder names are fine.

### Reading the report

* **False rejects on held-out reference samples**: how many conforming photos the model rejects, with a 95 %
  confidence interval. With 18 photos the interval is very wide (0 of 18 is compatible with a true rate of up to 18 %); the report says so.
* **Defect samples caught** and **AUROC**: recall at the threshold, and separation regardless of the threshold. A high
  AUROC with a low recall means the threshold is strict: raise `--target-frr` or give more reference photos.
* **By kind**: which defects the model sees and which it does not. Subtle changes of colour are the hardest.
* **Evidence** (`false_reject_candidate_*`, `missed_defect_*`): look at them. A rejected "conforming" photo is often a
  mislabelled or really defective one.
* **Warnings**: few calibration photos (the 1 % target needs about 100 to be resolved), few defect samples, mixed image
  shapes. Take them seriously.

## B. From line footage

Use this when products travel past a fixed camera and each one must be judged and rejected at a gate.

Prerequisites: a fixed camera; products move left to right in the picture (otherwise `--rotate 90|180|270`); products
do not touch (touching products are merged into one blob; see the README); two **different** recordings of
defect-free production, each with at least a few dozen products (a few hundred for the second one if you want a 1 %
false-reject target to be meaningful).

1. Copy `examples/line.yaml` and set `zone_x`, `gate_x` and the segmentation for your frame.
2. `ivi preview-segmentation footage.mp4 --line-config line.yaml --out preview.png` outlines every product it finds,
   writes the area in pixels, and prints the median and percentiles with starting values for `min_area` and
   `max_area`. Repeat until every product is outlined once and nothing else is. If nothing is found, change
   `segment.method` or the threshold.
3. `ivi train --train-video good_1.mp4 --cal-video good_2.mp4 --line-config line.yaml --out models/my_line`
   (a folder of numbered images works instead of a video; `--frame-stride 3` keeps every third frame when the camera
   records much faster than the belt moves). The first stretch builds the memory, the second sets the threshold
   through the full pipeline (tracking, pooling), so the false-reject target applies to decisions, not to single views.
4. `ivi run --video test.mp4 --model models/my_line` writes `runs/line.db`, evidence images and a snapshot, and prints a
   line for each reject. In production the printed line is replaced by the actuator call and the real latency between
   command and reject is measured.

On Windows, video files with non-ASCII names are copied to a temporary ASCII-named file before reading (an OpenCV
limitation); a folder of images has no such limit.

### Settings (`examples/line.yaml`)

| Setting | Meaning |
|---|---|
| `zone_x` | x range in which a product is inspected (its centre) |
| `gate_x` | x position of the reject actuator; the reject is scheduled for the frame the product reaches it, from the product's own tracked speed |
| `view_stride`, `min_views` | frames between two views; fewer views than the minimum and the product is `unverified` |
| `pooling` | `median` or `max` of the view scores |
| `unverified_policy` | `reject` (fail-safe) or `pass` for products that could not be verified |
| `track_gate_px`, `track_max_misses` | tracker: largest jump between frames; frames a product may disappear |
| `segment.method` | `chroma` or `belt_colour` |
| `segment.min_area`, `max_area` | product size limits in pixels |
| `segment.crop` | side of the crop given to the detector (multiple of 8) |

Unknown or misspelt settings are an error, not ignored.

## Commissioning checklist

1. Run the line in **shadow mode** first: decisions are logged and no product is rejected. Compare with what an
   inspector says about the logged evidence images.
2. Collect real defects (from rejects an inspector confirmed) into `defect_samples/` and run `eval-folder` for recall.
3. Re-fit when the product, the packaging or the lighting changes. The model flags anything different, including a new
   supplier's colour; the monitor's reject-rate and score-drift alarms are there to tell you.
4. Keep the fail-safe: a product that could not be followed or seen enough is rejected, not passed.

## Check on public data

`ivi mvtec --root /path/to/mvtec_ad --category all --out results/mvtec_all.json` runs every MVTec AD category (15 in the
public dataset) and prints image-level and pixel-level AUROC per category and on average. You download MVTec AD yourself
(CC BY-NC-SA 4.0); it is not redistributed here.

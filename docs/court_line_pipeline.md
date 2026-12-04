# Court-line segmentation: end-to-end pipeline

This document is the operating guide for the five-class court-line experiment.
It is deliberately honest about state: **as of 2026-12-03 no five-class model has
been trained, no held-out metric exists, and production still uses the classical
fallback.** Nothing below changes the IN/OUT/ON decision logic, `CourtSpec`,
`LandingDecisionEngine`, camera calibration files, or the ball detector.

Classes (fixed, never reorder): `0 baseline`, `1 sideline`, `2 kitchen_line`,
`3 centerline`, `4 other_court_line`.

## Stage map

| Stage | Tool / artifact | Status |
|-------|-----------------|--------|
| 1. Discover public sources | `tools/discover_court_line_datasets.py` → `data/court_lines/catalog/` | **run** — 30 sources catalogued |
| 2. Download free-licensed images | `tools/download_court_line_sources.py` → `data/court_lines/downloads/` | **run** — 79 Wikimedia files downloaded, 3 HTTP 429 errors |
| 3. Verify / dedupe / manifest | `tools/ingest_court_line_images.py` → `data/court_lines/raw/` | **run** — 57 usable, 22 exact duplicates, 0 quarantined |
| 4. Assisted proposals | `tools/assisted_court_line_labels.py` → `labels_assisted/` | **run** — proposals for 8 / 57 images |
| 5. Human review | `tools/court_line_review_web.py` → `labels/`, `review_status_web.json` | **not run** — 0 / 57 reviewed |
| 6. Quality gates | `tools/validate_court_line_dataset.py` → `validation_gates.{json,md}` | **run** — FAIL (expected) |
| 7. Leakage-safe split | `tools/prepare_court_line_dataset.py split` | **blocked** — needs labels |
| 8. Colab training | `notebooks/court_line_segmentation_yolo11m_colab.ipynb` | **not run** |
| 9. Held-out evaluation | `tools/evaluate_court_line_model.py` | **blocked** — needs checkpoint + labels |
| 10. Geometry benchmark | `tools/benchmark_court_geometry_pipeline.py` | **blocked** — needs checkpoint + labels |
| 11. Candidate packaging | `tools/promote_court_line_model.py` | **blocked** — needs eval + geometry reports |

## Current dataset inventory

`data/court_lines/raw/`:

* 57 unique free-licensed Wikimedia Commons photographs.
* Licences are recorded per image in `dataset_manifest.json` and
  `attribution.csv`; the downloads also keep per-file sidecars.
* 22 exact duplicates are listed in `manifest["rejected"]`, not counted.
* 0 quarantined files at the chosen thresholds (min side 320 px, min sharpness
  8, dHash distance 6).
* Quality summary: sharpness p10/p50/p90 = 1197 / 4858 / 9172; all 57 fall in
  the "normal" brightness bin, so lighting diversity is **unproven**.
* Court IDs are unknown for all 57 images. Do not invent venue IDs; add them
  only when the actual venue is known.
* The classical court-presence check detects a court in 8 / 57 images (the same
  8 that received assisted proposals) and does not detect one in 49. Those 49
  are **unverified, not automatically unusable**; inspect them in review.
* 8 images have classical candidate polygons in `labels_assisted/`; 49 have no
  candidate and need manual annotation or rejection/negative marking.

The current gate report is `data/court_lines/raw/validation_gates.md`. It fails
for the expected reasons: 57 < 300 images, 0 reviewed, all classes empty, 57
missing labels, 0 known courts. Training must not start while it fails.

## Reproduce the acquisition stages

```bash
python tools/discover_court_line_datasets.py --out data/court_lines/catalog

python tools/download_court_line_sources.py \
    --source wikimedia-Category_Pickleball_courts \
    --source wikimedia-Search_pickleball_court \
    --max-images 40 --out data/court_lines/downloads

python tools/ingest_court_line_images.py \
    --downloads data/court_lines/downloads \
    --raw data/court_lines/raw \
    --quarantine data/court_lines/quarantine \
    --min-side 320 --min-sharpness 8 --max-hash-distance 6

python tools/assisted_court_line_labels.py \
    --images data/court_lines/raw/images \
    --out data/court_lines/raw --orientation auto --min-score 0.35
```

Roboflow and gated Hugging Face sources are implemented but require
`ROBOFLOW_API_KEY` / `HF_TOKEN` in the environment. They are never written to
disk. Unknown or restricted licences are catalogued only.

## Human review

```bash
python tools/court_line_review_web.py build  --root data/court_lines/raw
python tools/court_line_review_web.py serve  --root data/court_lines/raw --port 8765
# open http://127.0.0.1:8765/
python tools/court_line_review_web.py report --root data/court_lines/raw
```

Reviewer actions: **A** accept, **R** reject, **S** skip, **N** negative,
left/right navigate. The page shows candidate polygons, lets you change each
polygon's class or delete it, and can toggle the original image. Accepted labels
are written to `labels/<stem>.txt`; every decision is appended to
`review_events.jsonl`; resumable status lives in `review_status_web.json` and
the flat `review_status.json` used by the OpenCV reviewer.

Rules:

* Assisted proposals are **never** ground truth. Correct orientation, occlusion,
  missing/extra lines and class before accepting.
* Accepting with zero remaining polygons records a **negative** image, not a
  positive label.
* To mark a specific line as class 4, change that polygon's class in the table.
  `other_court_line` is never proposed automatically.
* Polygon vertex editing remains in Labelme/CVAT; this UI is for fast
  accept/correct/reject decisions.

## Quality gates before training

```bash
python tools/validate_court_line_dataset.py \
    --root data/court_lines/raw \
    --split data/court_lines/split \
    --min-images 300 --min-reviewed 300 --min-class-instances 25 \
    --min-courts 3 --strict-courts
```

Targets: 300–500 reviewed images (1k–2k preferred), ≥25 instances per class,
≥3 courts, 0 invalid labels, 0 missing labels, no exact/near-duplicate or
frame-group leakage, a non-empty held-out test split, and demonstrated
lighting/venue diversity. Warnings must be reviewed and recorded; essential
failures stop training.

Then create the leakage-safe 70/20/10 split:

```bash
python tools/prepare_court_line_dataset.py split \
    --root data/court_lines/raw --output data/court_lines/split \
    --train 0.70 --val 0.20 --test 0.10 --seed 42

python tools/check_split_leakage.py \
    --raw data/court_lines/raw --split data/court_lines/split
```

Near-duplicate frames and paired-camera frames stay in one split. The test split
is never used for model selection.

## Training (Colab)

Open `notebooks/court_line_segmentation_yolo11m_colab.ipynb`. It:

1. checks the GPU/runtime and mounts Drive;
2. verifies the split layout and per-class instance counts, and refuses an empty
   or broken dataset;
3. runs the repository quality gate when the repo is present in Colab;
4. downloads the requested YOLO11-seg checkpoint and runs a real short smoke
   test (one epoch, 5 % of data) to catch CUDA/AMP/mask errors and measure step
   time and peak memory;
5. chooses the batch size from measured GPU memory;
6. trains with the fixed configuration in `config/court_lines_training.yaml`:
   `imgsz=960`, `epochs=120`, `patience=30`, `optimizer=AdamW`, `lr0=0.001`,
   `cos_lr=true`, `mosaic=0.2`, `close_mosaic=15`, `mask_ratio=2`,
   `overlap_mask=true`, `fliplr=0.5`, `flipud=0.0`, `mixup=0.0`,
   `copy_paste=0.0`, `seed=42`;
7. resumes from `weights/last.pt` after a disconnect;
8. validates on the held-out test split, writes an overlay for every test image,
   exports `best.pt`/`last.pt`, and writes `training_provenance.json` to Drive.

`yolo11s-seg.pt` is the quick baseline; `yolo11m-seg.pt` is the production
candidate. Cross-variant weights are not transferable — the `m` model trains
from its own COCO checkpoint, not from the `s` run. Do not claim any result
unless the notebook actually completed on real reviewed annotations.

The notebook is generated from `tools/build_colab_notebook.py`; edit the
generator and rebuild rather than hand-editing JSON.

## Held-out evaluation

```bash
python tools/evaluate_court_line_model.py \
    --model models/court_lines_best.pt \
    --data data/court_lines/split/dataset.yaml \
    --split test --imgsz 960 \
    --out output/court_lines_eval
```

Outputs `model_eval_report.{json,md}`, `val/` artifacts, a confusion matrix when
available, and `overlays/` for **every** test image. It records per-class mask
P/R/mAP50/mAP50-95, failed predictions, thin-line recall by band width
(`<4`, `4–8`, `8–16`, `≥16` px), inference latency (mean/p50/p95/max), and GPU
peak allocated/reserved memory. Metrics come from the executed Ultralytics run.

## Geometry benchmark

```bash
python tools/benchmark_court_geometry_pipeline.py \
    --model models/court_lines_best.pt \
    --data data/court_lines/split/dataset.yaml \
    --raw data/court_lines/raw \
    --out output/court_lines_geometry_benchmark
```

For each test image it derives a reference geometry from the human labels, runs
the model → `CourtLineGeometryEstimator`, runs the classical
`CourtBoundaryDetector`, then measures reliability, corner error (px and fraction
of diagonal), corner jitter over frame groups, line-to-paint alignment,
kitchen/centre consistency in feet, internal line error, failure rate and
latency. `overlays/` shows GT (green), segmentation (orange) and classical
(yellow). Model selection uses this report **and** mask metrics, never mAP alone.

## Candidate packaging (not production)

```bash
python tools/promote_court_line_model.py \
    --checkpoint runs/.../weights/best.pt \
    --eval-report output/court_lines_eval/model_eval_report.json \
    --geometry-report output/court_lines_geometry_benchmark/geometry_benchmark.json \
    --dataset-manifest data/court_lines/raw/dataset_manifest.json \
    --config config/court_lines_training.yaml \
    --name yolo11m_seg_v1
```

Default gates: mask mAP50 ≥ 0.60, mask mAP50-95 ≥ 0.30, recall ≥ 0.40 on classes
0–3, geometry reliability ≥ 0.80, corner error ≤ 3 % of diagonal, kitchen error
≤ 1.0 ft, failure rate ≤ 0.10. Class 4 recall is advisory only.

On success it copies the checkpoint to
`models/experiments/court_lines/<name>/candidate/` with `provenance.json`,
`PROMOTION.md`, `training_config.yaml` and `promotion_gates.json`; the original
checkpoint is preserved under `original/`. It never overwrites
`models/court_lines_best.pt`, never edits `config/settings.yaml`, and never
enables production. Enabling requires separate explicit approval and keeps the
classical fallback available.

## Resume here

The next external/manual action is **human annotation and review**:

1. Start the review UI on `data/court_lines/raw`.
2. Accept/correct/reject the 8 assisted proposals and annotate the remaining 49
   images (or mark unusable/negative ones); add class 4 polygons where present.
3. Add real `court_id` values only when the venue is known.
4. Expand the dataset to the gate targets with more free-licensed images or
   your own footage, preserving licences and attribution.
5. Re-run the quality gate, then the leakage-safe split, then the Colab notebook.

Do not train or claim metrics before the gate passes. Do not promote a model
without both evaluation reports and explicit approval.

## Artifact index

| Artifact | Path |
|---|---|
| Source catalogue | `data/court_lines/catalog/dataset_sources.{json,md}` |
| Download report | `data/court_lines/downloads/download_report.json` |
| Dataset manifest | `data/court_lines/raw/dataset_manifest.json` |
| Attribution | `data/court_lines/raw/attribution.csv` |
| Image quality report | `data/court_lines/raw/quality_report.{json,md}` |
| Assisted proposals | `data/court_lines/raw/labels_assisted/` |
| Review queue/status/events | `data/court_lines/raw/review_queue.json`, `review_status*.json`, `review_events.jsonl` |
| Review report | `data/court_lines/raw/annotation_review_report.{json,md}` |
| Quality gate report | `data/court_lines/raw/validation_gates.{json,md}` |
| Training config | `config/court_lines_training.yaml` |
| Colab notebook | `notebooks/court_line_segmentation_yolo11m_colab.ipynb` |
| Model evaluation | `output/court_lines_eval/` |
| Geometry benchmark | `output/court_lines_geometry_benchmark/` |
| Candidate provenance | `models/experiments/court_lines/<name>/candidate/` |

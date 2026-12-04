# Court-line segmentation integration

> Start with the end-to-end guide: [`court_line_pipeline.md`](court_line_pipeline.md).

The segmentation model is an **optional calibration source**, not a replacement
for the ball model or the IN/OUT logic. When enabled and a camera has no saved
calibration, the pipeline runs the court-line segmenter until it has enough
stable frames, turns the masks into a validated homography, and caches it for
the rest of the session.

```
frame ─► CourtLineSegmenter ─► masks (5 classes)
                                   │
                                   ▼
                        CourtLineGeometryEstimator
                    fit outer lines ─► corners ─► rotation
                    check kitchen/centre + alignment
                                   │
                     reliable ─────┴───── unreliable
                         │                    │
                 CourtCalibration      classical auto-detect
                 (cached per camera)   (existing fallback)
                         │                    │
                         └────► ball contact ─► IN / OUT / ON LINE / UNCERTAIN
```

## Enabling it

1. Train and evaluate a candidate (see
   [`court_line_training.md`](court_line_training.md) and
   [`court_line_evaluation.md`](court_line_evaluation.md)).
2. Package it with the promotion gate, which copies the checkpoint to a separate
   experiment folder and refuses to create the candidate unless both the model
   evaluation and geometry benchmark pass:

   ```bash
   python tools/promote_court_line_model.py \
       --checkpoint runs/segment/court_lines/weights/best.pt \
       --eval-report output/court_lines_eval/model_eval_report.json \
       --geometry-report output/court_lines_geometry_benchmark/geometry_benchmark.json \
       --dataset-manifest data/court_lines/raw/dataset_manifest.json \
       --config config/court_lines_training.yaml \
       --name yolo11m_seg_v1
   ```

   The tool writes `provenance.json`, `PROMOTION.md` and checksums under
   `models/experiments/court_lines/<name>/candidate/`. It never edits
   `config/settings.yaml`, never touches the ball detector, and does not enable
   production.
3. After **separate explicit approval**, copy the approved candidate to
   `models/court_lines_best.pt`.
4. In `config/settings.yaml` set `court_segmentation.enabled: true`.
5. Leave the camera `calibration` values as `null` so the segmenter is allowed
   to run. A camera with a saved calibration JSON never runs segmentation.

```yaml
court_segmentation:
  enabled: true
  path: models/court_lines_best.pt
  imgsz: 640
  conf: 0.25
  iou: 0.7
  device: auto
  every_n_frames: 30
  min_interval_s: 2.0
  required_hits: 2
  max_corner_jitter_px: 20.0
  min_line_confidence: 0.35
  max_alignment_fraction: 0.025
  max_internal_error_ft: 1.0
  require_internal: true
```

If the model file is missing or fails to load, the processor prints a warning
and continues with the classical boundary detector; it never crashes the run.

## Class roles

| id | name | role in geometry |
|---|---|---|
| 0 | baseline | Two best parallel segments are fitted to the two baselines. |
| 1 | sideline | Two best parallel segments are fitted to the two sidelines. |
| 2 | kitchen_line | Selects the correct 90°/180° rotation and measures internal consistency. |
| 3 | centerline | Distinguishes rotations that only the centre line can separate; internal consistency. |
| 4 | other_court_line | Available in predictions/overlays; **not** used for corner fitting in v1. |

Corners come only from class 0/1 intersections, so stray `other_court_line`
masks cannot invent a court boundary. Kitchen/centre masks never move the
corners; they only accept or reject the candidate rectangle.

## Reliability gate

`CourtLineGeometryEstimator` rejects a geometry (`reliable=False`) when any of
these holds:

* fewer than two usable baseline or sideline segments;
* the best outer-line alignment error exceeds `max_alignment_fraction` of the
  image diagonal (default 2.5 %);
* `require_internal` is true and no kitchen/centre line was detected;
* kitchen/centre deviation from the known 7 ft / centre positions exceeds
  `max_internal_error_ft` (default 1 ft);
* the mask union says the court fills nearly nothing or the whole frame;
* the best rotation is ambiguous (e.g. 180° symmetry with no internal lines).

`used_fallback` records geometries that only found the outer rectangle through
the hull fallback; those are also treated as unreliable.

Reliability is a geometry check, not a claim about model accuracy. A model can
be reliable on one venue colour and fail on another; that is why the model must
be evaluated per venue before enabling it.

## What happens when geometry is unreliable

1. `SegmentationCourtCalibrator.update()` returns `None`; the pipeline keeps
   `calibration = None`.
2. `CameraPipeline` then runs the existing classical auto-calibrator
   (`CourtBoundaryDetector`). It builds a white-line mask, merges Hough
   segments into line families, enumerates four-line quadrilaterals and
   validates the centre line through a court homography. On the three public
   clips it detects all 15 diagnostic frames with score 0.885–0.911 and
   centre-line alignment 0.93–1.00 (129–255 ms/frame on CPU).
3. If neither produces a calibration, the bounce contact has no court point.
4. `LandingDecisionEngine` reports `UNCERTAIN` with official ruling
   `UNDETERMINED` ("no calibrated camera observation for this bounce") — it
   does not guess.

Even with a calibrated court, the decision stays `UNCERTAIN` when measurement
uncertainty exceeds `decision.max_uncertainty_ft`, evidence is insufficient, or
the point is too close to a line for the current uncertainty
(`official_uncertain`). Segmentation quality therefore affects decisions only
through calibration quality, never by bypassing these checks.

## Caching and performance

* Segmentation runs only while a camera has **no** calibration. Once a
  calibration is cached, zero segmentation inference happens for that camera.
* Attempts are throttled twice: by `every_n_frames` and by `min_interval_s`
  (defaults ≈ 1 Hz at 30 fps, at most once per 2 s).
* `required_hits` consecutive consistent attempts are needed; corners must stay
  within `max_corner_jitter_px` or voting restarts.
* The cached artifact is the **calibration** (corners + homography + metadata),
  not a per-frame mask. Court masks do not need to be re-inferred every frame
  because a static camera's court geometry does not change.
* Each camera runs its own calibrator and saves its own calibration. When
  intrinsics are configured, `CourtCalibration.from_corners` also solves the
  camera pose, restoring full parallax-free contact estimation.
* `imgsz` 640 is a good CPU/GPU compromise; lower it only after measuring
  with `tools/benchmark_court_segmentation.py`. Latency numbers are not
  accuracy numbers.

## Verification

After a run, `session_summary.json` contains per-camera
`court_segmentation` stats: attempts, last error, inference time and the last
geometry report. A successful adoption has `attempts > 0`, a calibration
source containing `court-segmentation`, and `reliable: true` in the stored
`metadata.segmentation`.

Offline checks:

```bash
python tools/predict_court_lines.py --model models/court_lines_best.pt \
  --source path/to/frames --out output/court_lines --limit 20

python tools/evaluate_court_line_model.py \
  --model models/court_lines_best.pt \
  --data data/court_lines/split/dataset.yaml --split test \
  --out output/court_lines_eval

python tools/benchmark_court_geometry_pipeline.py \
  --model models/court_lines_best.pt \
  --data data/court_lines/split/dataset.yaml \
  --raw data/court_lines/raw \
  --out output/court_lines_geometry_benchmark

python tools/benchmark_court_segmentation.py --model models/court_lines_best.pt \
  --images path/to/frames --imgsz 480 640 960 --out output/court_seg_bench.json
```

`evaluate_court_line_model.py` reports per-class mask P/R/mAP50/mAP50-95,
confusion matrix, failed predictions, thin-line recall buckets, latency, GPU peak
memory and an overlay for every test image.
`benchmark_court_geometry_pipeline.py` measures corner error, corner jitter,
line-to-paint alignment, kitchen/centre consistency, internal error, failure rate
and latency for segmentation **and** the classical fallback on the same images.
`benchmark_court_segmentation.py` reports latency only. None of these substitutes
for the held-out evaluation and geometry benchmark together.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `court segmentation model not found` | `path` wrong or the weights were never trained. |
| `no kitchen/centre line to verify` | Annotate classes 2/3, or set `require_internal: false` only for a deliberate, measured trade-off. |
| `interior line error too large` | Wrong class labels or wrong `court.width_ft`/`length_ft`. |
| Geometry flickers between rotations | Court is symmetric and internal lines are weak; improve lighting/annotations, increase `required_hits`. |
| Calibration adopted but calls look biased | Verify the 20 × 44 ft outer-edge convention and that corners are ordered consistently; compare with `tools/calibrate_court.py`. |
| Slow on CPU | Raise `min_interval_s`, lower `imgsz`, or use a saved calibration so segmentation never runs. |

# Pickleball court-line segmentation: fine-tune and real-frame evaluation (2026-12-03)

Result in one line: a 5-class court-line segmenter was trained from the
pretrained YOLOv8n-seg backbone on provenance-tracked supervision and matches
real paint well on broadcast frames; it is **not deployed** because there is no
pixel ground truth for those frames and it shows label-set disagreement on the
photo review set.

## Supervision (never fabricated, never mixed with the human set)

| Source | Frames | Labels | Provenance |
|---|---|---|---|
| `data/court_lines/synth_20261203` | 240 | exact polygons for all 5 classes, by construction | `tools/build_court_line_synthetic_dataset.py`, seed 20261203; 140 images include `other_court_line` |
| `data/court_lines/pseudo_demo` | 48 accepted / 5 rejected | pseudo polygons | `tools/build_court_line_pseudo_dataset.py --teacher pose8`; `pseudo:pose8+white_line_snap`; per-image teacher fit stored in `pseudo_manifest.json` |
| `data/court_lines/raw` | 57 | **human-reviewed, untouched** | reserved for evaluation only |

Splits (`data/court_lines/seg_20261203`, manifest + `data.yaml`):
synthetic index ≥ 200 → val; broadcast clip `demo2` → val; every other frame
→ train. No image appears in two splits; human labels are never trained on.
Train: 241 images / 1675 instances. Val: 47 images / 326 instances.

## Training

```
PYTHONPATH=src python tools/train_court_line_seg.py \
    --data data/court_lines/seg_20261203/data.yaml \
    --epochs 12 --imgsz 384 --batch 8 --device auto
```

- device requested `auto` → resolved **cpu** (CUDA unavailable; torch threads=10)
- 12 epochs, 1066 s (17.8 min) on CPU
- weights: `experiments/court_seg_runs/yolov8n_seg_court_20261203/weights/best.pt`

Held-out validation (synthetic + broadcast pseudo; **not real-world accuracy**):

| Class | mask mAP50 | mask mAP50-95 | box mAP50 |
|---|---|---|---|
| baseline | 0.635 | 0.303 | 0.740 |
| sideline | 0.952 | 0.382 | 0.990 |
| kitchen_line | 0.675 | 0.313 | 0.784 |
| centerline | 0.767 | 0.328 | 0.848 |
| other_court_line | 0.264 | 0.102 | 0.300 |
| all | 0.659 | 0.286 | 0.732 |

## Real-frame proxies (53 broadcast frames, no GT)

`tools/evaluate_court_seg_real.py` samples the centre of every predicted line
polygon and measures distance to the painted white line.

- 149 / 176 predicted lines lie on real paint (median ≤ 3 px, hit-rate ≥ 0.5)
- 53 / 53 frames have at least one paint-aligned line; 28 / 53 have ≥ 3
- aligned by class: sideline 128, baseline 14, centerline 7, **kitchen 0**
- CPU latency (`benchmark_court_segmentation.py`): median 182 / 236 / 503 ms at
  imgsz 480 / 640 / 960; the full calibration gate accepted 0/8 sampled frames
  (missing kitchen evidence fails `require_internal`)

Photo review set (57 images, human labels untouched): the model fires on
50 / 51 reviewer-negative images. That is disagreement with the label set
(these are photo framings the reviewers judged unlabelable), not proof of
false positives — but it is enough to block deployment without real GT.

Classical Hough fallback on the same 53 broadcast frames: 52/53 "success",
but the quad is frequently on the wrong line family (already documented in
`experiments/court_model_survey/COURT_MODEL_SURVEY.md`).

## Integration smoke test (gated path)

Temporary config with `court_segmentation.enabled: true` and no calibration,
run on the synthetic dual session:

```
PYTHONPATH=src python -m pickleball_ai.live_dual_cli --config tmp/settings_seg.yaml \
  --video1 data/synthetic/dual/camera1.mp4 --video2 data/synthetic/dual/camera2.mp4 \
  --intrinsics1 ... --intrinsics2 ... --headless
```

- camera2: calibration accepted; corners within ~1 px of the synthetic pose
  calibration, but the corner **order is mirrored (x → 20 − x)**. Mirroring is an
  IN/OUT symmetry, so rulings stayed IN/OUT/OUT for the three synthetic bounces,
  but it would corrupt cross-camera fusion.
- camera1: 23 attempts rejected ("court corners are not plausible"); classical
  fallback also failed on this synthetic render.

## Decision

- `court_segmentation.enabled` remains **false**; `models/court_lines_best.pt` is
  untouched. The classical detector remains the default fallback.
- To go live, the remaining evidence gap is: pixel-accurate human labels on
  real frames (≥ 30 per class, including `other_court_line`), at least one
  dual-camera recording, and an orientation-normalisation check for mirrored
  corner order. A GPU is not required to train more epochs on this dataset
  (CPU run is 18 min), but the evaluation needs real labels.

## Reproduce

```
# 1. supervision
PYTHONPATH=src python tools/build_court_line_synthetic_dataset.py \
    --out data/court_lines/synth_20261203 --count 240 --overwrite
PYTHONPATH=src:tools python tools/build_court_line_pseudo_dataset.py \
    --images data/court_lines/pseudo_demo/images --out data/court_lines/pseudo_demo --teacher pose8

# 2. dataset assembly (see data/court_lines/seg_20261203/manifest.json for the split rule)

# 3. train + held-out val
PYTHONPATH=src python tools/train_court_line_seg.py \
    --data data/court_lines/seg_20261203/data.yaml --epochs 12 --imgsz 384

# 4. real-frame proxies
PYTHONPATH=src:tools python tools/evaluate_court_seg_real.py \
    --model experiments/court_seg_runs/yolov8n_seg_court_20261203/weights/best.pt \
    --out experiments/court_seg_runs/yolov8n_seg_court_20261203/real_eval.json
```

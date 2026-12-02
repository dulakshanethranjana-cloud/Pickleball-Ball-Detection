# Public datasets and pretrained models: verified comparison

Status date: **2026-12-02**. Scope: Phase 1 (collection and validation) of the live
line-calling build. Nothing here is a training result or a real-world accuracy
claim; every number was measured on local files or read from the source page
named below.

Reproduce the local checks:

```bash
python tools/validate_ball_dataset.py --root data/raw/kailucks --dedupe-sample 300
python tools/validate_ball_dataset.py --root data/dataset --dedupe-sample 300
python tools/validate_ball_dataset.py --root data/dataset_ft --dedupe-sample 300
```

## 1. Local ball data, as measured

| Dataset | Images | Boxes | Empty labels | Classes | Label format | Licence | Result |
|---|---|---|---|---|---|---|---|
| `data/raw/kailucks` | 11,721 (all in `train`; `valid`/`test` empty) | 14,830 | 1,508 | 1 (`ball`) | YOLO txt, normalized | CC BY 4.0 | 0 missing labels, 0 malformed, 0 out-of-range |
| `data/dataset` | 2,227 train + 300 val | 3,490 + 242 | 220 + 60 | 1 (`pickleball`) | YOLO txt | derived (see sources) | clean; no sampled cross-split duplicates |
| `data/dataset_ft` | 3,827 train + 300 val | 5,418 + 242 | 220 + 60 | 1 (`pickleball`) | YOLO txt | derived + teacher labels | clean; no sampled cross-split duplicates |
| `data/synthetic_large` | 900 | generated | — | 1 | YOLO txt | generated locally | test fixture only |

Source of the raw export: its own `README.dataset.txt` / `data.yaml` identify
**Roboflow `pickleball-wavrj/auto_label_yolo_s`, version 6** (exported
2026-03-02), licence **CC BY 4.0**, one class `ball`. Earlier project notes call
the same 11,721-frame set the "kailucks" Kaggle mirror; the Roboflow project is
the authoritative metadata available locally. The raw export ships only a
`train` split, which is why `tools/build_dataset.py` re-splits by match id
instead of trusting the export's split.

Annotation geometry (measured over all 14,830 raw boxes):

* median box width = 2.19% of image width, 95th percentile = 4.69%, max = 20.6%;
* median box height = 3.89% of image height, 95th percentile = 9.17%, max = 32.2%;
* at 1280x720 a median box is about 28x28 px, i.e. a genuinely small-object set;
* 1,508 frames have no boxes and are kept as natural hard negatives.

## 2. Other public ball datasets

| Dataset / source | Images | Classes | Annotation | Licence | Verified locally | Suitability | Limitations |
|---|---|---|---|---|---|---|---|
| Roboflow `dataset-w4lqc/pickle-ball` v3 | 478 source images (1,145 with augmentations) | 2: `pickle ball`, `pickel ball` | object-detection boxes | CC BY 4.0 | no (page metadata only) | external close-up test/training diversity | duplicate spellings must be merged; small; a Roboflow download link/API key may be needed |
| Roboflow `thys-workspace-pfaeb/pickleball-ball-9lznj` | 49 source images (145 with augmentations) | 2: `ball`, `pickleball-ball` | object-detection boxes | CC BY 4.0 | no (page metadata only) | external close-up sanity set | 48/1 train-val split, far too small to train on |
| Hugging Face `helix-ai/picklecam` | 2,310 images | 3: `game_on` 1,279, `game_off` 692, `discard` 339 | **image classification only** | not stated on the dataset page | yes (`data/raw/picklecam.parquet`) | teacher-labelled close-ups and off-frame negatives | no boxes; licence must be confirmed before redistribution |
| Wikimedia Commons via `tools/fetch_wikimedia.py` | 17 downloaded | none | none (source photos) | mixed: CC0 8, CC BY-SA 4.0 7, CC BY 2.0 1, public domain 1 | yes (`data/raw/web/attribution.csv`) | teacher-labelled close-up balls | no annotations, tiny set, attribution obligations vary per file |
| `data/raw/balls12k.zip` | 12,760 | ball **classification** incl. billiards | image labels | not recorded locally | archive inspected only | not used | wrong domain and no detection boxes |

The two Roboflow ball datasets must be downloaded through Roboflow (which may
require an account/API key) and re-validated with
`tools/validate_ball_dataset.py` before being used. They are **not** in the
training set today.

## 3. Public court datasets

Verified in [`court_line_dataset.md`](court_line_dataset.md): all three public
pickleball court sets are **whole-court region masks**, not per-line labels.

| Source | Images | Task / classes | Licence | Why it is not usable as-is |
|---|---|---|---|---|
| Roboflow `testworkspace-i8nb1/pickleball-court-line-dvjn8` | 4,114 | segmentation, one class `Court` | CC BY 4.0 | a court mask cannot be converted into the five line classes |
| Roboflow `osler/pickleball-court-line-wwxiy` | 4,114 | segmentation, one class `Court` | not stated on page | same, plus licence unconfirmed |
| Roboflow `gideons/pickleball-court` | 120 | segmentation, one class `court` | CC BY 4.0 | same |

Consequence: there is still **zero annotated five-class line data**. The
five-class segmentation model remains untrained, and the repository's court
geometry currently relies on calibration (homography / camera pose) or the
classical line detector.

## 4. Model weights on disk

All checksums were recomputed on 2026-12-02.

| File | MD5 | Size | Task / classes | Provenance | Role |
|---|---|---|---|---|---|
| `models/pickleball_yolov8n.pt` | `e4cccb7a9cde9f5276a350c8ca603df5` | 6.0 MB | detect, 1 (`item`) | 13 epochs from COCO `yolov8n.pt` on `data/dataset`, imgsz 448 (`runs/pickleball_v1`) | **current deployment weight, preserved** |
| `models/pickleball_yolov8n_ft2.pt` | `476064b24ff83ec2153d89d050be72b6` | 6.0 MB | detect, 1 (`pickleball`) | 6-epoch fine-tune from the deployment weight on `data/dataset_ft`, imgsz 416 (`runs/pickleball_ft2`) | candidate, not deployed |
| `models/pickleball_yolov8n_broadcast.pt` | `e4cccb…` (identical to deployment) | 6.0 MB | detect, 1 | byte-identical backup copy | backup only |
| `models/teachers/pickleball-12s.pt` | `68913e0f…` | 55 MB | detect, 1 (`ball`) | external Roboflow 12s teacher | auto-labelling only |
| `models/teachers/pickleball-person-yolov8n.pt` | `8361d2be…` | 6.0 MB | detect, 2 (`person`, `pickleball`) | external teacher | auto-labelling only |
| `models/pretrained/yolov8n.pt` | `95a24496…` | 6.3 MB | detect, 80 COCO | Ultralytics COCO | backbone/COCO baseline; has **no** pickleball class |
| court-line segmentation | — | — | — | not trained | disabled in `config/settings.yaml` |

Training-time validation recorded in `results.csv` (these are **not**
independent benchmarks; the same validation split guided model selection):

| Run | Epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| `runs/pickleball_v1` | 13 | 0.750 | 0.656 | 0.710 | 0.344 |
| `runs/pickleball_ft2` | 4 | 0.665 | 0.603 | 0.610 | 0.297 |

The deployment checkpoint stores its single class as `item`; the detector
resolves it because `_ball_class_ids` falls back to every class when no name
contains `pickle`/`ball`. This is harmless today but is a naming inconsistency
worth fixing only when a new weight is explicitly approved.

### Measured model comparison

`tools/benchmark_ball_models.py` runs every model on the same 300 validation
images (242 boxes, 60 empty) at imgsz 512, confidence floor 0.05, and reports
operating precision/recall at confidence 0.25 with IoU 0.5 matching:

```bash
python tools/benchmark_ball_models.py --data data/dataset --imgsz 512
```

| Model | Precision | Recall | F1 | AP50 | CPU ms/image |
|---|---|---|---|---|---|
| `pickleball_yolov8n_ft2.pt` (candidate) | 0.714 | 0.661 | 0.687 | **0.702** | 134 |
| `pickleball_yolov8n.pt` (deployment) | 0.691 | **0.674** | 0.682 | 0.630 | 144 |
| `teachers/pickleball-12s.pt` | 0.510 | 0.215 | 0.302 | 0.224 | 429 |
| `teachers/pickleball-person-yolov8n.pt` | 0.846 | 0.091 | 0.164 | 0.088 | 96 |
| `pretrained/yolov8n.pt` (COCO `sports ball`) | 0.510 | 0.103 | 0.172 | 0.085 | 115 |

Interpretation:

* The two project weights are clearly the strongest on this domain; the
  fine-tune buys AP50 and precision but is **not deployed** without approval.
* The high precision of the person/ball teacher is an artefact of detecting
  very few boxes (22 true positives); recall is unusable.
* COCO `sports ball` is not a pickleball detector.
* These are validation-split numbers, not real-camera accuracy. The split is
  match-disjoint from training but was used for model selection.

## 5. Leakage and duplication

* `tools/build_dataset.py` splits by match id, so frames from one rally never
  appear in both train and validation. Crops inherit their source match.
* dHash sampling (300 images/split, Hamming ≤ 5) found **no cross-split
  duplicate groups** in `data/dataset` or `data/dataset_ft`.
* The raw broadcast export is a video-derived set: sampling 300 frames found 17
  near-duplicate groups **within** the single train split. This is expected and
  is why match-level splitting, not per-image dedupe alone, is required.
* `data/dataset_ft` mixes real broadcast crops with teacher-labelled Wikimedia
  photos; any teacher error is inherited. Treat it as assisted, not gold.

## 6. Phase status after this inspection

| Area | Implemented | Tested (synthetic) | Tested (public data) | Needs real camera | Missing |
|---|---|---|---|---|---|
| Ball detection (A) | yes, YOLOv8n wrapper + fallback colour detector | yes | integrity verified (section 5); 300-image benchmark measured (section 4) | yes (lighting/blur/occlusion) | real-camera benchmark; independent held-out set |
| Court lines (B) | geometry, calibration, classical detector, seg infrastructure | yes | public sets verified as unusable for lines | yes | annotated five-class data / trained model |
| Tracking (C) | Kalman + Hungarian + coasting | yes | no | yes | public-data trajectory evaluation |
| Bounce/first contact (D) | parabola bounce detector + phase state machine; only `first_contact` is scored | yes | no | yes | rolling/stopped heuristics need real footage validation |
| Decision engine (E) | IN / OUT / ON, official ON→IN mapping, UNCERTAIN | yes | no | yes | dual-camera validation on a real court |
| Live cameras (F) | grabber, calibration, tracking, phase, decision, stills/replays in one window (`pickleball_ai.live_cli`) | yes (video file) | no | yes | real USB/RTSP run; multi-camera live sync |

Status by evidence level:

* **Implemented**: all of A–F have code paths; A/B/E/F reuse existing modules.
* **Tested with synthetic data**: tracking, bounce phases, decision engine,
  evidence writing, and the live line caller (IN, IN-on-line → UNCERTAIN for a
  single viewpoint, OUT) through `tools/run_synthetic_e2e.py`.
* **Tested with public data**: ball detector integrity (section 5) and the
  measured benchmark in section 4 (relative comparison only).
* **Requires real camera validation**: everything that depends on real
  calibration, real ball blur, real bounce physics, and lighting.
* **Not implemented**: trained five-class line model (blocked on annotations);
  live multi-camera synchronised fusion (the dual-camera processor is offline).


## 7. What was deliberately not done

* No training was run or restarted; no weight was overwritten.
* No accuracy is claimed for public broadcast frames or real cameras.
* The two small Roboflow ball sets were not downloaded, because their licence
  and annotation format must be re-checked at download time and a Roboflow
  account may be required.
* The whole-court masks were not converted into line labels; that would create
  fabricated supervision.

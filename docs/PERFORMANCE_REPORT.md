# Performance Report — measured results of the test matrix

All numbers in this file were measured by `tools/run_test_matrix.py` on the build
machine in two passes:

* **2026-12-27** — the original 12-combination matrix (`results/test_results/comparison/`,
  24 per-combination JSON reports). Sections 2–6 below.
* **2026-12-28** — the five-required-model comparison on the same recorded clip
  (`results/test_results/comparison_five_models/`). Section 7.

Numbers are copied from `comparison_*.csv` and the per-combination JSON reports in
those folders. Nothing here is estimated or projected.

> **What these numbers are and are not**
>
> * **Synthetic calibrated stereo fixture** (`tests/fixtures/synthetic_dual`,
>   100 frames, 2 rendered cameras, exact generated ground truth and exact
>   generated calibration): measures detection recall against ground-truth
>   projections, tracking continuity, geometric 3D accuracy of the
>   triangulation + UKF chain, forecast error and throughput. It is a
>   **simulation**, not real-footage accuracy.
> * **Recorded real clip** (`tests/fixtures/recorded/demo.mp4`, 387 frames,
>   1280×720 @ 30 fps, one camera, 2D only): the detector and trackers run on
>   real pickleball footage, but the clip has **no ground-truth labels**, so
>   only descriptive metrics are reported (detection rate, distinct IDs, ID
>   switches, track coverage, smoothness, speed, throughput). They are **not**
>   accuracy figures. This applies equally to the five-model comparison in
>   section 7 — a model that detects "more" is not thereby more correct.
> * **Two of the five required models return zero detections on that clip** and
>   their rows are smoke tests, not capability measurements: TrackNetV4's only
>   checkpoint is this project's own 1-epoch/8-sample CPU artifact (§7.3), and
>   DEIMv2's is a generic MS COCO release whose `sports ball` head peaks at 0.09
>   on 1280×720 footage (§7.4). Neither was replaced, retrained or given a fake
>   threshold.
> * **No physical dual-camera / GoPro hardware** was available on the build
>   machine. Live-camera throughput was smoke-tested on the host's virtual
>   devices without a ball in view (section 5) and is not a benchmark.

## 1. Test environment

| Item | Value |
|---|---|
| OS | Windows 11 (10.0.26300), x64 |
| CPU | 12th Gen Intel Core i5-1235U (10 cores, 12 logical threads), no NVIDIA GPU |
| RAM | 8.2 GB total; per-process RSS reported below |
| Python | 3.13.3 |
| Packages | torch 2.10.0+cpu, ultralytics 8.4.154, opencv-python 5.0.0, numpy 2.4.1, scipy 1.17.0, PyYAML 6.0.3, psutil 7.2.2 (+ `safetensors`, `huggingface_hub`, `faster_coco_eval`, `torchvision` for DEIMv2) |
| Detection | shared single detector instance; Ultralytics adapters at `imgsz: 640`, `conf_threshold: 0.05`, `iou_threshold: 0.45`, `max_detections: 5`, device `cpu`; heatmap/bbox non-Ultralytics models at their official input sizes and thresholds (section 7) |
| Combinations (2026-12-27 pass) | 12 registered at the time, 8 runnable per suite × 2 suites = 16 runs |
| Combinations (2026-12-28 pass) | 25 registered (the five required models + both baselines × the available trackers); 21 available, 4 unavailable; **15 recorded-clip runs covering all five required models** (section 7) |
| Unavailable combinations | MonoTrack (2) and SynthNet (2) — no pretrained weights are published for either; recorded as UNAVAILABLE with the reason, never benchmarked. `tracknetv4` is now available because a checkpoint exists, but it is a **smoke artifact** (section 7 caveat) |

Throughput caveat: the whole matrix ran sequentially on one shared unlocked
machine, so the first run of each suite is slower (cold page cache, CPU
frequency ramp). FPS differences of 10–20 % between runs of the same model
(e.g. YOLO11n 317.9 ms vs 214.9 ms per frame) are host-load noise, not a
property of the tracker — the tracker itself costs 1.2–3.1 ms per frame in
every run, and detection is 90–95 % of frame time.

## 2. Synthetic calibrated stereo fixture (100 frames, 2 cameras, exact GT)

| Combination | Det recall c1/c2 | Det precision c1/c2 | Track coverage c1/c2 | ID switches c1/c2 | Track rmse px c1/c2 | Raw tri rmse m | UKF state rmse m | Coast mean m | Pred err @0.2 s m | Recon conf | FPS | Frame ms | Detect ms | Track ms | Tri+3D ms | CPU % | RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11n_ball_BYTETRACK | 0.84/0.97 | 1.00/1.00 | 0.82/0.97 | 0/0 | 3.33/3.11 | 0.0249 | 0.0194 | 0.0335 | 0.0689 | 0.934 | 3.35 | 333.0 | 317.9 | 2.55 | 4.16 | 97.4 | 507 |
| YOLO11n_ball_OCSORT | 0.84/0.97 | 1.00/1.00 | 0.84/0.97 | 0/0 | 3.29/3.11 | 0.0248 | 0.0194 | 0.0413 | 0.0731 | 0.914 | 4.72 | 227.9 | 214.9 | 2.53 | 4.06 | 91.3 | 412 |
| YOLO11n_ball_OCSORT_UKFMOTION | 0.84/0.97 | 1.00/1.00 | 0.84/0.97 | 0/0 | 3.29/3.11 | 0.0384 | 0.0288 | 0.0398 | 0.0851 | 0.924 | 4.77 | 221.1 | 206.8 | 2.47 | 3.89 | 90.6 | 411 |
| YOLO11n_ball_UKF | 0.84/0.97 | 1.00/1.00 | 0.84/0.97 | 0/0 | **2.23/2.18** | 0.0179 | **0.0138** | 0.0407 | 0.0760 | 0.915 | 5.10 | 201.7 | 189.0 | 2.70 | 3.81 | 89.3 | 399 |
| YOLOv8n_ball_BYTETRACK | 0.74/1.00 | 1.00/1.00 | 0.68/1.00 | 0/0 | 3.11/3.14 | 0.0246 | 0.0192 | 0.0197 | 0.1483 | 0.865 | **5.47** | 187.0 | 176.3 | 2.02 | 2.99 | 87.2 | 405 |
| YOLOv8n_ball_OCSORT | 0.74/1.00 | 1.00/1.00 | 0.74/1.00 | 0/0 | 3.00/3.14 | 0.0240 | 0.0188 | 0.0212 | 0.1418 | 0.840 | 5.05 | 211.5 | 199.2 | 2.36 | 3.59 | 89.7 | 405 |
| YOLOv8n_ball_OCSORT_UKFMOTION | 0.74/1.00 | 1.00/1.00 | 0.74/1.00 | 0/0 | 3.00/3.14 | 0.0383 | 0.0291 | 0.0297 | 0.1560 | 0.837 | 4.59 | 259.4 | 245.7 | 2.51 | 3.44 | 90.9 | 405 |
| YOLOv8n_ball_UKF | 0.74/1.00 | 1.00/1.00 | 0.74/1.00 | 0/0 | 2.12/2.22 | **0.0175** | 0.0126 | **0.0134** | 0.1343 | 0.858 | 4.20 | 258.1 | 244.3 | 3.05 | 4.02 | 92.8 | 395 |

Measured-update / coasted breakdown (3D estimator), triangulation success and
confidence details:

| Combination | tri ok / attempts | `measured` updates | `predicted` (coasted) | UKF mean err m | UKF p95 m | UKF max m | Pred @0.1 s mean m | Pred @0.2 s mean / rmse / p95 m | Pred @0.3 s mean m |
|---|---|---|---|---|---|---|---|---|---|
| YOLO11n_ball_BYTETRACK | 82/82 | 76 | 5 | 0.0152 | 0.0245 | 0.0947 | 0.0490 | 0.0689 / 0.1383 / 0.2175 | 0.1041 |
| YOLO11n_ball_OCSORT | 84/84 | 78 | 7 | 0.0153 | 0.0259 | 0.0947 | 0.0499 | 0.0731 / 0.1404 / 0.2359 | 0.1111 |
| YOLO11n_ball_OCSORT_UKFMOTION | 84/84 | 0 * | 6 | 0.0225 | 0.0388 | 0.1349 | 0.0590 | 0.0851 / 0.1458 / 0.2416 | 0.1233 |
| YOLO11n_ball_UKF | 84/84 | 77 | 7 | **0.0118** | 0.0211 | **0.0581** | **0.0467** | 0.0760 / 0.1437 / 0.2644 | 0.1159 |
| YOLOv8n_ball_BYTETRACK | 68/68 | 53 | 8 | 0.0143 | 0.0260 | 0.0860 | 0.0731 | 0.1483 / 0.3001 / 0.8130 | 0.2627 |
| YOLOv8n_ball_OCSORT | 74/74 | 59 | 11 | 0.0141 | 0.0240 | 0.0860 | 0.0716 | 0.1418 / 0.2875 / 0.7717 | 0.2482 |
| YOLOv8n_ball_OCSORT_UKFMOTION | 74/74 | 0 * | 11 | 0.0216 | 0.0378 | 0.1298 | 0.0806 | 0.1560 / 0.2953 / 0.7881 | 0.2655 |
| YOLOv8n_ball_UKF | 74/74 | 59 | 10 | **0.0103** | **0.0166** | 0.0582 | 0.0663 | 0.1343 / 0.2695 / 0.7131 | 0.2432 |

\* With the UKF motion filter active, triangulation runs on UKF-filtered 2D
centres, so those points are labelled `estimated (triangulation_ukf2d)` and
never counted as `measured`. This is the measured/predicted separation working
as intended; it is also why the raw-triangulation row for `_OCSORT_UKFMOTION`
is directly comparable with the other raw-triangulation rows.

Observations (synthetic):

* **Detection.** Both models reach precision 1.00 on the clean rendered
  frames. YOLO11n-ball finds more frames of the fast ball on camera 1 (recall
  0.84 vs 0.74) and on camera 2 (0.97 vs 1.00 once). More detections → more
  triangulated frames (84/74 vs 82/68 per camera) and smaller forecast error.
* **Tracking.** All three trackers have 0 ID switches on both cameras. The UKF
  tracker gives the lowest pixel error against ground truth (2.1–2.2 px vs
  ~3.0–3.3 px), which propagates to the lowest raw-triangulation (0.0175–0.0179
  m) and UKF-state error (0.0126–0.0138 m). ByteTrack/OC-SORT are close behind
  (0.024–0.025 m raw).
* **UKF motion filter.** On this fast synthetic ball, filtering the 2D
  centroid before triangulation **worsened** the 3D results (raw rmse 0.038 m
  vs 0.025 m, UKF state 0.029 m vs 0.019 m) and forecast error, because the
  2D filter lags abrupt direction changes at the bounce. It does not change
  tracking metrics in this fixture (tracker sees raw detections). It remains
  available as an optional component (`motion_filter: ukf`), not the default.
* **3D reconstruction.** Raw triangulation error 1.8–3.8 cm rms, UKF state
  1.3–2.9 cm rms, coasted (predicted, not measured) positions 1.3–4.1 cm mean.
  Reconstruction confidence 0.84–0.93 (it drops whenever the ball is coasting
  or the fewer-detection YOLOv8n model loses a frame). Every triangulation
  attempt that the pipeline made succeeded (82/82 … 68/68); the gap between
  100 frames and 68–84 triangulated frames is detection misses, not
  triangulation failures.
* **Prediction.** At 0.2 s ahead YOLO11n-ball combinations average 6.9–8.5 cm
  error, YOLOv8n-ball 13.4–15.6 cm; at 0.3 s, 10.4–12.3 cm vs 24.3–26.6 cm,
  with worse tails (p95 0.71–0.81 m for YOLOv8n) because more frames are
  coasted (no fresh measurement) and the forecast drifts across bounces.

## 3. Recorded real clip (monocular, 387 frames, 1280×720, no labels)

| Combination | Detection rate | Det / frame | Mean top score | Continuity | Tracked coverage | Distinct IDs | ID switches | Mean confidence | Accel p95 px/s² | FPS | Frame ms | Detect ms | Track ms | CPU % | RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11n_ball_BYTETRACK | 0.8605 | 1.165 | 0.462 | 1.00 | 0.7545 | 11 | 12 | 0.403 | 911.5 | 7.71 | 145.0 | 138.1 | 1.54 | 94.8 | 393 |
| YOLO11n_ball_OCSORT | 0.8605 | 1.165 | 0.462 | 1.00 | 0.7959 | 7 | 10 | 0.406 | 1085.9 | 8.80 | 122.3 | 115.9 | 1.41 | 92.7 | 367 |
| YOLO11n_ball_OCSORT_UKFMOTION | 0.8605 | 1.165 | 0.462 | 1.00 | 0.7959 | 7 | 10 | 0.406 | 1085.9 | 9.48 | 110.8 | 103.7 | 1.35 | 89.8 | 356 |
| YOLO11n_ball_UKF | 0.8605 | 1.165 | 0.462 | 1.00 | 0.7752 | 12 | 14 | 0.406 | 966.4 | 10.23 | 101.8 | 95.6 | 1.81 | 87.7 | 360 |
| YOLOv8n_ball_BYTETRACK | 0.9070 | 1.003 | 0.625 | 1.00 | 0.8760 | 5 | 4 | 0.588 | **626.0** | **10.46** | 98.3 | 92.6 | 1.22 | 88.5 | 364 |
| YOLOv8n_ball_OCSORT | **0.9070** | 1.003 | **0.625** | 1.00 | **0.9044** | **3** | **2** | 0.587 | 647.7 | 9.82 | 107.6 | 101.6 | 1.35 | 90.0 | 354 |
| YOLOv8n_ball_OCSORT_UKFMOTION | 0.9070 | 1.003 | 0.625 | 1.00 | 0.9044 | 3 | 2 | 0.587 | 647.7 | 9.75 | 111.7 | 104.8 | 1.37 | 90.3 | 362 |
| YOLOv8n_ball_UKF | 0.9070 | 1.003 | 0.625 | 1.00 | 0.9018 | 11 | 15 | 0.588 | 877.2 | 10.16 | 101.4 | 94.7 | 1.77 | 90.2 | 354 |

Definitions: *detection rate* = frames with ≥ 1 detection / 387; *det / frame*
= mean detections per frame (a value > 1 means the model also fires on
non-ball objects or duplicates); *continuity* = fraction of consecutive frames
where a primary track existed; *tracked coverage* = frames whose target was
`tracked` (matched a detection) rather than coasted; *distinct IDs* = unique
track IDs selected as primary; *ID switches* = changes of primary track ID;
*accel p95* = 95th percentile of 2D acceleration of the primary track (lower =
smoother).

Observations (recorded clip):

* **YOLOv8n-ball is clearly stronger on real footage**: 90.7 % frame detection
  vs 86.1 %, mean top score 0.625 vs 0.462, mean tracking confidence 0.59 vs
  0.41, almost exactly one detection per frame (1.003 vs 1.165, i.e. fewer
  false/secondary boxes) and visibly smoother tracks (accel p95 626–877 vs
  911–1086 px/s²). It is also faster (92.6–104.8 ms detect vs 95.6–138.1 ms).
* **OC-SORT (ball-tuned) is the most stable tracker on real footage**:
  with YOLOv8n-ball only 3 distinct IDs and 2 ID switches over 387 frames
  (coverage 0.904), better than ByteTrack (5 IDs / 4 switches) and UKF
  (11 IDs / 15 switches). UKF re-initialises more tracks on noisy real
  detections because its chi-square gate is tight; it wins on the clean
  synthetic data but is more fragile on real footage here.
* **The UKF motion filter does not change tracker metrics** on the recorded
  clip (its output is a separate motion-estimator track; the tracker still
  receives raw detections) and there is no 3D stage in monocular mode.
  Timings differ only by host noise.

## 4. Comparison summary

| Criterion | Best | Runner-up | Notes |
|---|---|---|---|
| Real recorded footage: detection rate, score, smoothness | **YOLOv8n-ball** | YOLO11n-ball | 0.907 vs 0.861 rate, 0.625 vs 0.462 score |
| Real recorded footage: ID stability | **YOLOv8n-ball + OC-SORT** | YOLOv8n-ball + ByteTrack | 3 IDs / 2 switches vs 5 / 4 |
| Synthetic stereo: detection recall c1 | **YOLO11n-ball** | YOLOv8n-ball | 0.84 vs 0.74 (c2: 0.97 vs 1.00) |
| Synthetic stereo: tracking pixel RMSE | **UKF tracker** | OC-SORT | 2.1–2.2 px vs 3.0–3.3 px |
| Synthetic stereo: 3D (raw / UKF state / coast) | **YOLOv8n-ball + UKF** | YOLO11n-ball + UKF | 0.0175 / 0.0126 / 0.0134 m; 11n: 0.0179 / 0.0138 / 0.0407 m |
| Synthetic stereo: 0.2 s forecast | **YOLO11n-ball** | YOLOv8n-ball | 0.069–0.085 m vs 0.134–0.156 m |
| Throughput (single clip) | **YOLOv8n-ball** | YOLO11n-ball | detect 93–105 ms vs 96–138 ms |
| CPU / RAM | all similar | | CPU 87–97 %, RSS 354–507 MB |

## 5. Live-camera mode on the build host (smoke only, not a benchmark)

The host exposes 4 usable DirectShow devices: three virtual cameras (e2eSoft
iVCam) and one built-in 640×480 camera. Auto mode selected two distinct
devices and ran the default configuration (`run.bat`: YOLOv8n-ball + OC-SORT,
`calibration.mode: file` → file absent → 2D only) for 12 frame pairs with no
ball in view:

| Metric | Value |
|---|---|
| Frames processed | 12 |
| Wall time | 22.2 s (includes one-time model load/warm-up) |
| FPS mean / median | 4.68 / 4.99 (640×480/720p virtual feeds, 2 cameras per frame) |
| Sync mean Δt / max Δt | 11.8 ms / 21.1 ms (tolerance 50 ms; unmatched 2; pairs within tolerance ratio 1.0) |
| Detections | 0 (no ball in view) |
| CPU mean / RSS max | 89.8 % / 560.6 MB |
| Calibration | file missing → warned, 2D tracking only |

Two defects were found and fixed during this smoke test: the live loop
ignored `--max-frames` inside the inner yield loop, and the capture thread
kept an unbounded frame backlog (RSS 1357 MB → 561 MB after keeping only the
3 newest frames and counting `dropped_stale`).

## 6. Recommendation from the 2026-12-27 baseline matrix (superseded by section 7)

Sections 2–5 cover only the two optional baselines (`yolov8n_ball`, `yolo11n_ball`). Their ranking is
reproduced here for provenance, but **it is not the project's default any more**: section 7 evaluates the
five required models and selects the shipped default from those measurements.

1. **Default (`run.bat` / `config/settings.yaml`): YOLOv8n-ball + OC-SORT, no
   motion filter.** It is the best on real recorded footage (highest detection
   rate and score, fewest IDs and ID switches, smoothest tracks) and fastest,
   and it is within ~0.7 cm rms of the best synthetic 3D result.
2. **If metric 3D accuracy is the priority: `config/combos/YOLOv8n_ball_UKF.yaml`**
   (or `YOLO11n_ball_UKF.yaml` if the real-world detector ranking turns out
   different on your own footage). The UKF tracker gave the lowest 3D error on
   the calibrated synthetic fixture, but it switched IDs more often on the
   noisy recorded clip — check it on your own dual-camera footage.
3. **Do not enable `motion_filter: ukf` for accuracy** on the evidence here:
   it degraded raw 3D and forecast error on the synthetic ball and changed
   nothing on the recorded clip.
4. Recommended next step for real accuracy numbers: record your own
   dual-camera clip with a known calibration (chessboard stereo or the
   court-homography route) and compare `YOLOv8n_ball_OCSORT` against
   `YOLOv8n_ball_UKF` on it. The matrix can be re-run with
   `tests\run_test_matrix.bat`.

## 7. The five required models on the same recorded clip (2026-12-28)

Command: `python tools/run_test_matrix.py --suite recorded --combos <…>` with
`tests/configs/recorded_<COMBO>.yaml`, i.e. **every run used the same clip**
(`tests/fixtures/recorded/demo.mp4`, 1280×720, 30 fps, 387 frames, one camera,
**no ground-truth labels**), the same host, the same thresholds
(`conf_threshold 0.05`, `iou_threshold 0.45`, `max_detections 5`, `imgsz 640` for
the Ultralytics adapters; each heatmap/bbox model at its own official input size
and official confidence threshold). Raw outputs:
`results/test_results/comparison_five_models/` (`comparison_recorded.csv`,
`comparison.md`, 15 per-combination JSON reports).

> **These are not accuracy numbers.** The clip has no labels, so *detection rate*
> means "fraction of frames with at least one box", not "fraction of frames
> correctly detected". A model that fires more often is not thereby more correct,
> and `mean_det_per_frame > 1` means the model also fires on non-ball objects or
> emits duplicates. `mean_top_score` is the model's own confidence, which is not
> comparable across architectures (a sigmoid heatmap peak and a detector's
> objectness score are different quantities).

### 7.1 All 15 recorded-clip runs

| Combination | Det rate | Det / frame | Mean top score | Continuity | Tracked coverage | Distinct IDs | ID switches | Mean confidence | Accel p95 px/s² | FPS | Frame ms | Detect ms | Track ms | CPU % | RSS MB | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **YOLO26n_OCSORT** | **1.0000** | 1.382 | 0.701 | 1.00 | **0.9664** | 4 | 4 | 0.706 | **564.8** | **10.21** | 107.5 | 101.7 | 1.41 | 92.2 | **496.2** | 50.1 |
| YOLO26n_BYTETRACK | 1.0000 | 1.382 | 0.701 | 1.00 | 0.9612 | 6 | 6 | 0.704 | 586.7 | 7.15 | 145.5 | 138.8 | 1.63 | 85.4 | 871.0 | 60.6 |
| YOLO26n_UKF | 1.0000 | 1.382 | 0.701 | 1.00 | 0.9612 | 12 | 36 | 0.702 | 1121.7 | 7.60 | 135.4 | 128.8 | 2.01 | 83.2 | 513.1 | 55.9 |
| YOLOv8n_ball_OCSORT *(baseline)* | 0.9070 | 1.003 | 0.625 | 1.00 | 0.9044 | **3** | **2** | 0.587 | 647.7 | 8.88 | 130.4 | 124.1 | 1.37 | 94.9 | 528.7 | 55.1 |
| YOLO11n_ball_OCSORT *(baseline)* | 0.8605 | 1.165 | 0.462 | 1.00 | 0.7959 | 7 | 10 | 0.406 | 1085.9 | 10.93 | 99.8 | 94.2 | 1.20 | 91.0 | 539.3 | 41.7 |
| WASB_SBDT_OCSORT | 0.8165 | 0.817 | 0.856 | 0.9974 | 0.8165 | 4 | 5 | **0.754** | 583.8 | 0.95 | 1116.0 | 1109.2 | 1.47 | 97.7 | 520.6 | 437.7 |
| WASB_SBDT_BYTETRACK | 0.8165 | 0.817 | 0.856 | 0.9974 | 0.8165 | 6 | 7 | 0.754 | 584.2 | 1.14 | 887.2 | 881.8 | 1.07 | 77.2 | 543.0 | 348.8 |
| WASB_SBDT_UKF | 0.8165 | 0.817 | 0.856 | 0.9974 | 0.8165 | 10 | 16 | 0.752 | 669.6 | 1.14 | 880.8 | 875.0 | 1.47 | 76.1 | 876.0 | 344.7 |
| TrackNetV3_OCSORT | 0.7364 | 0.736 | 0.727 | 1.00 | 0.7364 | 9 | 13 | 0.587 | 962.7 | 0.44 | 2337.8 | 2328.8 | 2.47 | 92.7 | 705.9 | 913.9 |
| TrackNetV3_BYTETRACK | 0.7364 | 0.736 | 0.727 | 1.00 | 0.7364 | 10 | 14 | 0.587 | 1217.0 | 0.55 | 1832.6 | 1826.7 | 1.35 | 86.3 | 840.5 | 715.7 |
| TrackNetV3_UKF | 0.7364 | 0.736 | 0.727 | 1.00 | 0.7364 | 13 | 22 | 0.587 | 1858.3 | 0.52 | 1924.0 | 1917.0 | 1.95 | 94.2 | 770.7 | 751.0 |
| **TrackNetV4_OCSORT** ⚠ | 0.0000 | 0.000 | – | 0.00 | 0.0000 | 0 | 0 | – | – | 0.52 | 2004.7 | 2000.6 | 0.58 | 99.9 | 841.9 | 790.7 |
| DEIMv2_OCSORT ⚠ | 0.0000 | 0.000 | – | 0.00 | 0.0000 | 0 | 0 | – | – | 11.12 | 102.1 | 99.2 | 0.16 | 94.0 | 561.3 | 60.8 |
| DEIMv2_BYTETRACK ⚠ | 0.0000 | 0.000 | – | 0.00 | 0.0000 | 0 | 0 | – | – | 10.90 | 92.3 | 89.9 | 0.12 | 77.7 | 860.4 | 38.6 |
| DEIMv2_UKF ⚠ | 0.0000 | 0.000 | – | 0.00 | 0.0000 | 0 | 0 | – | – | 10.59 | 96.0 | 93.4 | 0.11 | 81.8 | 860.4 | 40.1 |

⚠ = the model ran end to end but returned **zero detections**; see 7.3 (TrackNetV4)
and 7.4 (DEIMv2). These rows are smoke-test results, not capability measurements.
Unmeasurable columns are `–`, never `0`.

All 15 runs exited 0 and processed all 387 frames. Detector cost dominates:
`detect ms` is 94–99 % of `frame ms` in every row, and the tracker itself costs
0.11–2.47 ms per frame.

### 7.2 Per-model ranking on this clip

| Model | Best tracker here | Det rate | Tracked coverage | IDs / switches | Accel p95 | FPS | RSS MB | Verdict |
|---|---|---|---|---|---|---|---|---|
| **YOLO26n** (required) | OC-SORT | **1.0000** | **0.9664** | 4 / 4 | **564.8** | **10.21** | **496.2** | **Selected as the default** |
| WASB-SBDT (required) | ByteTrack | 0.8165 | 0.8165 | 6 / 7 | 584.2 | 1.14 | 543.0 | Best *smoothness* (accel mean 189.2) and best mean confidence (0.754), but ~9× too slow for live use (881–1109 ms/frame) |
| TrackNetV3 (required) | ByteTrack | 0.7364 | 0.7364 | 10 / 14 | 1217.0 | 0.55 | 840.5 | Works, one box per frame, but 1.8–2.3 s/frame on CPU |
| TrackNetV4 (required) | OC-SORT | 0.0000 | 0.0000 | 0 / 0 | – | 0.52 | 841.9 | **Cannot detect** — smoke checkpoint (7.3) |
| DEIMv2 (required) | OC-SORT | 0.0000 | 0.0000 | 0 / 0 | – | 11.12 | 561.3 | **Cannot detect** — generic COCO weights (7.4) |
| YOLOv8n-ball (baseline) | OC-SORT | 0.9070 | 0.9044 | **3 / 2** | 647.7 | 8.88 | 528.7 | Most stable IDs; second on coverage |
| YOLO11n-ball (baseline) | OC-SORT | 0.8605 | 0.7959 | 7 / 10 | 1085.9 | 10.93 | 539.3 | Weakest of the bbox models here |

Tracker ranking is consistent across all four models that detect: **OC-SORT and
ByteTrack are close and both stable; UKF is the worst on real footage** (YOLO26n:
12 IDs / 36 switches vs 4 / 4 for OC-SORT; TrackNetV3: 13 / 22 vs 9 / 13;
WASB-SBDT: 10 / 16 vs 4 / 5). This reproduces the baseline finding in section 3
and is why `motion_filter: ukf` and the UKF tracker are not the default.

### 7.3 TrackNetV4 — measured, and why the row is a smoke test

The official TrackNetV4 repository (ICASSP 2025, TensorFlow) publishes **no**
checkpoint — the links in its `docs/RESULT.md` are literal `[Download](#)`
placeholders — and an exhaustive search of every project directory, archive and
previous workspace found TrackNetV4 weights in exactly one place:
`_build/kaggle_work/`, produced by this project's own `training/train.py`
(`RESOURCE_INVENTORY.md` §2B lists the search). The best of those was copied
byte-identical into `models/ball_detection/TrackNetV4/checkpoints/best.pt`
(136,146,169 B, sha256 `db0cd667…07a1`) together with its provenance JSON.

What that checkpoint is: `method=scratch, epochs=1, batch_size=2, lr=1.0
(adadelta), device=cpu, seed=13, max_samples=8`, 8 train + 8 val samples,
`best_val_loss = 0.16119540482759476`. It loads into the preserved PyTorch port
with `strict=True` at 11,334,149 parameters, and the port maps
(1, 9, 288, 512) → (1, 3, 288, 512). So the architecture, the port and the
training path are all proven to work end to end.

Its detection ability is not. Measured on four different inputs (a real clip
frame, black, white, uniform noise) the heatmap is effectively
**input-independent**: mean ≈ 0.489, std ≈ 0.003, maximum pairwise deviation
0.0066, and its peak never exceeds 0.4946 — below the official 0.5 threshold.
The 123 tensors are all present and non-zero (`d1.0.weight` std 0.064), so this
is a 1-epoch collapse, not a corrupted export. The 387-frame run above therefore
returns 0 detections, 0 IDs, 0 switches, at 0.52 fps and 2000.6 ms/frame.

**Reporting rule:** every TrackNetV4 number in this project is a smoke-test
result. The caveat is not buried — it is printed by `--list-models`,
`--verify-weights`, the pipeline's `[init] LIMITATION (…)` line, and stored in
`info()`, `WEIGHTS_MANIFEST.json`, the model card and the registry. A functional
TrackNetV4 needs a real fine-tune on annotated pickleball data (GPU, and
explicit approval under this project's training gate); that was **not** done.

### 7.4 DEIMv2 — investigated, and the cause is the checkpoint, not the adapter

DEIMv2 loads the official HuggingFace ATTO COCO weights into the vendored
official engine, runs all 387 frames at ~99 ms, and returns **zero** detections.
Every adapter step was audited against the official notebook
(`hf_models.ipynb`) and the engine and found faithful:

* `PostProcessor.forward` computes `labels = mod(index, self.num_classes)`, so
  labels are **0-based** 0…79. The notebook's `label_map` is indexed as
  `label_map[label.item() + 1]` and contains `33: 'sports ball'` → 0-based 32 =
  `sports ball`. `COCO_BALL_INDEX = 32` is correct; there is no off-by-one.
* `bbox_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')` then
  `bbox_pred *= orig_target_sizes.repeat(1, 2).unsqueeze(1)` confirms the box
  format and scaling the adapter reproduces.
* The notebook resizes with `transforms.Resize((640, 640))` — a **tuple**, i.e.
  an exact squash, not a letterbox — and normalises with `/255` only.
* The class filter is not the culprit: `config/settings.yaml` sets
  `classes: ["sports ball"]` for `deimv2`, and a unit test asserts the built
  detector's `class_names == ("sports ball",)`.

The engine localises *other* COCO classes correctly on the same frames (`person`
up to **0.81** over 40 sampled frames), but the highest `sports ball` score
anywhere in those 40 frames is **0.0922**. A 2×2 magnified-tile probe (which
puts the ball at 4× its pixel scale) raised the 12-frame best only to
**0.1177**, with zero candidates at the official 0.4 threshold.

Root cause: a pickleball is ~12 px at 1280×720, i.e. **~3 px** after the squash
to the checkpoint's fixed 320×320 input, and this head was never trained to see
one. A larger input is not an option either — rebuilding ATTO with
`eval_spatial_size [640, 640]` fails to load the official weights with
`size mismatch for decoder.anchors: [1,500,4] vs [1,2000,4]` and
`decoder.valid_mask: [1,500,1] vs [1,2000,1]`; the published anchors are built
for 320×320. Lowering the threshold to ~0.09 would only add false positives with
degenerate boxes, so no threshold was changed.

**Conclusion:** this is a model-capability limit of the generic COCO release, not
an integration defect. It is recorded as `known_limitation` on the detector, in
the registry, in `WEIGHTS_MANIFEST.json`, in the model card and in
`config/settings.yaml`. The only real fix is a pickleball fine-tune, which needs
a GPU and explicit approval.

### 7.5 Selected default: YOLO26n + OC-SORT, no motion filter

`config/settings.yaml` now ships `detection.model: yolo26n`,
`tracking.method: ocsort`, `tracking.motion_filter: none` — i.e. `run.bat` runs
`tests/`-independent default **YOLO26n_OCSORT**. Chosen on the measured columns
above, in the order the selection brief requires:

| Criterion | Winner | Margin over the runner-up |
|---|---|---|
| Detection performance on real footage | **YOLO26n** | det rate 1.0000 vs 0.9070, tracked coverage 0.9664 vs 0.9044, mean confidence 0.706 vs 0.587 |
| FPS | **YOLO26n + OC-SORT** | 10.21 vs 8.88 (YOLOv8n-ball + OC-SORT); the heatmap models are 0.44–1.14 fps |
| Stability (smoothness + IDs) | **YOLO26n + OC-SORT** | lowest accel p95 of all 15 runs (564.8 px/s²), 4 IDs / 4 switches. YOLOv8n-ball + OC-SORT is better *only* here (3 / 2) |
| CPU / RAM | **YOLO26n + OC-SORT** | lowest RSS of all 15 runs (496.2 MB), 92.2 % CPU |

Caveats that must travel with this choice:

1. **No accuracy claim.** The clip has no ground truth. YOLO26n emits
   **1.382 detections per frame** (> 1), so it also fires on non-ball objects or
   emits duplicates; OC-SORT's primary-track selection is what keeps the output
   usable (4 distinct IDs over 387 frames). YOLOv8n-ball is cleaner per frame
   (1.003) — if false boxes matter more than coverage on your footage, use
   `config/combos/YOLOv8n_ball_OCSORT.yaml`.
2. **YOLO26n's class is `item`, not `ball`.** The fine-tuned checkpoint's only
   class is named `item`, so `config/settings.yaml` sets
   `detection.models.yolo26n.classes: []` (accept every class the checkpoint
   outputs) rather than filtering on a `ball` name that does not exist. A unit
   test asserts `class_names == ()` and the raw `{0: 'item'}` mapping. The COCO
   alternative (`pretrained/yolo26n.pt`) would need `classes: ["sports ball"]`.
3. **This is a monocular 2D measurement.** No 3D stage runs on the recorded
   fixture (`calibration.mode: none`), so nothing here speaks to triangulation
   or metric accuracy — see sections 2 and 6 for the synthetic 3D numbers.
4. **DEIMv2 and TrackNetV4 must not be presented as working detectors.** Both are
   integrated, load, run and are SHA-verified; both return zero detections on
   this footage for the reasons in 7.3 and 7.4.
5. Re-select on your own footage with
   `python tools/run_test_matrix.py --suite recorded` and compare the same
   columns; the ranking above is specific to this host, this clip and this
   calibration-free setup.

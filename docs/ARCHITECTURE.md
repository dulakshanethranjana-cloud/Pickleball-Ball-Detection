# Architecture — Dual-Camera 3D Pickleball Ball Tracking System

## 1. Data flow

```
                      config/settings.yaml (+ config/combos/*.yaml via `extends:`)
                                            |
                                       main.py (CLI, exit codes)
                                            |
                                   PickleballPipeline (pipeline.py)
                                            |
      +-------------------------------------+-------------------------------------+
      |                    |                     |                 |             |
 CameraManager       DetectorBase (1 shared)  TrackerBase per cam  Calibration   Dashboard / outputs
 camera/             detection/               tracking/            calibration/  visualization/
      |                    |                     |                 |             |
  LiveCamera or      one of 7 registered   OC-SORT / ByteTrack / CourtModel   2 annotated feeds,
  file reader ->     detectors:            UKF tracker           + Stereo-   3D trajectory plot,
  FrameSynchronizer  TrackNetV3 /            + optional UKF        Calibration  top-down court,
  (timestamp pairing) TrackNetV4* /          motion filter         (file or     metrics/status,
      |               YOLO26n /            (see §3)               court_homo-  legend/sync.
      |               WASB-SBDT /                                    graphy)
      |               DEIMv2** /
      |               YOLOv8n-ball /
      |               YOLO11n-ball
      |                    |                     |                 |             |
      |               detections            tracks (tracked /       |             |
      |               (bbox or heatmap        coasted)               |             |
      |               centre -> box)             |                   |             |
      +--------------------+----------------------+-------------------+
                                            |
                                       Triangulator (trajectory/triangulation.py)
                                            |  measured 3D X/Y/Z + reprojection error
                                            v
                                 Trajectory3DEstimator (trajectory/trajectory_3d.py)
                                            |  6-state UKF, gravity (+drag), chi-square gate
                                            +--> measured  (source=triangulation)
                                            +--> estimated (source=ukf_filtered)  or coasted
                                            |              (state=predicted, source=ukf_coasted)
                                            +--> predicted (source=physics_forecast)
                                            |
                        Trajectory2D per camera (measured vs estimated trails)
                                            |
                         results/  frames.jsonl, summary.json, dashboard_final.png, optional video
```

\* TrackNetV4 is registered with its architecture and adapter, and its checkpoint
ships as this project's own **SMOKE ARTIFACT** (1 epoch / 8 samples / CPU — the
official repository publishes no weights at all). It loads strictly, runs on every
frame and exits 0, but its heatmap peak is measured to be input-independent, so it
returns **zero detections**. Every report labels it as a smoke test, never as a
trained detector (§7).

\*\* DEIMv2 loads and runs on every frame but returns **zero ball detections** on
this project's footage: its checkpoint is a generic MS COCO release whose
`sports ball` head peaks at 0.0922 on 1280×720 (0.1177 with 2×2 magnified tiles),
far below the official 0.4 threshold. The adapter was audited against the official
notebook and found faithful; the input size is locked to 320×320 by the published
anchors. It is surfaced at runtime as `known_limitation` (§7.4).

Every frame pair produced by the synchroniser goes through the same steps:
detect (both frames, shared model) → track (one tracker instance per camera) →
select primary track → 2D trail / optional UKF motion filter → triangulate (only
when calibration exists and both cameras report the ball) → 3D UKF update →
overlay + dashboard → per-frame JSONL record.

## 2. Package layout

| Path | Responsibility |
|---|---|
| `main.py` | Entry point. Sub-commands via flags: `--list-cameras`, `--check-cameras`, `--phone-url URL` (repeatable), `--list-models`, `--verify-weights`, `--list-combos`, `--self-test`, `--dry-run`, `--no-display`, `--max-frames`, `--duration`, `--device auto/cpu/cuda[:N]`, `--no-warmup`. Exit codes: 0 OK, 2 config, 3 dependencies/weights, 4 external cameras (no valid GoPro/phone pair or open failure), 5 tracker unavailable, 6 runtime. |
| `pipeline.py` | `PickleballPipeline` — owns the frame loop, timing, per-frame JSONL record, dashboard rendering, summary, outputs, cleanup (camera release, detector unload). |
| `config_loader.py` | YAML loading with `extends:` single inheritance and deep merge, `_config_path`, `validate_config(config)`. |
| `hardware.py` | Hardware probe and automatic execution-device selection: `detect_hardware()` (CPU/RAM, CUDA build, `torch.cuda` functional probe, `nvidia-smi`), `resolve_device()` (`auto` → `cuda:0` when usable else `cpu`; requested CUDA falls back to CPU), `ultralytics_device_arg()`, `apply_cpu_threads()`. `build_detector()` retries a CUDA load failure on CPU; detectors use `DetectorBase._fallback_to_cpu()` for runtime CUDA errors. See `docs/DEVICE_COMPATIBILITY.md`. |
| `config/settings.yaml` | Central configuration: detection, tracking, camera, sync, calibration, court, trajectory, display, output, runtime. |
| `config/combos/*.yaml` | The 25 test combinations (5 required models × 3 trackers, TrackNetV4 × OC-SORT, plus the 12 original baseline combinations). |
| `detection/` | `base.py` (`Detection`, `DetectorBase`: SHA-256 integrity check, lazy load, warmup, unload, `info()`, timing counters), `nn_base.py` (`NeuralDetectorBase` for non-Ultralytics models: vendored-source loading, **independent per-camera temporal frame windows**, heatmap peak → synthesised box), `detector_tracknetv3.py`, `detector_tracknetv4.py`, `detector_yolo26n.py`, `detector_wasb_sbdt.py`, `detector_deimv2.py`, `detector_1.py` (baseline YOLOv8n-ball from `best.zip`), `detector_2.py` (baseline YOLO11n-ball from `pickleball_ball_best.pt`), `detection_manager.py` (7-entry registry, `build_detector`, `verify_weights`, `available_models`). |
| `camera/` | `camera_detection.py` (`classify_name` → `gopro`/`phone`/`builtin`/`other`/`unknown`; `probe_cameras` with ordered DirectShow names via optional Windows-only `pygrabber`; `select_cameras` implementing Scenario A GoPro+GoPro, B GoPro+Phone, C Phone+Phone with built-in webcam permanently excluded; `CameraSelection`; `scan_external_cameras` combining DirectShow and phone discovery; `select_two_cameras` backward-compatible wrapper; GoPro transport status), `phone_streams.py` (`OFFICIAL_APPS` official links, `probe_phone_url` HTTP MJPEG/RTSP probe, `discover_phone_streams` configured + parallel local /24 port scan for 8080/4747, `local_ipv4`, `subnet_hosts`), `camera_manager.py` (`LiveCamera` accepts index or URL, `CAP_FFMPEG`/`CAP_ANY` for network streams, open/read timeouts, transport stats, and **bounded stream-loss reconnection** — after `camera.reconnect.after_consecutive_failures` consecutive failed reads it reopens the source, at most `max_attempts` times, with a `cooldown_s` between attempts, exposes `reconnecting` to relax the stall guard and reports `reconnect {max_attempts, attempts, succeeded, failed, in_progress}` in `stats()`; `CameraManager` with modes `auto` / `explicit` / `files`, auto scan → select → verify both feeds, `describe_assignment()`, selection/role metadata in `source_info`), `camera_sync.py` (`FrameSynchronizer` timestamp pairing with dropped-frame accounting). |
| `tracking/` | `base.py` (`Track`, `TrackerBase`, `select_primary`), `kalman.py` (Kalman box filter, IoU / centre-distance cost matrices, Hungarian assignment via SciPy), `ocsort/`, `bytetrack/`, `ukf/{ukf, tracker, motion_filter}.py`, `monotrack/adapter.py`, `synthnet/adapter.py`, `__init__.py` (registry + factories). |
| `calibration/` | `court_model.py` (World Athletics-style court geometry, regions, line segments, corners), `camera_calibration.py` (intrinsics, chessboard calibration), `stereo_calibration.py` (`StereoCalibration`: projection, validation, rectification, save/load, `extrinsics_from_look_at`), `auto_calibration.py` (`load_or_build_calibration`, `solve_pose_from_corners`, court-based pose with assumed intrinsics). |
| `trajectory/` | `triangulation.py` (DLT triangulation with undistortion + gates), `trajectory_2d.py` (measured vs estimated 2D trails per camera), `trajectory_3d.py` (world-frame 3D UKF estimator + labelling), `motion_prediction.py` (`predict_ballistic` with bounce, `fit_ballistic`). |
| `visualization/` | `trajectory_display.py` (overlay primitives, colour convention), `dashboard.py` (1600×900 composite canvas), `live_display.py` (OpenCV window wrapper). |
| `tools/` | `make_synthetic_stereo.py` (calibrated synthetic stereo fixture with exact ground truth), `run_test_matrix.py` (automated evaluation matrix + reports; `--suite`, `--combos`, `--out-dir`), `update_weights_manifest.py` (recomputes the SHA-256 manifest), `install_dependencies.py` (automatic PC Python dependency check/install used by `run.bat`; never installs GPU drivers or phone apps), `generate_phone_qr.py` (regenerates QR codes from `phone_setup/OFFICIAL_APPS.json`). |
| `phone_setup/` | `PHONE_CAMERA_SETUP.md` (Android/iPhone setup, Wi-Fi/USB streaming, two-phone guidance, troubleshooting, manual-install notice), `OFFICIAL_APPS.json` (official store/download links; no APK/installer bundled), `OPEN_PHONE_APP_LINKS.bat`, `qr/*.png` (7 QR codes). |
| `tests/` | `test_units.py`, `run_unit_tests.bat`, `run_test_matrix.bat`, 25 `ACTUAL_MODEL_NAME_TRACKER.bat` launchers, `configs/` (25 recorded + 25 synthetic suite configs), `fixtures/`. |
| `models/ball_detection/` | The five required model trees (`TrackNetV3/`, `TrackNetV4/`, `YOLO26n/`, `WASB_SBDT/`, `DEIMv2/` — each with `checkpoints/` or `pretrained/`, `configs/model_card.yaml`, and `third_party/` holding the official unmodified source), the two optional baseline checkpoints (`best.zip`, `pickleball_ball_best.pt`), and `WEIGHTS_MANIFEST.json` (SHA-256, provenance, licence notes). |
| `results/` | `tracking_data/<session>_<ts>/frames.jsonl`, `test_results/<session>_<ts>/{summary.json,dashboard_final.png}`, `test_results/comparison/*`, optional `recorded_videos/`. |
| `docs/` | This file, camera setup, device compatibility, performance report, testing results, MonoTrack/SynthNet investigation. |

## 3. Detection models — five required, two optional baselines

### 3.1 Two detector classes, one contract

| Class | Used by | Extra contract |
|---|---|---|
| `DetectorBase` (`detection/base.py`) | The three Ultralytics models (`yolo26n`, `yolov8n_ball`, `yolo11n_ball`) | `load()` via `ultralytics.YOLO`, `_parse` of results, `imgsz`/`conf`/`iou`/`classes` filtering. `best.zip` is copied unmodified to a temporary `*.pt` for loading and the copy is deleted. |
| `NeuralDetectorBase` (`detection/nn_base.py`) | The four non-Ultralytics models (`tracknetv3`, `tracknetv4`, `wasb_sbdt`, `deimv2`) | `_verify_checkpoint()` (SHA-256), `_build_net()` (loads the **official vendored source**), `_infer(stack, camera_id)`, `_to_detections(raw, frame_shape)`; keeps `output_kind` (`bbox` \| `heatmap`), `frame_stack`, `input_size`, `threshold`, `heatmap_box_frac`, `provenance`, `trained_on`, `licence`. |

Both expose the same public surface the pipeline uses: `info()`, `warmup()`,
`detect(frame, camera_id=None)`, `unload()`, `inference_calls`, `inference_failures`,
`last_inference_ms`, `load_seconds`, `parameter_count()`. `detect()` never raises for a
single bad frame — it counts the failure and returns `[]`.

**Temporal models and two cameras.** One detector instance is shared by both camera
threads. `detect(frame, camera_id=...)` keeps **one frame window per camera id**
(`NeuralDetectorBase._stacks`), so frames from two different views are never stacked
together and neither view loses its motion history to the other view's frames.
TrackNetV3's running median background is likewise per camera (two views are two
scenes); an explicit `set_background()` override applies to every camera. Per-camera
state is bounded (each window holds at most `frame_stack` frames, at most
`max_camera_keys` camera windows).

**Heatmap models localise a centre, not a box.** TrackNetV3/V4 and WASB-SBDT emit
heatmaps; `_peak_detection()` takes the argmax of the current frame's heatmap,
gates it on `threshold` (default 0.5, the official value), maps network pixels back
to source pixels (`_heatmap_to_source`, subclass-refined where an affine transform was
applied) and **synthesises** a square box of `heatmap_box_frac × frame width`
(default 0.01 → 12.8 px at 1280 width, chosen to match the median measured ball box
12.82 × 12.37 px of the pickleball-trained YOLOv8n baseline). `info()["box_source"]`
reports this as `synthesised (…)`, never as a network box.

**Registry and construction.** `detection_manager.REGISTRY` holds seven entries;
`build_detector(config, project_root)` merges `detection` with the model's
`detection.models.<id>` block, filters keys to the detector's accepted set, and
instantiates the class. An empty `classes: []` means "accept every class the
checkpoint outputs" (needed for YOLO26n, whose fine-tuned checkpoint names its class
`item`). `verify_weights(project_root)` returns availability + integrity for every
registered model and is what `--list-models`, `--self-test` and the TrackNetV4 /
DEIMv2 limitation reports use.

**Honesty contract.** Every detector may declare two class attributes, surfaced by
`info()` and printed by the pipeline's `[init] LIMITATION (…)` line:
`known_limitation` (what this checkpoint cannot do — TrackNetV4's smoke artifact,
DEIMv2's COCO-only ball head) and `checkpoint_kind` (what the file actually is:
`trained` vs `smoke-artifact` vs `pretrained-generic`). A run can therefore never be
mistaken for a capability measurement it is not.

### 3.2 The five required models

| # | Model id | Adapter | Official source (vendored, unmodified) | Input → output | Parameters | Checkpoint |
|---|---|---|---|---|---|---|
| 1 | `tracknetv3` | `detector_tracknetv3.py` | `TrackNetV3/third_party/TrackNetV3-master/model.py` (`TrackNet`) | (1, 27, 288, 512) = median background + 8 frames, RGB /255 → 8 sigmoid heatmaps, last slot = current frame | 11,341,000 | `checkpoints/best.pt` (pickleball fine-tune; alt: `pretrained/TrackNet_best.pt`, badminton) |
| 2 | `tracknetv4` | `detector_tracknetv4.py` | **port**: `TrackNetV4/model/architecture.py` (official TF code in `third_party/TrackNetV4-main/`) | (1, 9, 288, 512) → motion-prompt attention + U-Net → 3 sigmoid heatmaps, TypeA/TypeB fusion | 11,334,149 | `checkpoints/best.pt` — **SMOKE ARTIFACT** (this project's 1-epoch / 8-sample / CPU run, 136,146,169 B). The official repo publishes **no weights at all**; loads strictly, runs, detects nothing (§1 footnote) |
| 3 | `yolo26n` | `detector_yolo26n.py` | Ultralytics `YOLO` + `yolo26n.yaml` | 640×640 → boxes | 2,504,190 (fine-tune) / 2,572,280 (COCO) | `checkpoints/best.pt` (class `item`); alt `pretrained/yolo26n.pt` (COCO 80) |
| 4 | `wasb_sbdt` | `detector_wasb_sbdt.py` | `WASB_SBDT/third_party/WASB-SBDT-main/src/models/hrnet.py` + `configs/model/wasb.yaml` | 3 frames → uniform affine `512/max(h,w)` centred → ImageNet norm → (1, 9, 288, 512) frame-major → 3 heatmaps | 1,481,427 | `pretrained/wasb_<sport>_best.pth.tar` × 5 sports (default badminton) |
| 5 | `deimv2` | `detector_deimv2.py` | `DEIMv2/third_party/DEIMv2-main/engine/*` (HGNetv2-ATTO + LiteEncoder + DEIMTransformer + PostProcessor) | 320×320 RGB /255 → 300 queries → boxes; ball = COCO class 32 `sports ball` | 508,985 | `pretrained/DEIMv2_HGNetv2_ATTO_COCO/model.safetensors` (+ `config.json`) — generic MS COCO release; **zero ball detections** on this footage (§1 footnote, §7.4) |

All checkpoints are stored byte-identical to their originals and SHA-256 verified
before every run (`SHA256` constants in each adapter, full list in
`models/ball_detection/WEIGHTS_MANIFEST.json`). No retraining, no weight conversion,
no renamed weights. The TrackNetV4 port is the only re-implementation and is labelled
as such in its model card; it exists because the official model is TensorFlow and the
project runs on one shared CPU PyTorch environment.

### 3.3 Optional baselines (the two original checkpoints)

| | Baseline 1 | Baseline 2 |
|---|---|---|
| Registry id / display name | `yolov8n_ball` / **YOLOv8n-ball** | `yolo11n_ball` / **YOLO11n-ball** |
| Checkpoint | `models/ball_detection/best.zip` | `models/ball_detection/pickleball_ball_best.pt` |
| Architecture | Ultralytics YOLOv8n `DetectionModel`, `nc=1`, class `ball` | Ultralytics YOLO11n `DetectionModel`, `nc=1`, class `ball` |
| Parameters | 3,138,003 | 2,604,883 |
| SHA-256 (enforced at load) | `95aa463c4160264183a4b2ddbc0c8b2a46d3bca749558ef0e2c6b528b9b45c0d` | `b4c755620b78a91701c6b5d080ed19ebb6316f82ee43633e55da87e46b8c6326` |

These are kept as comparison baselines and as the default `detection.model` in
`config/settings.yaml`; they are **not** presented as the project's primary models.

## 4. Trackers

All per-camera trackers consume `Detection` objects in pixel space and emit
`Track` objects (`track_id, cx, cy, w, h, score, confidence, state∈{tracked,coasted}, vx, vy`).
`select_primary(tracks)` picks the ball track (highest score/confidence with
preference for tracked state).

| Method | Kind | Algorithm summary | Source |
|---|---|---|---|
| `ocsort` | tracker | Observation-Centric SORT: Kalman box filter, observation-centric momentum (OCM) direction cost, observation-centric recovery (ORU) for unmatched tracks, observation-centric re-update (OCR). Centre-distance + IoU gating. | Implemented from Cao et al., CVPR 2023 (official repo MIT). Clean-room — `ultralytics.trackers` is not imported. |
| `bytetrack` | tracker | Two-stage association: high-score detections matched first (IoU + centre distance), low-score detections then recover remaining tracks; lost-track buffer. | Implemented from Zhang et al., ECCV 2022 (official repo Apache-2.0). Clean-room. |
| `ukf` | tracker | UKF tracker — unscented Kalman filter with drag/gravity model over detection boxes, chi-square gating, coasting with covariance inflation and fallback gate. | Implemented from Julier & Uhlmann / Wan & van der Merwe. |
| `ukf` + `motion_filter: ukf` | motion component | `UKFMotionFilter` — 4-state (cx, cy, vx, vy) UKF per camera; outputs `MotionEstimate` with `state="filtered"` or `"predicted"` (short coast). Used with OC-SORT as configured in `*_OCSORT_UKFMOTION.yaml`. When active, 2D inputs to triangulation may be filtered estimates, which are then labelled `estimated` / `triangulation_ukf2d` instead of `measured`. | This project. |
| `monotrack` | trajectory module | Adapter only — UNAVAILABLE (no pretrained checkpoints). See `docs/MONOTRACK_SYNTHNET_INVESTIGATION.md`. | jhwang7628/monotrack |
| `synthnet` | trajectory module | Adapter only — UNAVAILABLE (no pretrained weights, tennis-specific). See docs. | flexfalk/3DTennisBallTrajectory |

MonoTrack and SynthNet are deliberately not squeezed into `TrackerBase`; see
the investigation document for why.

## 5. Camera management and synchronisation

Rules (see `docs/CAMERA_SETUP.md` for setup and troubleshooting):

| Scenario | Available | Camera 1 | Camera 2 |
|---|---|---|---|
| A | Two GoPro cameras | GoPro 1 | GoPro 2 |
| B | One GoPro + external phone | GoPro | External phone |
| C | No GoPro, two external phones | External phone 1 | External phone 2 |

* **Classification:** `probe_cameras(max_index, backend)` opens each DirectShow
  index briefly, reads a frame to confirm it streams, and reads its name,
  resolution and FPS. `classify_name()` maps names to `gopro` (`gopro`, `hero`),
  `phone` (`droidcam`, `iriun`, `ivcam`, `epoccam`, `camo`, …), `builtin`
  (`integrated`, `built-in`, `laptop`, `easycamera`, `truevision`, `HD webcam`,
  …), `other` (generic USB, OBS/virtual, capture cards) or `unknown`. On Windows,
  ordered DirectShow names from optional `pygrabber` are used when installed;
  otherwise PnP names are queried.
* **Phone streams:** `phone_streams.discover_phone_streams()` probes explicit
  `camera.phone.streams`, `camera.phone.hosts` on ports 8080/4747, and (when
  `scan_subnet: true`) the local private /24 network in parallel with a bounded
  total timeout. `probe_phone_url()` accepts an HTTP 2xx response with a
  multipart/image/video content type (MJPEG) or an RTSP OPTIONS 200. Default
  URLs: IP Webcam `http://<ip>:8080/video`, DroidCam `http://<ip>:4747/video`.
  Explicit failures are returned with a reason; automatic-scan misses are
  dropped. The phone apps are proprietary and installed manually by the user;
  official links and QR codes ship in `phone_setup/`.
* **Selection:** `select_cameras(devices)` implements A/B/C strictly. Only
  `gopro` and `phone` devices are eligible — **built-in/laptop webcams are never
  selected and never used as a fallback**; generic/virtual non-phone devices are
  also ignored. `CameraSelection` records the scenario, role assignment and every
  ignored device with a reason, exposed as `laptop_webcam_excluded: true`.
  Fewer than two valid external feeds → `CameraUnavailableError` → `main.py`
  exit code 4 with a clear message naming what is missing (no hardcoded device
  IDs, no built-in substitution).
* **Opening and verification:** `LiveCamera` accepts a DirectShow index or a
  stream URL (OpenCV `CAP_FFMPEG`/`CAP_ANY`, configurable open/read timeouts,
  `transport` in stats). `CameraManager` `mode: auto` scans external cameras,
  selects by the rules, opens both, verifies a first frame and prints scenario,
  camera names, connection types and roles; `summary.json` stores
  `cameras.selection` and per-source role records. `mode: explicit` uses
  configured indexes/URLs and refuses a built-in name; `mode: files` reads
  recorded video files in lockstep (monocular when only `camera1` is set) — used
  by the test suites.
* **Bounded capture buffer**: each `LiveCamera` thread keeps only the 3 newest
  frames under a lock (`_max_backlog = 3`); older unread frames are discarded
  and counted in `dropped_stale`. Detection is slower than the camera, so
  without this the queue would grow without bound and add latency (measured
  during a live smoke test: RSS 1357 MB → 561 MB).
* **Reconnection**: after `camera.reconnect.after_consecutive_failures`
  consecutive failed reads, `LiveCamera` reopens the same source (index or URL)
  up to `max_attempts` times with `cooldown_s` between attempts; counters are
  exposed in `stats()["reconnect"]` and `summary.json`.
* **GoPro**: a Hero 9+ over USB exposes video only in **USB Webcam mode**
  (Quik / Open GoPro); it then appears as a standard UVC device and is read
  through OpenCV DirectShow like a webcam. HDMI capture dongle is the
  alternative. GoPro SDK (`open_gopro`) / WiFi Webcam (`gopro-wifi`) are
  optional, not installed, and reported as such by `go_pro_transport_status()`.
* **Synchronisation**: `LiveCamera` threads push `(timestamp, frame)` pairs
  (host receive time, `time.perf_counter()`) into `FrameSynchronizer`.
  Frames are paired FIFO when timestamps differ by at most `sync.tolerance_ms`
  (default 50 ms); older unmatched frames are dropped and counted per camera.
  Stats (`paired`, unmatched per camera, max/mean delta, ratio) are shown live
  and stored in `summary.json`. In `files` mode timestamp = frame index / fps
  plus optional per-camera offset, so file tests are exactly paired.
  **Limits**: USB webcams and phone MJPEG streams expose no hardware trigger or
  frame counter to OpenCV; at ~30 m/s a ball moves ~30 cm in 10 ms, so 3D
  accuracy is limited by host-side timestamp jitter and network latency.
  Hardware sync is not available via this interface.

## 6. Calibration and 3D reconstruction

* **World frame**: origin at court centre on the floor, +X across the court
  (6.096 m), +Y along the court (13.4112 m, toward far baseline), +Z up. Net
  height 0.9144 m at posts / 0.8636 m at centre; kitchen half-length 2.1336 m;
  ball radius 0.037 m.
* **Camera model**: pinhole intrinsics `(fx, fy, cx, cy, distortion)` +
  extrinsics `X_cam = R·X_world + t`; `extrinsics_from_look_at(eye, target, up)`
  builds a pose looking at a point.
* **Calibration routes** (`calibration.mode`):
  * `none` — no 3D (2D tracking only);
  * `file` — load a verified `StereoCalibration` JSON (produced by the
    chessboard routines in `camera_calibration.py` / `stereo_calibration.py`
    or by the synthetic fixture generator);
  * `court_homography` — locate the four outer court corners in each image
    (configured pixel corners or proposed by the classical white-line detector)
    → planar homography pose with **assumed** intrinsics from `hfov_deg`.
    Validation always flags assumed intrinsics; accuracy is limited and the
    report says so.
* **Triangulation**: linear DLT with undistorted points, reprojection and
  epipolar gates (defaults 8 px / 6 px), depth and height sanity gates. Output
  `TriangulationResult(ok, X, reproj_error_px, epipolar_error_px, confidence, depth1_m, depth2_m)`.
* **3D estimator**: 6-state UKF `[x,y,z,vx,vy,vz]`, constant velocity + gravity
  (+ optional drag), chi-square gating (16.0), coasting up to `max_predict_s`
  (0.5 s) with decaying confidence; coasting is dropped when the state reaches
  the floor (free-fall cannot represent a bounce) or the horizon is exceeded.
  Physics forecast `predict_ballistic` (gravity, drag, restitution, floor
  bounces) produces the short-horizon predicted path.

### Measured vs estimated vs predicted (never mixed)

| Label | Where | Meaning |
|---|---|---|
| `state="measured"`, `source="triangulation"` | `WorldUpdate.measured`, cyan | Raw triangulated X/Y/Z of a matched stereo pair with reprojection error and sync delta. Stored in `measured_history`. |
| `state="estimated"`, `source="ukf_filtered"` | `WorldUpdate.estimate`, amber | UKF-smoothed 3D state at a measurement update. |
| `state="estimated"`, `source="triangulation_ukf2d"` | `WorldUpdate.measured` when input was motion-filtered | Triangulated from 2D UKF-filtered positions — labelled estimated, not measured. |
| `state="predicted"`, `source="ukf_coasted"` | `WorldUpdate.estimate` during detection gaps, amber dashed | UKF prior coasting, confidence decays, not measured. |
| `state="predicted"`, `source="physics_forecast"` | `WorldUpdate.predicted`, magenta dashed | Future ballistic forecast with bounces. |

The same convention holds on the dashboard: MEASURED = cyan, ESTIMATED =
amber, PREDICTED = magenta dashed. `frames.jsonl` stores `world.measured`,
`world.estimate`, `world.predicted[]` separately with their state/source tags.

## 7. Dashboard (1600×900 OpenCV canvas)

```
 header: model name, tracker (+ukf-motion), source (LIVE / FILE / SYNTHETIC), frame, FPS
 +-------------------------------+  +------------------------------------------+
 | CAMERA 1 feed (annotated)     |  |  3D TRAJECTORY (world frame, metres)     |
 +-------------------------------+  +------------------------------------------+
 | CAMERA 2 feed (annotated)     |  +------------------+  +--------------------+
 +-------------------------------+  | TOP-DOWN COURT   |  | METRICS / STATUS   |
                                    +------------------+  +--------------------+
                                    | LEGEND / SYNC / MESSAGES                 |
                                    +------------------------------------------+
```

* Camera feeds: bounding boxes (solid = tracked, dashed = coasted), centre
  cross, track ID, state, score/confidence, direction arrow, measured (cyan)
  and estimated (amber) trails, predicted 2D path (magenta dashed), label.
* 3D panel: measured points (cyan dots), estimated track (amber), predicted
  path (magenta dashed), world axes in metres, current X/Y/Z, confidence.
* Top-down court: 13.41 m × 6.10 m court, kitchen, net, measured/estimated
  positions, predicted path.
* Metrics/status: FPS, frame ms, detect ms, track ms, triangulation ms, CPU %,
  RAM MB, tracker state, detections, sync paired/unmatched/delta, calibration
  status chip, track state, reconstruction confidence.
* Legend panel: colour meanings, sync status, last message from the 3D
  estimator (e.g. coasting notice) and calibration warnings.

## 8. Outputs

Per run (when `output.save_results: true`):

* `results/tracking_data/<session>_<ts>/frames.jsonl` — one JSON object per
  frame pair: `frame, t, dt_ms, detections (per camera), primary (per camera),
  motion2d, triangulation, world, timing_ms, fps`.
* `results/test_results/<session>_<ts>/summary.json` — session, combo,
  timestamps, runtime, model, tracker, calibration, cameras, counters, 2D
  trajectory stats, triangulation stats, world 3D stats, sync stats,
  performance (FPS mean/median, frame ms mean/p95, detect/track/tri means, CPU
  %, RSS MB), outputs, calibration warnings, environment.
* `results/test_results/<session>_<ts>/dashboard_final.png` — final dashboard.
* Optional: `dashboard_frames/` PNG every N frames, and
  `results/recorded_videos/<session>_<ts>.mp4`.

Each combination writes to its own `session_name` directory, so results are
kept separately per test configuration.

## 9. Performance design for CPU-only targets

* One shared detector instance; both cameras reuse it (no duplicate model load).
* `torch` CPU inference; Ultralytics adapters run at `imgsz: 640` with
  `max_detections: 5`, `conf_threshold: 0.05`. Heatmap models run at their official
  input size (512×288 for TrackNetV3/V4 and WASB-SBDT, 320×320 for DEIMv2) — that
  is fixed by the checkpoints and must not be silently changed; if you need more
  speed, lower the Ultralytics `imgsz` or raise the confidence threshold instead.
* TrackNetV3's median background is computed once per clip (running median over the
  first frames) rather than per frame, and WASB-SBDT's affine + ImageNet
  normalisation are the only per-frame pre-processing beyond the resize.
* Tracker / triangulation / UKF code uses NumPy + SciPy only.
* Dashboard is rendered with OpenCV primitives (no GUI toolkit dependency) and
  only displayed when `display.show: true` (auto-off in headless tests with
  `--no-display`).
* Streaming outputs (JSONL per frame), history deques are bounded; each capture
  thread keeps only the newest 3 frames so a slow detector cannot build a backlog.
* Measured per-model throughput on the target class of CPU is in
  `docs/PERFORMANCE_REPORT.md` — the heatmap models are markedly slower than the
  small bbox detectors.

## 10. Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 2 | Configuration error (invalid/unknown config; **includes a selected model whose weights are missing — the message lists the exact missing files**; every one of the five required models ships a checkpoint, so this only fires if a weight file is deleted or a config points at a non-existent one) |
| 3 | Dependency or weight problem (missing package, SHA mismatch, unreadable checkpoint, missing DEIMv2 extras) |
| 4 | Fewer than two valid external cameras (GoPro/phone) in `auto` mode / camera open failure; built-in laptop webcam is never substituted |
| 5 | Selected tracking method unavailable (MonoTrack / SynthNet) |
| 6 | Runtime error |

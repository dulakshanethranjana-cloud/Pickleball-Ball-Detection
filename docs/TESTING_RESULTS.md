# Testing Results — what was verified, how, and what was not

Test dates: 2026-12-27 (baseline matrix, CLI, camera smoke), 2026-12-28
(five-required-model revision: TrackNetV4 checkpoint search + integration,
DEIMv2 diagnosis, per-camera temporal fix, camera reconnection, unit tests,
recorded-clip five-model matrix, clean-install dependency test, extract-and-verify
of the v2.0.0 release ZIP), 2026-12-28 v2.1.0 release verification on a
CPU-only Linux sandbox (section 8; no NVIDIA GPU), and 2026-12-28 v2.2.0 camera
selection / phone-camera release verification on the same CPU-only sandbox
(section 9; no physical GoPro, phone or Windows DirectShow). Original build host: Windows 11
(10.0.26300), 12th Gen Intel Core i5-1235U (10 cores / 12 threads), 8.2 GB RAM, no
NVIDIA GPU, Python 3.13.3.
Every claim below refers to a command that was actually run on the stated machine.
Numbers are in `docs/PERFORMANCE_REPORT.md`; raw outputs are under `results/`.
**Physical NVIDIA GPU validation has not been performed** (section 8).

## 1. Status of each acceptance criterion

| Criterion | Status | Evidence |
|---|---|---|
| Single `run.bat` performs the whole flow (env check → weights verify → camera detect → open both → load model → init tracker/calibration → detect/track/3D → dashboard → save) | **Verified via cmd on host virtual cameras** | `cmd /c run.bat` ran to `[DONE]`, exit 0, 2 frames processed (section 4.4). No human double-click or keyboard interaction was exercised. |
| Five required detection models (TrackNetV3, TrackNetV4, YOLO26n, WASB-SBDT, DEIMv2) integrated with real names, unmodified weights, auto-loaded | **5 of 5 registered, vendored, SHA-verified and runnable — but only 3 of 5 can detect a ball on this footage** | All five checkpoints are present and hash-verified before every run (`--verify-weights`: 7 of 7 OK). The matrix ran `tracknetv3`, `tracknetv4`, `yolo26n`, `wasb_sbdt`, `deimv2` on the same recorded clip (`PERFORMANCE_REPORT.md` §7). **TrackNetV4**: the official repo publishes no weights; an exhaustive search found only this project's own 1-epoch/8-sample CPU smoke artifact, which is integrated and labelled `SMOKE ARTIFACT` everywhere and measures 0 detections (§7.3). **DEIMv2**: official COCO ATTO weights load and run at ~99 ms/frame but its `sports ball` head peaks at 0.0922 (§7.4). Unit tests 2, 4, 5, 8 cover registration, integrity, tampering, labelling and config plumbing. |
| Two earlier checkpoints (YOLOv8n-ball, YOLO11n-ball) kept only as optional baselines | **Verified** | Registered with `role: "optional baseline"` (unit test 4), still SHA-verified, still runnable; not replaced by or renamed to the five required models. |
| Trackers A–E: UKF, OC-SORT, ByteTrack available; MonoTrack, SynthNet investigated and handled truthfully | **Verified** | 3 available trackers ran in the matrix (8 combos × 2 suites + 15 five-model combos); MonoTrack/SynthNet adapters raise `TrackerUnavailableError`, launcher exits 5; `docs/MONOTRACK_SYNTHNET_INVESTIGATION.md`. |
| Per-combination `.bat` with actual model names (25 files) | **Verified** | All 25 exist in `tests/`; the 4 unavailable ones (MonoTrack ×2, SynthNet ×2) tested to stop with code 5 (one shown in section 4.5); `YOLOv8n_ball_OCSORT.bat` and `TrackNetV4_OCSORT.bat` both tested end-to-end (section 4.5); every combo config re-validated after the five-model revision (`files: 25, bad: []`). |
| One shared detector instance serves both cameras without corrupting temporal models | **Verified in code, by unit test and at runtime** | `NeuralDetectorBase` keeps a frame window **per camera** (`_stacks[camera_id]`), so a camera switch can no longer reset the window; unit test 6 asserts the two windows slide independently and never share frames. Section 4.8 re-checks it **at runtime with the real TrackNetV3 checkpoint**: two 8-frame windows, zero shared frames, each ending with exactly its own frames. A dual-camera live run (12 pairs, two distinct devices) also completed with exit 0. Not exercised with two *physical* cameras (section 6). |
| Automatic dual-camera detection, opening, failure handling, resource release | **Partially verified** | Probe/selection/classification exercised on the host (4 usable DirectShow devices found, two distinct chosen, streams opened, threads stopped, caps released). "Fewer than two cameras" path not triggered on this host (it has 4). No physical camera pair / GoPro was present. |
| Automatic GoPro+GoPro / GoPro+Phone / Phone+Phone selection; built-in webcam never used | **Verified by unit tests and CLI; physical hardware not tested** | Tests 23–26 cover classification, all three scenarios, built-in/other exclusion, `--check-cameras`/`--phone-url` flags, phone stream probing against a local MJPEG/RTSP socket server, and a `CameraManager` auto-run in which a fake built-in device is never opened. `python main.py --list-cameras` / `--check-cameras` on the sandbox exit 4 with a scenario-specific message and official app links (no GoPro/phone present). No physical GoPro or phone was available; Windows DirectShow + `pygrabber` naming is untested (section 9). |
| GoPro Hero 9 USB webcam path investigated | **Implemented, not hardware-tested** | `go_pro_transport_status()` reports UVC-via-OpenCV available, `open_gopro` / `gopro-wifi` not installed, `verified_on_physical_gopro: false`. |
| Camera synchronisation (timestamps, buffering, fps, dropped frames, pairing) | **Verified in code and live smoke; accuracy requires real hardware** | Unit test `test_frame_synchronizer_pairing_and_dropped_frames`; live smoke produced paired frames with mean Δt 11.8 ms / max 21.1 ms (section 4.6). No hardware sync exists through USB webcams (documented). |
| Automatic stereo calibration (intrinsics, relative pose, rectification, triangulation) | **Geometry verified on synthetic data only** | Unit tests: pose-from-corners round trip, stereo build, `rectify()` (real bug fixed, section 5), triangulation exact + outlier rejection. `chessboard` routines implemented but **not exercised on real chessboard images** in this session. |
| Court-based auto-calibration | **Partially verified** | `solve_pose_from_corners` / `build_stereo_from_court` unit-tested (recovery of known pose within 5 cm, warns "assumed intrinsics"). Classical line detector `detect_court_quad` sanity-checked on fixture frames only (section 5); not validated on real court footage. |
| 3D reconstruction: correspondence, triangulation, 3D estimation, history, smoothing, physics prediction, X/Y/Z, confidences, measured vs predicted | **Verified on synthetic stereo fixture; not verified on real dual-camera data** | 8 combos × 100 frames: 100 % of attempted triangulations succeeded; labels `measured` / `estimated` / `predicted` verified by unit test and in `summary.json`; 3D accuracy only meaningful under the exact synthetic calibration. |
| Live dashboard (feeds, boxes, IDs, confidence, direction, 2D/3D trails, predicted path, coordinates, FPS, timings, sync, detection/tracking status, legend) | **Rendered in every run; human visual check limited** | Every run saved `dashboard_final.png` (1600×900); the synthetic `YOLOv8n_ball_UKF` final frame was inspected visually. Not exercised on a physical display by a person during this session. |
| Central config, CPU optimization for i5 / 8 GB / no GPU | **Verified** | Recorded clip: 0.44–11.12 fps depending on the detector (bbox models 7.2–10.9 fps, WASB-SBDT ~1.0, TrackNetV3/V4 0.4–0.6), 76–99.9 % CPU, 496–876 MB RSS. Synthetic dual-camera: 3.35–5.47 fps, 87–97 % CPU, 354–507 MB RSS. See `PERFORMANCE_REPORT.md` §2, §3, §7. |
| Camera reconnection after a stalled stream | **Verified by unit test only** | `LiveCamera._try_reconnect()` reopens a bounded number of times (`max_reconnects`, default 3) after `reconnect_after` consecutive failed reads, with a cooldown; counters are exposed in `stats()["reconnect"]` and `summary.json`, and the stall guard relaxes while `reconnecting`. Unit test 10 drives a capture object that fails forever, then one that recovers, and asserts the bound, the failure counting and that the capture thread keeps delivering frames. **Not exercised on a physical device that actually drops out.** |
| Test every valid combination, record detection, tracking continuity, misses/false, trajectory stability, 3D quality, FPS, CPU, RAM, compare, pick best from measured results | **Verified** | `tests/run_test_matrix.bat` → `results/test_results/comparison/` (25 combos: synthetic + recorded suites) and `tools/run_test_matrix.py --combos … --suite recorded` → `results/test_results/comparison_five_models/` (15 recorded runs covering the five required models + both baselines). Reports in `docs/PERFORMANCE_REPORT.md` §3–§7. |
| Separately report simulated / recorded / real-hardware results; report unavailable checkpoints | **Verified** | This file, `PERFORMANCE_REPORT.md` header, `MONOTRACK_SYNTHNET_INVESTIGATION.md`, `LICENSES.md`. |

## 2. Unit tests

Command: `python tests/test_units.py` (also `tests\run_unit_tests.bat`).
Last executed 2026-12-28 after the five-model revision, the CPU/GPU device-selection change and the v2.2.0 camera-selection / phone-stream change: **26 of 26 passed, exit 0**.

| # | Test | Covers |
|---|---|---|
| 1 | `test_config_loading_and_combos` | 25 combo configs load via `extends:` + deep merge and validate with **no issues** (`tracknetv4` is now a valid checkpoint, so its config must validate but must still carry the `SMOKE ARTIFACT` label in the registry), unknown model rejected; all 25 recorded + 25 synthetic suite profiles resolve and match their combo |
| 2 | `test_detector_parse_and_unloaded_state` | YOLO output parsing, zero-area box dropped, SHA-256 ok for every registered checkpoint that exists, tampered weights rejected, unloaded detector refuses `predict`; `tracknetv4` reports `weights_available is True`, `exists`, `sha256_ok`, 136,146,169 B and its registry `checkpoint_kind` containing `SMOKE ARTIFACT` and `known_limitation` containing `input-independent` |
| 3 | `test_empty_class_filter_accepts_every_checkpoint_class` | `classes: []` → `class_names == ()` accepts every class; a non-empty filter still rejects other classes (needed for YOLO26n's `item` class) |
| 4 | `test_required_models_are_registered_not_replaced` | the five required models are registered by real name and not replaced by YOLO baselines; their vendored official sources exist on disk (TrackNetV3 `model.py` + `LICENSE`, TrackNetV4 `LICENSE` + ported `architecture.py`, WASB `hrnet.py` + `wasb.yaml`, DEIMv2 `engine/deim/deim.py` + `config.json`) |
| 5 | `test_tracknetv4_checkpoint_is_labelled_and_the_architecture_runs` | the adapter constants (`WEIGHTS_AVAILABLE`, `SHA256`, `CHECKPOINT_KIND`, `KNOWN_LIMITATION`); `checkpoints/best.pt` exists at 136,146,169 B; its `best.pt.provenance.json` parses with `model == "TrackNetV4"`, `method == "scratch"`, `epochs_completed == 1`, `config.max_samples == 8`, `config.device == "cpu"`, `config.model_type == "TrackNetV4_TypeA"` and `best_val_loss == 0.16119540482759476` (±1e-12); `build_detector` from `tests/configs/recorded_TrackNetV4_OCSORT.yaml` **succeeds** and reports `output_kind == "heatmap"`, `frame_stack == 3`, `checkpoint_kind`, `known_limitation` and `SMOKE-TEST` in `provenance`; a detector pointed at an absent checkpoint raises `DetectorError` naming `models/ball_detection/TrackNetV4/checkpoints/best.pt`; the PyTorch port still builds (11,334,149 params), maps (1,9,288,512) → (1,3,288,512) in [0,1], and `return_motion_penalty=True` works |
| 6 | `test_heatmap_peak_threshold_and_synthesised_box` | heatmap argmax → source-pixel mapping (centre 640,360 on a 1280×720 frame), threshold gating (peak 0.7 passes at 0.5, yields nothing at 0.95), synthesised box = 1 % of frame width = 12.8 px, `info()["box_source"]` reported as `synthesised (0.010 × frame width …)` and `ultralytics_version is None`, and **per-camera temporal windows**: `camera1` and `camera2` each keep their own 3-frame stack, `camera1` slides its own window while `camera2` keeps its frames untouched (no cross-camera leakage), `reset_temporal()` and `unload()` clear every window |
| 7 | `test_wasb_inverse_mapping_matches_the_official_affine` | the WASB peak → source mapping inverts the official uniform-scale affine for 1280×720, 512×288, 1920×1080 and 640×480 within 0.05 px, and uses the same factor for both axes |
| 8 | `test_build_detector_applies_the_five_model_configs` | per-model config plumbing: YOLO26n (`class_names == ()`, raw `{0:'item'}`, 2,504,190 params), TrackNetV3 (heatmap, stack 8, (512,288), 11,341,000 params, threshold 0.5, "pickleball" in `trained_on`, MIT), WASB (1,481,427 params, "not pickleball"), DEIMv2 (bbox, (320,320), conf 0.4, 508,985 params, `_ball_ids == [32]`, `class_names == ("sports ball",)`, non-commercial licence) |
| 9 | `test_frame_synchronizer_pairing_and_dropped_frames` | tolerance pairing, unmatched counting, out-of-order / dropped frames |
| 10 | `test_camera_reconnect_recovers_a_stalled_stream` | `LiveCamera` reconnection: a capture whose `read()` fails forever is reopened a bounded number of times (`max_reconnects=2`), the dead cap is released and a working one bound in, `reconnects / reconnect_attempts / reconnect_failures` and `stats()["reconnect"]` are counted correctly, a failing `open()` is reported (`"reconnect 2/2 failed"`) instead of raising out of the capture thread, the attempt bound is respected, `max_reconnects=0` disables reconnection entirely, and the **capture thread itself** reconnects and keeps delivering frames |
| 11 | `test_kalman_and_assignment_primitives` | `iou_matrix` (cxcywh), `center_distance_matrix`, `linear_assignment`, `KalmanBoxFilter` predict/update |
| 12 | `test_trackers_keep_id_across_detection_gap` | OC-SORT, ByteTrack, UKF: ball keeps one ID across a 3-frame detection gap with a distractor present; coasted while missing, tracked again after |
| 13 | `test_unavailable_adapters_report_truthfully` | MonoTrack / SynthNet raise "not available" naming missing assets and licence; `describe_method` reports `available: False` |
| 14 | `test_ukf_motion_filter_states` | `UKFMotionFilter` filtered / predicted / horizon-exceeded returns `None` |
| 15 | `test_court_model_and_pose_from_corners` | court regions and 8 boundary segments, look-at extrinsics, pose-from-corners round trip (< 1e-3 px), `build_stereo_from_court` recovers camera centres within 5 cm and warns about assumed intrinsics, corner ordering on a trapezoid quad (regression test for the bug in section 5) |
| 16 | `test_stereo_calibration_roundtrip_and_rectify` | save/load, baseline, projection, `rectify()` maps + Q |
| 17 | `test_triangulation_exact_and_outlier_rejection` | DLT recovers a 3D point from exact projections; a corrupted camera-2 point is rejected |
| 18 | `test_trajectory_3d_labels_coasting_and_floor_guard` | measured → estimated labels; coasting labelled predicted (`ukf_coasted`); below-floor guard sets filter to "not measured"; motion-filter input labelled `estimated / triangulation_ukf2d`; ballistic forecast + bounce; `fit_ballistic` recovers v0 and gravity |
| 19 | `test_trajectory_2d_keeps_measured_and_estimated_separate` | 2D trail keeps measured vs estimated points separate |
| 20 | `test_dashboard_renders_all_states_without_error` | 1600×900 dashboard renders with tracked and coasting states |
| 21 | `test_device_selection_and_cuda_fallback` | `hardware.resolve_device`: `auto` → `cuda:0` when a usable GPU is reported, `cpu` when not; explicit `cpu`; unavailable requested `cuda` / invalid index / unknown device → `cpu` with `fallback=True` and a reason; Ultralytics device argument mapping; live `detect_hardware()` consistency; `config/settings.yaml` ships `device: auto` |
| 22 | `test_detector_cuda_error_falls_back_to_cpu` | a CUDA inference error on the Ultralytics path and on the neural (heatmap) path switches the detector to CPU, retries once on CPU, reuses the same temporal frame window (not advanced twice), records `device_fallback`/`device_reason` in `info()`, and counts the successful CPU call |
| 23 | `test_camera_classification_and_selection_rules` | `classify_name` for GoPro / phone / built-in / other / unknown names; `select_cameras` for Scenario A (two GoPros), B (one GoPro + phone, GoPro is Camera 1), C (two phones); built-in and generic USB/OBS devices are ignored and never chosen even when no external pair exists; `CameraSelection` records `laptop_webcam_excluded: true`, role records and ignored reasons; clear errors when the pair is incomplete |
| 24 | `test_phone_stream_probing_and_discovery` | `probe_phone_url` against a local HTTP MJPEG server (2xx + multipart content type accepted, non-image/404/closed port rejected) and a local RTSP OPTIONS socket (200 accepted); `discover_phone_streams` merges explicit streams (failed explicit URLs kept with a reason) with a mocked local host scan and drops auto-scan misses; URL/port helpers |
| 25 | `test_camera_manager_auto_selects_and_never_uses_builtin` | `CameraManager` auto mode with a fake scanner returning a built-in, a GoPro and a phone: selects GoPro + phone, opens only those two sources, never opens the built-in, records scenario/roles in `source_info`; two GoPros and two phones select correct roles; no valid pair → `CameraUnavailableError` (not built-in fallback); explicit mode refuses a built-in name |
| 26 | `test_phone_setup_assets_and_cli_commands` | `phone_setup/PHONE_CAMERA_SETUP.md`, `OFFICIAL_APPS.json`, `OPEN_PHONE_APP_LINKS.bat`, all 7 QR PNGs and `docs/CAMERA_SETUP.md` exist; every official link is http(s); no APK/installer binary is bundled; `main.py` exposes `--check-cameras` and repeatable `--phone-url`; `config/settings.yaml` has the `camera.phone` block |

## 3. Static and CLI checks

| Command | Result |
|---|---|
| `python main.py --self-test` | PASS, exit 0: python deps ok; **sha256 ok for all 7 registered models** (`tracknetv3, tracknetv4, yolo26n, wasb_sbdt, deimv2, yolov8n_ball, yolo11n_ball`); **all five required models registered**; "models without published weights (reported, not failed) — **none**"; config valid (`model=yolo26n tracker=ocsort motion_filter=none`); `ocsort/bytetrack/ukf` available, `monotrack/synthnet` UNAVAILABLE; calibration file missing reported as info; court 13.4112 × 6.0960 m |
| `python main.py --verify-weights` | `Verified 7 of 7 registered models; all weights intact`, exit 0 — every checkpoint hashed and matched (TrackNetV3 `best.pt` 136,209,182 B / `832a52bc…e26`; **TrackNetV4 `best.pt` 136,146,169 B / `db0cd667…07a1`**; YOLO26n `best.pt` 5,363,525 B; WASB badminton 6,102,633 B; DEIMv2 safetensors 2,120,688 B; `best.zip` 6,482,666 B; `pickleball_ball_best.pt` 5,505,882 B). TrackNetV4 and DEIMv2 additionally print their `kind` and `limitation` lines right under the hash, so a verified weight can never be read as a working detector |
| `python main.py --list-models` | 7 models, **all with weights YES**: `tracknetv3` (heatmap), `tracknetv4` (heatmap, + `checkpoint: SMOKE ARTIFACT, not a trained detector…` and `limitation: …input-independent…`), `yolo26n` (bbox), `wasb_sbdt` (heatmap), `deimv2` (bbox, + `limitation: generic MS COCO release…peaks at 0.09…`), `yolov8n_ball` (bbox, baseline), `yolo11n_ball` (bbox, baseline); exit 0, no "no weights available" closing line |
| `python main.py --list-combos` | 25 combinations, **21 available / 4 unavailable** — unavailable: `YOLOv8n_ball_MONOTRACK`, `YOLOv8n_ball_SYNTHNET`, `YOLO11n_ball_MONOTRACK`, `YOLO11n_ball_SYNTHNET` (no published assets); `TrackNetV4_OCSORT` is now **YES**; exit 0 |
| `python main.py --list-cameras` | host DirectShow probe: **4 usable devices** — index 0 e2eSoft iVCam #2 (virtual, streams 1280×720), 1 iVCam #1, 2 iVCam #3, 3 HP TrueVision HD Camera (built-in, 640×480); GoPro status block shown (`verified_on_physical_gopro: false`) |
| `python main.py --dry-run` | exit 0: `[ok] detector loaded: YOLO26n sha256=b56ffb7f00ac8386… params=2504190 classes={0: 'item'} load=0.311 s`, `[ok] tracker ready: ocsort motion_filter=none`, `[warn] calibration: 3D unavailable (calibration file not found …) -> 2D tracking only`, `[dry-run] initialisation complete; cameras were not opened.` |

## 4. Integration test matrix (the main verification)

Command: `tests\run_test_matrix.bat` → `tools/run_test_matrix.py`
(exit code 0). Outputs: `results/test_results/comparison/` (`comparison.md`,
`comparison_synthetic.csv`, `comparison_recorded.csv`, 12 `synthetic_*.json`,
12 `recorded_*.json`), plus one run directory per valid combination under
`results/test_results/` and `results/tracking_data/`.

### 4.1 Synthetic calibrated stereo suite — 8 runs, all exit 0
Fixture `tests/fixtures/synthetic_dual` (960×540, 30 fps, 100 frames, 2 cameras,
exact generated ground truth + exact generated calibration, `source:
synthetic_exact`, validation ok, baseline 10.02 m).

* All 8 valid combinations: 0 ID switches on both cameras, detection precision
  1.00, 100 % of attempted triangulations succeeded (68–84 per run), 3D errors
  in the centimetre range (see `PERFORMANCE_REPORT.md` §2), exit 0.
* 4 unavailable combinations per suite recorded as `UNAVAILABLE` with the
  adapter's reason — not run, not simulated.

### 4.2 Recorded real clip suite — 8 runs, all exit 0
Fixture `tests/fixtures/recorded/demo.mp4` (1280×720, 30 fps, 387 frames, real
footage, one camera, **no labels**, 2D only, `calibration.mode: none`).

* All 8 valid combinations ran; 4 unavailable recorded as `UNAVAILABLE`.
* Descriptive results in `PERFORMANCE_REPORT.md` §3. No accuracy numbers are
  claimed for this clip.

### 4.3 Frame accounting
Synthetic runs processed `frames_processed = 100`; recorded runs processed 387
frame pairs with primary track continuity 1.00 for every combination.

### 4.4 `run.bat` end-to-end on host virtual cameras
Executed as `cmd /c run.bat` with piped newlines (the launcher ends with a
`pause`). Re-run 2026-12-28 after the default changed to YOLO26n + OC-SORT, with
`--max-frames 2 --no-display`. Output: dependencies ok → **`Verified 7 of 7
registered models; all weights intact`** → cameras detected (2 distinct devices,
`monocular=False`) → `[ok] detector loaded: YOLO26n sha256=b56ffb7f00ac8386…
params=2504190 classes={0: 'item'} load=0.2 s` → `[ok] tracker ready: ocsort
motion_filter=none` → `[warn] calibration: 3D unavailable … -> 2D tracking only`
→ 2 frames processed (19.76 s, 3.97 fps mean, detect 231.8 ms, track 0.24 ms,
CPU 69.3 %, RSS 589.1 MB, sync mean Δt 11.554 ms / max 12.697 ms) → tracking
jsonl + `dashboard_final.png` + `summary.json` saved →
`[DONE] Pickleball AI finished. Results are in the results\ folder.` → **exit 0**.
No human double-click or keyboard interaction was exercised.

The earlier 2026-12-27 run (default was then YOLOv8n-ball) also reached `[DONE]`
with exit 0 and 2 frames processed; the flow is unchanged, only the model differs.

### 4.5 Per-combination launchers
* `tests\YOLO11n_ball_MONOTRACK.bat`: prints
  `[unavailable] MonoTrack is not available in this build: … Missing assets:
  court_detection_checkpoint, pose_checkpoint, tracknet_checkpoint,
  hitnet_checkpoint` → `[EXIT] … stopped with code 5.` → exit code 5.
* `tests\TrackNetV4_OCSORT.bat --no-display --max-frames 1` (re-run 2026-12-28,
  now that the smoke checkpoint is in place): exit code **0**, no missing-file
  report. It loads the checkpoint (`sha256=db0cd667624f7450… params=11334149
  load=0.544 s`), prints the mandated caveat
  `[init] LIMITATION (TrackNetV4): the only TrackNetV4 checkpoint in this project
  is a 1-epoch/8-sample CPU smoke artifact; … peaks at 0.4946 < the 0.5 threshold,
  so it yields zero detections. …`, processes 1 frame pair (22.02 s, detect
  3412.5 ms, RSS 914.0 MB), saves its three outputs and prints
  `[DONE] TrackNetV4_OCSORT finished.` It never falls back to another model and
  never claims a detection. Before the checkpoint was found this same launcher
  stopped with exit code 2 and the missing-file report.
* A detector pointed at an **absent** TrackNetV4 checkpoint still raises
  `DetectorError` naming `models/ball_detection/TrackNetV4/checkpoints/best.pt`
  (unit test 5), so the missing-file path is still exercised.
* `tests\YOLOv8n_ball_OCSORT.bat --config tests\configs\recorded_YOLOv8n_ball_OCSORT.yaml --max-frames 3 --no-warmup`:
  exit 0, tracked = 3, `[DONE] YOLOv8n_ball_OCSORT finished. Results saved under results\`.

### 4.6 Live-camera smoke test (auto mode, virtual devices, no ball in view)
Before the fixes in section 5, the auto-mode run with `--max-frames 12`
processed 129 frames instead of 12 and reached 1357.5 MB RSS. After the fixes,
the same command processed **12 frames in 22.2 s** (includes one-time load and
warm-up), sync mean Δt 11.8 ms / max 21.1 ms with 2 unmatched frames and
within-tolerance ratio 1.0, 0 detections (no ball in the scene), 89.8 % CPU,
560.6 MB RSS peak, calibration file missing → warning + 2D only, exit 0, and
the capture threads/cameras were released on exit.

### 4.7 Five-required-model recorded matrix — 15 runs, all exit 0 (2026-12-28)
Command: `python tools/run_test_matrix.py --suite recorded --combos <15 combos>`
with `tests/configs/recorded_<COMBO>.yaml`. Every run used the **same** clip
(`tests/fixtures/recorded/demo.mp4`, 387 frames) and processed all 387 frames.
Outputs: `results/test_results/comparison_five_models/` (`comparison_recorded.csv`,
`comparison.md`, 15 `recorded_*.json`). Numbers and the selection are in
`docs/PERFORMANCE_REPORT.md` §7.

* **All five required models ran**: YOLO26n ×3 trackers, WASB-SBDT ×3,
  TrackNetV3 ×3, TrackNetV4 ×1, DEIMv2 ×3, plus the two baselines (YOLOv8n-ball,
  YOLO11n-ball) × OC-SORT = 15.
* **Five of the seven registered models produce detections on this clip**
  (`yolo26n` 1.0000, `yolov8n_ball` 0.9070, `yolo11n_ball` 0.8605,
  `wasb_sbdt` 0.8165, `tracknetv3` 0.7364 detection rate); **two return zero
  detections and are reported as smoke tests, never as capability measurements**:
  `tracknetv4` (smoke checkpoint, performance report §7.3) and `deimv2`
  (generic COCO weights, §7.4).
* **No accuracy claim is made for any row** — the clip has no ground-truth labels.
* The 4 unavailable combinations (MonoTrack ×2, SynthNet ×2) were not run.

### 4.8 Dual-camera runtime smoke with a temporal model (2026-12-28)
Command: `python main.py --config config\combos\TrackNetV3_OCSORT.yaml
--max-frames 12 --no-display` (auto camera mode, host virtual devices, **no ball
in view**). Exit 0, 75.06 s, log kept as `results/test_results/_dualcam_smoke.log`
(scratch — not shipped).

| Item | Measured |
|---|---|
| Cameras | 4 devices probed, **2 distinct ones opened** (`camera1` = index 0 e2eSoft iVCam #2, `camera2` = index 1 e2eSoft iVCam #1), both 1280×720@30, `monocular: false` |
| Frames processed | 12 pairs |
| Sync | mean Δt **16.686 ms**, max Δt **47.135 ms**, tolerance 50 ms, `pairs_within_tolerance_ratio` **1.0**, 2 unmatched (`camera1` pending 1) |
| Bounded backlog | `camera1` frames_read 1705 / dropped_stale 1687; `camera2` 1613 / 1597 — the `deque(maxlen=3)` bound held, RSS peak **745.3 MB** (the pre-fix behaviour reached 1357 MB) |
| Reconnection | `stats()["reconnect"]` present per camera (`max_attempts: 3`, `attempts: 0`) — no dropout occurred, so the path was **not** exercised by hardware |
| Model | TrackNetV3 loaded, sha256 `832a52bc…e26`, 11,341,000 params, `output_kind: heatmap`, `frame_stack: 8`, `box_source: synthesised (0.010 × frame width …)` |
| Detections | 0 (the virtual cameras show no ball) — **not a benchmark** |
| Throughput | 0.22 fps mean, detect 4477.5 ms/frame for **two** 1280×720 streams through an 8-frame temporal model; CPU 97.8 % |
| Calibration | file missing → warning + 2D tracking only (correct: no 3D stage was claimed) |

**Per-camera temporal windows, verified at runtime with the real checkpoint**
(separate in-process check against `tests/fixtures/recorded/demo.mp4`, the actual
`TrackNetV3Detector` built from `tests/configs/recorded_TrackNetV3_OCSORT.yaml`,
frames fed alternately as `camera1, camera1, camera2, camera1, camera2`):

* `_stacks` holds exactly two keys, `camera1` and `camera2`, each of length
  `frame_stack = 8`.
* **Zero frames are shared between the two windows** (byte-identical comparison).
* `camera1`'s window ends with exactly its own frames *f1, f3*; `camera2`'s ends
  with exactly *f2, f4* — each camera's history slides independently, which is
  the bug fixed in section 5.
* TrackNetV3's running-median background buffers are per camera too
  (`_bg_frames`: `camera1` 3, `camera2` 2; `_bg_cache` still empty because fewer
  frames were supplied than the median needs).
* 5 inference calls, 0 failures; `unload()` cleared `_stacks` and `_bg_cache`.

Still **not** verified: two *physical* cameras, a real dropout/reconnect on
hardware, and 3D under a real dual-camera calibration (section 6).

### 4.9 Clean-install dependency test (2026-12-28)

Question answered: **does a fresh `pip install -r requirements.txt -r
requirements-extras.txt` provide everything the shipped runtime path imports?**
Three executed checks, no package was uninstalled from the build host.

**(a) AST import scan of the runtime path.** Every `.py` outside `third_party/`,
plus the three vendored files the adapters actually load
(`TrackNetV3-master/model.py`, `WASB-SBDT-main/src/models/hrnet.py`) and the whole
`DEIMv2-main/engine` tree. Result: every name declared in the two requirements
files resolves; the only undeclared names are

| Name | Where | On the executed path? |
|---|---|---|
| `engine` | `detection/detector_deimv2.py` | **False positive** — the DEIMv2 engine package is added with `sys.path.insert()` before the import, so a static resolver cannot see it from the project root. It resolves at run time (DEIMv2 ran all 387 recorded frames). |
| `MultiScaleDeformableAttention` | `engine/backbone/ms_deform_attn.py` | No — DINOv3 backbone variants only; the ATTO checkpoint uses `HGNetv2`. |
| `timm` | `engine/backbone/timm_model.py` (function-local) | No — timm-based backbones only. |
| `defusedxml` | `engine/data/dataset/voc_detection.py` (guarded) | No — VOC *training* dataset loader. |
| `xformers` | `engine/backbone/dinov3/layers/sparse_linear.py` | No — DINOv3 sparse attention only. |

None of the four was added to the requirements files ("do not include unnecessary
dependencies"); they are documented here as unused vendored branches. Proof they are
off-path: DEIMv2 loaded and processed frames with **0 inference failures** in the
15-run matrix (§4.7) and again in this test.

**(b) tensorflow / keras drag-in traced.** With tensorflow present on the build host
(2.20.0), importing the DEIMv2 engine pulls in tensorflow → keras → matplotlib,
pandas and rich. The single origin is

```
engine/core/_config.py:12   from torch.utils.tensorboard import SummaryWriter
  -> torch/utils/tensorboard/__init__.py:1   import tensorboard          (unguarded)
  -> tensorboard/compat/__init__.py:45       tf()  (LAZY loader)
       try: import tensorflow -> return tensorflow
       except ImportError: return tensorflow_stub                          (fallback)
```

So tensorflow is **optional**: `tensorboard.compat.tf` falls back to the bundled
stub. Measured cost of its presence on this host: DEIMv2 RSS **601 MB → 264 MB**
without it, plus ~6 s of TF oneDNN initialisation at load. It is an environment
artefact, not a project dependency, so nothing is declared for it.

**(c) Simulated clean install** — a fresh interpreter in which absolute
`tensorflow` / `keras` imports raise `ImportError`, then all five required
detectors are built from the registry and run on recorded frames:

| Model | Loads | Runs | Detections (3 frames) | Inference failures | RSS after |
|---|---|---|---|---|---|
| `deimv2` | yes | yes | 0 (see §7.4) | 0 | 264 MB |
| `yolo26n` | yes | yes | 0 | 0 | 315 MB |
| `tracknetv3` | yes | yes | 1, 1, 1 | 0 | 522 MB |
| `wasb_sbdt` | yes | yes | 0, 0, 1 | 0 | 606 MB |
| `tracknetv4` | yes | yes | 0 (smoke artifact, §7.3) | 0 | 668 MB |

**5 of 5 detectors load and run with tensorflow unimportable**; exactly one blocked
import attempt occurred (the tensorboard lazy loader), which took the stub path.

**Defect found and fixed by this test:** `tensorboard` was declared nowhere, yet a
simulated install without it makes DEIMv2 fail with
`DetectorError: [deimv2] official engine imports failed (ImportError: tensorboard is
not installed)`. Fixed by declaring `tensorboard>=2.18` in `requirements-extras.txt`
(the floor that supports Python 3.10–3.13), adding it to the detector's
`REQUIRED_PACKAGES` so the failure is reported before the engine import, and
documenting it in `LICENSES.md`, `README.md` and `RESOURCE_INVENTORY.md`. The three
DEIMv2 launchers install `requirements-extras.txt` on demand, so a clean machine now
gets it automatically. Re-verified after the fix: `--verify-weights` 7/7 exit 0,
unit tests **20/20 passed**, and the simulated clean install above is 5/5.

### 4.10 Independent extract-and-verify test of the v2.0.0 release ZIP (2026-12-28; historical — current suite is 22 tests)

`PICKLEBALL_AI_v2.0.0.zip` was extracted into an empty folder outside the build
tree (`%TEMP%\pbai_v2_verify`) and every check below was run from the extracted
copy only:

| Check run from the extracted tree | Result |
|---|---|
| extraction | 584 entries → 584 files, total bytes equal to the archive's declared uncompressed size |
| `python main.py --self-test` | `SELF-TEST: PASS`, exit 0 (registered models sha256 ok, config valid) |
| `python main.py --verify-weights` | `Verified 7 of 7 registered models; all weights intact`, exit 0 |
| `pytest tests/test_units.py -q` | **20 passed**, exit 0 |
| `python main.py --config tests/configs/recorded_YOLO26n_OCSORT.yaml --max-frames 3 --no-display` | exit 0; 3 frames at 8.97 fps mean, RSS 496.5 MB |
| `python main.py --config tests/configs/recorded_DEIMv2_OCSORT.yaml --max-frames 3 --no-display` | exit 0; DEIMv2 loads, prints `[init] LIMITATION (DEIMv2)`, 3 frames at 7.65 fps mean, 0 detections (expected, §7.4 of `PERFORMANCE_REPORT.md`) |

The **first extraction** (579 entries) failed
`test_build_detector_applies_the_five_model_configs` with
`ModuleNotFoundError: No module named 'engine.core._config'`. Cause: the packaging
exclusion rule dropped every file whose name starts with `_` unless it was
`__init__.py` / `__main__.py`, which removed five vendored DEIMv2 engine modules
(`engine/core/_config.py`, `engine/solver/_solver.py`, `engine/data/_misc.py`,
`engine/data/dataset/_dataset.py`, `engine/data/transforms/_transforms.py`). The
rule now treats `_name.py` as Python source, and the build asserts that every `.py`
file of the source tree is staged (238/238). The re-extracted archive above passes
(§5).

## 5. Defects found by testing and fixed

| Defect | Where | Fix | Re-verified by |
|---|---|---|---|
| `cv2.stereoRectify` raised an internal assertion on the relative translation vector (shape `(3,)`) | `calibration/stereo_calibration.py` `rectify()` | pass `T_rel.reshape(3, 1)` | unit test 9 |
| Live loop checked `max_frames` only at the top of the while loop, so `--max-frames 12` yielded 129 frames | `camera/camera_manager.py` `_iter_live_pairs` | check after each yielded pair inside the inner loop | live smoke: 12 frames |
| Unbounded capture backlog in `LiveCamera` when detection is slower than the camera (RSS 1357 MB) | `camera/camera_manager.py` `LiveCamera` | bounded `deque(maxlen=3)` under a lock, `dropped_stale` counter exposed in stats/`summary.json` | live smoke: 561 MB |
| `order_corners_tl_tr_br_bl` returned duplicate corners for trapezoid-like quads (the min/max x+y and x−y heuristics picked the same vertex twice, and the angle-sort fallback re-applied the same heuristics) | `calibration/auto_calibration.py` | walk around the centroid in increasing atan2, start at the min-sum vertex, fix orientation by cross product | unit test 8 (trapezoid regression case) + fixture sanity check: 4 distinct corners returned on both synthetic camera frames |
| **Dual-camera temporal state reset**: one shared detector instance is fed `camera1` then `camera2` alternately, and the temporal base dropped the whole frame window on every camera change. For the heatmap models (TrackNetV3/V4, WASB-SBDT) each inference therefore saw a window filled with duplicated copies of *one* frame — the motion cue that drives all three models was destroyed. Found by reading `pipeline.py:299-300` against `nn_base.py` during the five-model integration, not by a failing run (the recorded fixture is monocular, `camera2: null`, so earlier single-camera numbers are unaffected). | `detection/nn_base.py`, `detection/detector_tracknetv3.py` | per-camera windows: `_stacks: dict[str, list[np.ndarray]]` keyed by `camera_id` (bounded to `max_camera_keys = 8`, FIFO eviction), `_infer(stack, camera_id)`; TrackNetV3's running-median background likewise became per-camera (`_bg_cache` / `_bg_frames`) with `set_background()` still a global override | unit test 6 (independent sliding windows, no leakage, `reset_temporal`/`unload` clear them) **and section 4.8** (runtime check with the real TrackNetV3 checkpoint: two 8-frame windows, zero shared frames, each ending with exactly its own frames; plus a 12-pair dual-camera live run, exit 0) |
| **Release ZIP dropped five vendored DEIMv2 engine modules** (`engine/core/_config.py`, `engine/solver/_solver.py`, `engine/data/_misc.py`, `engine/data/dataset/_dataset.py`, `engine/data/transforms/_transforms.py`) — the archive did not match the source tree, so DEIMv2 could not import its engine from an extracted copy | release packaging step (workspace scratch script, not shipped) | the exclusion rule treated any `_`-prefixed name as scratch; `_name.py` is now kept as Python source, and the build asserts that every `.py` file of the source tree is staged (238/238) | section 4.10: the first extracted archive failed unit tests 19/20; after the fix the re-extracted archive passes 20/20 and DEIMv2 loads and runs from the extracted copy |
| **Undeclared hard dependency `tensorboard`** — the vendored official DEIMv2 engine imports `torch.utils.tensorboard` at module level (`engine/core/_config.py:12`), and `torch/utils/tensorboard/__init__.py:1` imports the `tensorboard` package unguardedly. Neither torch nor ultralytics declares it, so a clean install following the requirements files could not load DEIMv2 at all. Found by the simulated clean install in section 4.9(c), not by a run on the build host (where tensorboard happened to be installed). | `requirements-extras.txt`, `detection/detector_deimv2.py` | declare `tensorboard>=2.18` in the extras file (the floor supporting Python 3.10–3.13) and add it to `REQUIRED_PACKAGES` so the detector reports it before the engine import; documented in `LICENSES.md`, `README.md`, `RESOURCE_INVENTORY.md`. The three DEIMv2 launchers install the extras file on demand. | section 4.9(c): with `tensorboard`/`tensorflow` unimportable, DEIMv2 fails before the fix and **5/5 detectors load and run after it**; `--verify-weights` 7/7 exit 0; unit tests 20/20 |

Documentation-only correction: `camera/camera_manager.py` docstring said
`cameras.mode`; the config section is `camera`.

Observation during the fixture sanity check (not a defect): `detect_court_quad`
returns a valid four-corner quadrilateral on both clean synthetic camera
frames (area ≈ 7 % of the frame), but this is a *partial* court region — the
fixture's camera 1 does not see all four outer court corners, so it is not the
true outer court quad. On `demo.mp4` it correctly refuses
("detected quadrilateral too small, area 0.004"). Manual corners in the config
remain the reliable input for `court_homography`; `auto_detect` must be
visually verified on a real, unobstructed court view before trusting it.

## 6. Not verified here (and why)

| Item | Reason | What would be needed |
|---|---|---|
| Real GoPro Hero 9 streaming (USB Webcam mode) | No GoPro hardware on the build host | Connect a Hero 9, enable USB Webcam mode, run `python main.py --list-cameras`, then `run.bat` |
| Two physical cameras running together at full rate, sustained | Host has only virtual iVCam feeds and one 640×480 built-in camera; 12-frame smoke only | Run `run.bat` on a machine with two real cameras; check `cameras.*.actual`, `dropped_stale`, `sync` in `summary.json` |
| Real stereo calibration with a chessboard | No printed board / real camera pair | Capture chessboard images per camera, run `calibration/camera_calibration.py: calibrate_intrinsics` and `calibration/stereo_calibration.py: calibrate_stereo`, save `StereoCalibration` JSON, set `calibration.file` |
| Metric 3D accuracy on real footage | Requires the calibration above and two synced cameras; only the synthetic fixture (exact calibration) was measured | Re-run the matrix on your own dual-camera clips |
| `court_homography` end-to-end on a real court | Only geometry was unit-tested; the line detector was sanity-checked on fixture/demo frames | Supply or verify the four corner pixels per camera, or test `auto_detect` on your court view; expect "assumed intrinsics" warnings |
| Live-view interaction (pressing `q`, window on a physical monitor) | No human interaction during automated runs; `--no-display` was used for matrix runs | Watch a live run |
| MonoTrack, SynthNet | No pretrained checkpoints/weights are published; adapters report UNAVAILABLE (exit 5) | See `docs/MONOTRACK_SYNTHNET_INVESTIGATION.md` |
| **A functional (trained) TrackNetV4 detector** | The official repository (ICASSP 2025) publishes **no** checkpoint — the links in its `docs/RESULT.md` are literal `[Download](#)` placeholders. An exhaustive search of every project directory, archive and previous workspace found TrackNetV4 weights in exactly one place, `_build/kaggle_work/`, produced by this project's own `training/train.py` as a **1-epoch / 8-sample / CPU smoke artifact** (`RESOURCE_INVENTORY.md` §2B). That file is integrated, SHA-verified, loads strictly at 11,334,149 params and **runs** — but its heatmap is measured to be input-independent (peak 0.4946 < the 0.5 threshold), so the 387-frame recorded run returns 0 detections at 0.52 fps. **The measured row is a smoke-test result; no TrackNetV4 detection or tracking capability is claimed.** | Fine-tune on annotated pickleball data (GPU required, explicit approval under this project's training gate), or obtain official weights, then set `detection.models.tracknetv4.checkpoint` and re-run `tools/run_test_matrix.py --suite recorded --combos TrackNetV4_OCSORT` |
| **DEIMv2 detecting a pickleball** | The official HuggingFace ATTO COCO weights load and run (387 frames at ~99 ms, `person` up to 0.81), but the `sports ball` head peaks at **0.0922** (0.1177 with 2×2 magnified tiles) against the official 0.4 threshold. The adapter was audited step by step against the official notebook/engine and is faithful; the input size is locked to 320×320 by the published anchors. This is a checkpoint-capability limit, not a defect, and **no threshold was lowered to force output**. | Fine-tune DEIMv2 on annotated pickleball data (GPU, explicit approval) |
| Camera reconnection on a real hardware dropout | Unit test 10 drives a capture object that fails forever and one that recovers, and the dual-camera run exposes `reconnect: {max_attempts: 3, attempts: 0}` per camera — but no device on this host actually dropped out | Unplug/replug a webcam (or let a GoPro sleep) mid-run and check `summary.json`'s `reconnect` counters and `read_failures` |
| Per-camera temporal windows under two **physical** camera streams | Verified at runtime on the host's two virtual devices with the real TrackNetV3 checkpoint (section 4.8: two independent 8-frame windows, zero shared frames) and by unit test 6; sustained full-rate operation on real hardware was not | Run `TrackNetV3_OCSORT.bat` with two real cameras (auto mode) and check `summary.json`: both windows must advance and `sync` must stay within tolerance |

## 7. Real-file vs synthetic summary

* **Synthetic** (simulated): all 3D errors, forecast errors, recall/precision
  against ground truth, calibration geometry, ID-switch counts on the stereo
  fixture.
* **Recorded real footage, no labels** (descriptive): detector frame rate on
  real imagery, score, detections per frame, track ID stability, smoothness,
  speed, FPS/CPU/RAM — for the 2026-12-27 baseline matrix (8 combos × 2 suites)
  **and** the 2026-12-28 five-model matrix (15 runs, all five required models).
  Never accuracy: the clip has no ground truth.
* **Smoke tests** (model runs, cannot detect): TrackNetV4 (1-epoch/8-sample CPU
  checkpoint, input-independent heatmap) and DEIMv2 (generic MS COCO weights,
  `sports ball` peaks at 0.09 on this footage). Their rows are reported as
  throughput/integration evidence only.
* **Host virtual cameras**: enumeration/selection, live loop, frame pairing,
  memory bound, bounded reconnection state, per-camera temporal windows. No ball
  present, no accuracy claim.
* **Physical GoPro / dual real cameras**: untested — requires your hardware.

## 8. Release v2.1.0 verification (2026-12-28, CPU-only Linux sandbox)

The GPU auto-detection / CPU fallback change was verified on a host with **no
NVIDIA GPU**: Intel Xeon (4 threads), 7.76 GB RAM, Python 3.12.16,
`torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`, `ultralytics 8.4.263`,
`opencv 5.0.0`, `numpy 2.5.4`, `scipy 1.18.1`, `psutil 7.2.2`.

| Check | Result |
|---|---|
| `python tests/test_units.py` | **22/22 passed**, exit 0 (includes device selection/fallback and runtime + load-time CUDA-fallback tests) |
| `python main.py --self-test` | `SELF-TEST: PASS`, exit 0; execution-device line reports CPU Xeon 4 threads / 7.76 GB RAM / CUDA unavailable (PyTorch CPU-only build) / recommended cpu |
| `python main.py --verify-weights` | `Verified 7 of 7 registered models; all weights intact`, exit 0 |
| Syntax / import audit | 239 `.py` files parsed (0 syntax errors), 53 first-party files, 44 first-party modules imported (0 failures) |
| Config audit | 75 YAML configs (25 combos + 25 recorded + 25 synthetic) load and validate, 0 issues |
| `python main.py --config <7 models> --dry-run` | all 7 registered detectors load, `device=cpu`, `requested=auto`, `fallback=False`, exit 0 |
| Five-model recorded CPU smoke (5 frames each) | all exit 0: TrackNetV3 1.84 fps / 849 MB RSS, TrackNetV4 1.90 fps / 901 MB, YOLO26n 41.26 fps / 474 MB, WASB-SBDT 3.50 fps / 624 MB, DEIMv2 45.88 fps / 534 MB; TrackNetV4 and DEIMv2 print their documented limitations |
| Synthetic calibrated stereo smoke (12 frames, YOLO26n) | exit 0; 11/11 attempted triangulations OK, 11 measured + 1 coasted 3D updates, mean recon confidence 0.8296, calibration `synthetic_exact` |
| `--device auto` (via temp config) | exit 0, startup/`summary.json`: `device=cpu`, `device_requested=auto`, `fallback=false`, reason `auto: no usable CUDA GPU (...) -> using CPU` |
| `--device cpu` | exit 0, `device=cpu`, `device_requested=cpu`, `fallback=false` |
| `--device cuda` on this CPU-only host | exit 0, `device=cpu`, `device_requested=cuda`, `fallback=true`; reason recorded in `summary.json` and detector record; run continues on CPU |
| Load-time & inference-time CUDA fallback (simulated in unit tests) | detector rebuilt on CPU after a simulated CUDA load error; same frame/window retried once on CPU after a simulated CUDA inference error; `device_fallback`/`device_reason` recorded |
| Local documentation links | 0 broken relative links; all tracked files present |

**Not verified:** actual CUDA execution on a physical NVIDIA GPU, real GPU
throughput, and CPU-vs-GPU benchmark numbers. No NVIDIA GPU or CUDA driver was
present on the verification host, so no GPU claim beyond the simulated unit-test
coverage is made. The five-model smoke numbers above are short CPU measurements on
a 4-thread Xeon sandbox, not the i5 target-machine performance numbers in
`docs/PERFORMANCE_REPORT.md`.

## 9. Release v2.2.0 verification (2026-12-28, CPU-only Linux sandbox)

The three-scenario camera selection / phone-camera release was verified on the
same CPU-only host as section 8: Intel Xeon (4 threads), 7.76 GB RAM, Python
3.12.16, `torch 2.16.0+cpu`, `ultralytics 8.4.263`, `opencv 5.0.0`, no physical
GoPro, no phone, no Windows DirectShow and **no NVIDIA GPU**.

| Check | Result |
|---|---|
| `python tests/test_units.py` | **26/26 passed**, exit 0 (adds tests 23–26: camera classification + A/B/C selection + built-in exclusion; local HTTP MJPEG / RTSP socket probing and discovery; `CameraManager` auto-selection where a fake built-in device is never opened; phone setup assets/QR/CLI flags) |
| `python main.py --self-test` | `SELF-TEST: PASS`, exit 0 |
| `python main.py --verify-weights` | `Verified 7 of 7 registered models; all weights intact`, exit 0 |
| Syntax / import audit | 242 `.py` files parsed (0 syntax errors) |
| Config audit | 76 YAML files (25 combos + 25 recorded + 25 synthetic + `config/settings.yaml`) load and validate, 0 issues |
| `python main.py --config <7 models> --dry-run --no-display` | all 7 registered detectors load, exit 0 |
| Five-model recorded CPU smoke (2 frames each) | all exit 0; TrackNetV3 tracked 2/2 frames, YOLO26n 2/2, WASB-SBDT 1/2, TrackNetV4 0/2 (smoke artifact), DEIMv2 0/2 (generic COCO); camera lines report `camera1.mp4 | type=file` |
| Synthetic calibrated stereo smoke (12 frames, YOLO26n) | exit 0; `measured=11`, `tri_ok=11/11`, `recon_conf=0.8296`, calibration `synthetic_exact` |
| `python main.py --list-cameras` (sandbox, no external camera) | exit 4; prints rules, GoPro transport status, ignored/offline device table, a scenario-specific `[CAMERA ERROR]` naming the missing GoPro/phone pair and official app links/QR guide paths; no built-in camera selected (none exists on host; selection is enforced by tests 23–26) |
| `python main.py --check-cameras` (sandbox, no external camera) | exit 4; same clear failure and `CAMERA CHECK: FAIL`; feed verification path is exercised by tests 24–25 with a local MJPEG/RTSP server and fake devices |
| Local phone-stream probe | unit test 24 starts a real local HTTP server returning `200` + `multipart/x-mixed-replace` and a local RTSP `OPTIONS` socket; `probe_phone_url` accepts them and rejects 404/wrong content type/closed port |
| Extracted release ZIP | The final `PICKLEBALL_AI_v2.2.0.zip` was extracted to a clean temporary directory and the same checks (unit 26/26, self-test, verify-weights 7/7, syntax/config audit, 7 dry-runs, phone assets/QR presence) passed from the extracted copy; all 242 first-party/vendored `.py` files are staged |
| Local documentation links | 0 broken relative links |

**Not verified (requires hardware):** physical GoPro cameras (USB Webcam mode
and DirectShow naming), physical Android/iPhone streams over Wi-Fi or USB,
simultaneous sustained two-phone streaming, Windows `pygrabber` ordered device
names, real GoPro+Phone / Phone+Phone / GoPro+GoPro live runs, and physical
NVIDIA GPU execution. Phone apps (IP Webcam, DroidCam, Iriun) are proprietary,
are **not bundled** (no APK/installer in the ZIP) and cannot be installed
silently by the PC; the user installs them manually from the official
store/download links or QR codes in `phone_setup/`.

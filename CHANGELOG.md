# Changelog — Pickleball AI

All notable changes to this project are documented here. This project follows
semantic versioning; the GitHub Releases page carries the complete ZIP asset for
each stable release.

## [v2.1.0] — 2026-12-28 — Stable release

### Added
- Automatic CPU/CUDA execution-device selection (`hardware.py`):
  - `detection.device: auto` (new default) selects `cuda:0` only when PyTorch is a
    CUDA build, `torch.cuda.is_available()` is true and a real one-element
    allocation on `cuda:0` succeeds; otherwise it selects `cpu`.
  - `detection.device: cpu` forces CPU; `detection.device: cuda` / `cuda:<N>`
    requests a GPU and falls back to CPU with a recorded reason if unavailable or
    invalid.
  - `--device auto|cpu|cuda[:N]` CLI override for one run
    (`main.py`).
  - `detection.cpu_threads` (default `0` = PyTorch default) for low-resource CPU
    tuning.
- Safe fallback on CUDA failures:
  - detector load failure on CUDA → rebuild and load on CPU (`build_detector`);
  - runtime CUDA inference error → move network to CPU, retry the same frame once
    (temporal frame windows are not advanced twice), record `device_fallback` and
    `device_reason`;
  - all device selection/fallback details are printed at startup and saved in
    `summary.json` under `execution` and in the detector record.
- `docs/DEVICE_COMPATIBILITY.md`: selection rules, runtime fallback, CPU support
  matrix, low-resource tuning, manual NVIDIA driver / CUDA PyTorch instructions
  (nothing is installed automatically), and CPU-vs-GPU benchmarking commands.
- Unit tests 21–22: simulated device selection/fallback matrix and CUDA
  inference/load-time fallback (including temporal-window reuse). Test suite is
  now **22/22**.
- `CHANGELOG.md` and updated `RELEASE_ASSETS.md`.

### Changed
- `config/settings.yaml`: `detection.device` default changed from `cpu` to
  `auto` (CPU-only machines still resolve to `cpu` with no behaviour change);
  added `detection.cpu_threads: 0`.
- `requirements.txt`: CPU-first guidance and manual optional CUDA PyTorch
  instructions; no GPU driver/package is downloaded or installed by the project.
- `README.md`, `docs/ARCHITECTURE.md`, `docs/TESTING_RESULTS.md`: document the
  device-selection feature, release verification and physical-GPU validation
  status.
- Sanitised personal absolute paths from docs, result JSON files and
  `WEIGHTS_MANIFEST.json` provenance strings; no behavior change.

### Preserved
- All existing source code, architecture, trackers, calibration, trajectory,
  dashboard, configurations, tests, fixtures and all pretrained/optional weights.
- The five required models (TrackNetV3, TrackNetV4, YOLO26n, WASB-SBDT, DEIMv2)
  and both optional baselines (YOLOv8n-ball, YOLO11n-ball) remain registered and
  SHA-256 verified. TrackNetV4's smoke-artifact label and DEIMv2's generic MS COCO
  limitation remain documented everywhere.

### Verification (v2.1.0)
- **CPU-only host (Linux sandbox, Intel Xeon 4 threads, 7.76 GB RAM, PyTorch
  2.16.0+cpu, no NVIDIA GPU):** unit tests 22/22; `--self-test` PASS;
  `--verify-weights` 7/7; dry-run load of all 7 detectors; five-model recorded CPU
  smoke all exit 0; synthetic stereo smoke exit 0 (11/11 triangulations OK);
  `--device auto` → cpu, `--device cpu` → cpu, `--device cuda` → cpu with
  `fallback=True` and exit 0.
- **Not verified:** physical NVIDIA GPU execution and CPU-vs-GPU benchmark:
  **physical NVIDIA GPU validation has not been performed.** The GPU selection and
  fallback logic is covered by simulated unit tests only. See
  `docs/DEVICE_COMPATIBILITY.md` §7 and `docs/TESTING_RESULTS.md` §8.
- Known model limitations unchanged: TrackNetV4 checkpoint is a 1-epoch smoke
  artifact (0 detections); DEIMv2 uses generic MS COCO weights (0 ball detections
  at the official threshold); MonoTrack/SynthNet have no published weights.

## [v2.0.0-final] — 2026-12-28

- Initial complete release: dual-camera 3D ball detection, tracking and
  trajectory reconstruction; five required ball-detection models + two optional
  baselines; OC-SORT, ByteTrack, UKF trackers and UKF motion filter; 25
  per-combination launchers; automatic camera discovery, reconnection and
  per-camera temporal windows; stereo/court calibration, triangulation and 3D UKF;
  live dashboard; test matrix and documentation. CPU-only execution at that
  release; complete ZIP asset attached to the GitHub Release.

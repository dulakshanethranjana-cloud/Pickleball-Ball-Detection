# Changelog — Pickleball AI

All notable changes to this project are documented here. This project follows
semantic versioning; the GitHub Releases page carries the complete ZIP asset for
each stable release.

## [v2.2.0] — 2026-12-28 — Stable release

### Added
- **Automatic three-scenario external-camera selection** (`camera/camera_detection.py`):
  - Scenario A — two GoPro cameras: Camera 1 = GoPro 1, Camera 2 = GoPro 2.
  - Scenario B — one GoPro + external phone camera: Camera 1 = GoPro,
    Camera 2 = external phone.
  - Scenario C — no GoPro, two external phone cameras: Camera 1 = external
    phone 1, Camera 2 = external phone 2.
  - Device names are classified as `gopro`, `phone`, `builtin`, `other` or
    `unknown`; `CameraSelection` records the scenario, role assignment and every
    ignored device with a reason (`laptop_webcam_excluded: true`).
  - **Strict rule:** laptop/built-in webcams are never selected or used as a
    fallback (only `gopro` and `phone` are eligible); generic USB cameras,
    OBS/virtual cameras and capture cards are also ineligible. If two valid
    external feeds are not available the pipeline does not start and the error
    names what is missing.
  - Optional `pygrabber` (Windows-only dependency) supplies ordered DirectShow
    device names; PnP names are used when it is not installed.
- **Phone camera streaming and discovery** (`camera/phone_streams.py`):
  - Direct HTTP MJPEG streams (Android IP Webcam `:8080/video`, DroidCam
    `:4747/video`) and RTSP via OpenCV `CAP_FFMPEG`; no PC client required for
    direct streams. Optional USB/Wi-Fi virtual webcam (DroidCam/Iriun Windows
    client) is recognised as a `phone` DirectShow device.
  - `discover_phone_streams()` probes configured `camera.phone.streams` and
    `camera.phone.hosts`, plus the local private /24 network on ports 8080/4747
    (bounded total timeout, parallel workers). Explicit stream failures are
    reported with a reason; automatic-scan misses are dropped silently.
  - `LiveCamera` accepts an index or URL, applies network open/read timeouts,
    verifies a first frame and reports `transport`; `CameraManager` auto-mode
    scans external cameras, selects by rules, opens both feeds, prints scenario,
    names, connection types and roles, and stores the selection in
    `summary.json` (`cameras.selection`, `cameras.sources`).
- **Connection checker and CLI**:
  - `python main.py --check-cameras` (or `check_cameras.bat`) scans, selects,
    opens and verifies both feeds; `--list-cameras` lists scan/selection.
  - `--phone-url URL` (repeatable) adds an explicit phone stream for a run.
  - Exit code 4 now means "no valid external camera pair" with scenario-specific
    guidance (built-in webcam is never used).
- **Automatic PC dependency installer** (`tools/install_dependencies.py`), called
  by `run.bat` on launch: checks and installs the platform-appropriate
  requirements (including Windows-only `pygrabber`) via pip when needed. It
  installs Python packages only — never GPU drivers and never phone apps.
- **Phone setup package** (`phone_setup/`):
  - `PHONE_CAMERA_SETUP.md` — step-by-step Android/iPhone setup, Wi-Fi/USB
    streaming, simultaneous two-phone guidance, troubleshooting, and an explicit
    statement that mobile apps cannot be installed silently by the PC.
  - `OFFICIAL_APPS.json` + `OPEN_PHONE_APP_LINKS.bat` + 7 QR code PNGs
    (IP Webcam, DroidCam Android/iOS/Windows client, Iriun Android/iOS/Windows
    client). Official store/download links only; **no APK or installer binary is
    redistributed** because those apps are proprietary — the user installs them
    from the official store/page.
  - `docs/CAMERA_SETUP.md` — camera rules, classification, configuration,
    startup flow, GoPro setup and troubleshooting.
- **Tests 23–26** in `tests/test_units.py`: classification/selection rules for
  scenarios A/B/C and built-in exclusion; local MJPEG/RTSP probing and discovery;
  `CameraManager` auto-selection with a fake built-in device that must never be
  opened; phone setup assets and CLI flag checks. Test suite is now **26/26**.
  `tools/generate_phone_qr.py` regenerates the QR images from `OFFICIAL_APPS.json`.

### Changed
- `camera/camera_manager.py`: network URL sources, auto-mode scan/selection,
  `describe_assignment()`, selection/role metadata in `source_info` and status.
- `config/settings.yaml`: new `camera.phone` block plus documented camera rules;
  `config_loader.py` validates phone stream fields/URL schemes.
- `pipeline.py`, `main.py`, `camera/__init__.py`: new camera flow messages,
  camera metadata in output, new flags and exports.
- `requirements.txt`: adds `pygrabber>=0.2; sys_platform == "win32"`.
- `run.bat`: runs `tools/install_dependencies.py` and updated camera error
  guidance.
- `README.md`, `docs/ARCHITECTURE.md`, `docs/TESTING_RESULTS.md`,
  `docs/DEVICE_COMPATIBILITY.md`, `docs/CAMERA_SETUP.md`, `LICENSES.md`: camera
  feature documentation and release verification.

### Preserved
- All existing source code, architecture, detectors, trackers, calibration,
  trajectory, dashboard, configurations, tests, fixtures and all weights; CPU
  auto-detection and safe CPU fallback from v2.1.0 unchanged.

### Verification (v2.2.0)
- **CPU-only Linux sandbox (no physical GoPro, phone, Windows DirectShow or
  NVIDIA GPU):** unit tests 26/26; `--self-test` PASS; `--verify-weights` 7/7;
  dry-run loads all 7 detectors; existing recorded/synthetic smokes unchanged;
  camera CLI behavior verified with a real local HTTP MJPEG test server/socket
  tests in unit tests; extracted-ZIP verification in `docs/TESTING_RESULTS.md`
  §9.
- **Not verified:** physical GoPro cameras, physical Android/iPhone streams over
  Wi-Fi/USB, Windows DirectShow device naming with `pygrabber`, simultaneous
  two-phone sustained streaming, and physical NVIDIA GPU execution. Phone apps
  must be installed manually by the user (no silent install; no APK bundled).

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

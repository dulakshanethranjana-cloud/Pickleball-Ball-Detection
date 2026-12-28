# Pickleball AI — Dual-Camera 3D Ball Detection, Tracking & Trajectory Reconstruction

**Stable release v2.2.0 (2026-12-28).** This release adds **automatic external
camera detection and phone-camera support** with strict selection rules —
Scenario A (two GoPro cameras), Scenario B (one GoPro + one external phone),
Scenario C (two external phone cameras) — while **never using the laptop's
built-in webcam**. Phone cameras stream over Wi-Fi (IP Webcam / DroidCam direct
MJPEG URLs) or USB/Wi-Fi virtual webcam; LAN discovery, connection status,
automatic reconnect and a connection checker (`check_cameras.bat`) are included.
Phone setup guides, official app links and QR codes are shipped in
[`phone_setup/`](phone_setup/PHONE_CAMERA_SETUP.md). It also includes the v2.1.0
automatic CPU/CUDA execution-device selection with safe CPU fallback and
preserves the complete existing project, architecture, pretrained weights and
configurations. The five required ball-detection models are TrackNetV3,
TrackNetV4, YOLO26n, WASB-SBDT and DEIMv2 (section 3); all five checkpoints are
present, SHA-256 verified and load/run on CPU. TrackNetV4's checkpoint is a
labelled smoke artifact and DEIMv2 uses generic MS COCO weights, so those two
return zero ball detections on the bundled clip (section 11). The two original
user-trained YOLO checkpoints are kept as optional baselines. See
[`RESOURCE_INVENTORY.md`](RESOURCE_INVENTORY.md) section 2A for the re-audit and
section 2B for the TrackNetV4 missing-weight report.

A complete Windows application (one-click launchers; the Python pipeline also runs
on Linux) that runs **two cameras**, detects the pickleball with the five required
ball-detection models, tracks it per camera, triangulates a 3D trajectory in world
metres, forecasts the near future, and shows everything on a live dashboard — with
a single double-click. It runs on CPU-only machines and automatically uses an
NVIDIA CUDA GPU when a working one is available; a GPU is never required.

| | |
|---|---|
| One-click launcher | [`run.bat`](run.bat), camera checker [`check_cameras.bat`](check_cameras.bat) |
| Per-combination launchers | `tests/<Model>_<Tracker>.bat` (25 files: 21 available, 4 unavailable) |
| Entry point | [`main.py`](main.py) — `python main.py --help` |
| Config | [`config/settings.yaml`](config/settings.yaml), [`config/combos/`](config/combos) (25 combinations) |
| Docs | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/CAMERA_SETUP.md`](docs/CAMERA_SETUP.md), [`phone_setup/PHONE_CAMERA_SETUP.md`](phone_setup/PHONE_CAMERA_SETUP.md), [`docs/DEVICE_COMPATIBILITY.md`](docs/DEVICE_COMPATIBILITY.md), [`docs/PERFORMANCE_REPORT.md`](docs/PERFORMANCE_REPORT.md), [`docs/TESTING_RESULTS.md`](docs/TESTING_RESULTS.md), [`docs/MONOTRACK_SYNTHNET_INVESTIGATION.md`](docs/MONOTRACK_SYNTHNET_INVESTIGATION.md) |
| Licences | [`LICENSES.md`](LICENSES.md), [`models/ball_detection/WEIGHTS_MANIFEST.json`](models/ball_detection/WEIGHTS_MANIFEST.json) |
| Release | [`CHANGELOG.md`](CHANGELOG.md), [`RELEASE_ASSETS.md`](RELEASE_ASSETS.md) — stable v2.2.0 complete ZIP |
| Resource audit | [`RESOURCE_INVENTORY.md`](RESOURCE_INVENTORY.md) — section 2A lists the five required models |

---

## 1. Quick start

Requirements: Windows 10/11 (64-bit), Python 3.10+ (verified on Python 3.12.16
and 3.13.3), and **two valid external cameras**: two GoPro cameras, or one GoPro
+ one external phone camera, or two external phone cameras. **The laptop's
built-in webcam is never used, never selected and never a fallback.** See
[`docs/CAMERA_SETUP.md`](docs/CAMERA_SETUP.md) and the phone setup guide with
official app links + QR codes in
[`phone_setup/PHONE_CAMERA_SETUP.md`](phone_setup/PHONE_CAMERA_SETUP.md).
No GPU is required; the build/target machines are Intel i5-class CPUs with
8 GB RAM and no NVIDIA GPU. An NVIDIA CUDA GPU is optional and selected
automatically when usable. `requirements.txt` covers every model except DEIMv2,
which additionally needs [`requirements-extras.txt`](requirements-extras.txt)
(`torchvision`, `safetensors`, `huggingface_hub`, `faster_coco_eval`,
`tensorboard`) — its launcher installs it automatically on first use. No GPU
driver or GPU package is ever installed automatically. PC-side Python
dependencies (including the optional Windows `pygrabber` name helper) are
installed automatically on first launch by `run.bat` /
`tools/install_dependencies.py`.

1. Connect cameras according to the rules above (GoPro in USB Webcam mode, or
   start the phone camera app; see `phone_setup/PHONE_CAMERA_SETUP.md`).
   Optionally double-click **`check_cameras.bat`** to scan and verify both feeds.
2. Double-click **`run.bat`**. It performs the whole flow automatically:
   1. checks Python (≥ 3.10) and installs `requirements.txt` if a package is missing;
   2. verifies the SHA-256 of every registered weight file that exists (`--verify-weights`);
   3. scans DirectShow devices and discovers phone streams, applies the strict
      rules (A GoPro+GoPro / B GoPro+Phone / C Phone+Phone), excludes laptop
      built-in webcams permanently, and prints camera names, connection types
      and roles;
   4. opens both selected streams and verifies a first frame from each; the AI
      pipeline starts only when two valid external feeds are available;
   5. loads the selected detection model — **default `yolo26n` + `ocsort`**, the
      best verified combination on the bundled recorded clip
      (`docs/PERFORMANCE_REPORT.md` §7.5);
   6. initialises one tracker per camera and the calibration/3D stage;
   7. runs detect → track → triangulate → 3D filter → forecast → dashboard;
   8. saves results at the end (when `output.save_results: true`);
   9. prints a done / camera / tracker message and waits for a key.

   Extra arguments are passed through, e.g.
   `run.bat --config config\combos\TrackNetV3_OCSORT.yaml --no-display`.
3. Press **q** in the dashboard window to stop early (results are still saved).

### Manual installation (without run.bat)

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
:: CPU-only PyTorch (default; works on every machine)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
:: only if you use DEIMv2
python -m pip install -r requirements-extras.txt
python main.py --self-test
python main.py --config config\combos\YOLO26n_OCSORT.yaml
```

On Linux/macOS the same `pip install` commands work (with `source venv/bin/activate`
and forward slashes). For optional NVIDIA GPU acceleration, install a compatible
NVIDIA driver yourself, then install a CUDA-enabled PyTorch wheel matching that
driver from <https://pytorch.org/get-started/locally/> (for example
`pip install torch --index-url https://download.pytorch.org/whl/cu124`); do not
install GPU drivers or extra GPU-only packages automatically. `detection.device:
auto` will then select the GPU, and fall back to CPU if anything fails.

Useful commands:

```bat
python main.py --list-cameras          :: scan GoPro/phone cameras + selection rules (no feed open)
python main.py --check-cameras         :: connection checker: scan, select, verify both feeds
python main.py --check-cameras --phone-url http://192.168.1.50:8080/video  :: test one phone URL
python main.py --list-models           :: the seven registered detection models (5 required + 2 baselines)
python main.py --verify-weights        :: check SHA-256 of every checkpoint that exists
python main.py --list-combos           :: the 25 test combinations + availability (incl. missing weights)
python main.py --self-test             :: config / weights / trackers / deps / execution-device checks
python main.py --config config\combos\WASB_SBDT_UKF.yaml --dry-run   :: load model+tracker only
python main.py --config tests\configs\recorded_YOLO26n_OCSORT.yaml --no-display --max-frames 200
python main.py --device cpu            :: override detection.device for one run (auto | cpu | cuda[:N])
```

**CPU / GPU:** `detection.device: auto` uses an NVIDIA CUDA GPU when PyTorch
reports a usable one (a real one-element `cuda:0` allocation must succeed),
otherwise CPU; a GPU is never required, and an unavailable CUDA request, a CUDA
load failure or a runtime CUDA error falls back to CPU safely and is recorded in
`summary.json`. The selected device is printed at startup and saved in
`summary.json`; details in [`docs/DEVICE_COMPATIBILITY.md`](docs/DEVICE_COMPATIBILITY.md).
**Physical NVIDIA GPU validation has not yet been performed** in this release
(no NVIDIA GPU was available on the verification host); the GPU selection and
fallback paths are covered by simulated-hardware unit tests only.

Default `config/settings.yaml` uses `camera.mode: auto`, `calibration.mode: file`
(`config/stereo_calibration.json` — not shipped; until you supply one the app
warns and runs **2D tracking only**, never claiming 3D). To run without
physical cameras, set `camera.mode: files` with `camera.files.camera1` /
`camera.files.camera2` (recorded video; see `tests/configs/recorded_*.yaml`).

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 2 | Configuration error |
| 3 | Dependency or weight problem (missing package, SHA mismatch) |
| 4 | Two working cameras were not found / camera open failure |
| 5 | Selected tracking method unavailable (MonoTrack, SynthNet) |
| 6 | Runtime error |

---

## 2. Cameras — strict external-camera rules (GoPro / phone; built-in webcam forbidden)

The system automatically detects external cameras and selects them by exact rules:

| Scenario | Available | Camera 1 | Camera 2 |
|---|---|---|---|
| **A** | Two GoPro cameras | GoPro 1 | GoPro 2 |
| **B** | Only one GoPro | GoPro | External phone camera |
| **C** | No GoPro | External phone camera 1 | External phone camera 2 |

**The laptop's built-in webcam is NEVER used** — it is not selected, not a
fallback and not offered as a choice. Only GoPro cameras and external phone
cameras are eligible; generic USB webcams/OBS/capture cards are ignored too.
Every scan lists ignored devices and the reason (`laptop built-in webcam -
NEVER used or considered`). If two valid external cameras cannot be found, the
app exits with code 4 and a clear error explaining what is missing; the AI
pipeline does not start.

* **Auto mode** (`camera.mode: auto`, default): `camera/camera_detection.py`
  probes DirectShow indexes 0..`probe_max_index` (ordered friendly names via
  optional Windows `pygrabber`, falling back to PnP names) and
  `camera/phone_streams.py` discovers phone streams on the local private /24
  network on ports **8080** (Android IP Webcam `http://<ip>:8080/video`) and
  **4747** (DroidCam `http://<ip>:4747/video`), plus configured
  `camera.phone.hosts` / `camera.phone.streams`. Devices are classified
  `gopro` / `phone` / `builtin` / `other`; only `gopro` and `phone` are
  eligible. Both selected feeds are opened and a first frame is verified from
  each; scenario, camera names, connection types and assigned roles are printed
  at startup and saved under `cameras.selection` in `summary.json`.
* **Explicit mode**: `camera.mode: explicit` with `camera.explicit.camera1/2`
  (advanced override; a configured built-in name is refused).
* **Files mode**: `camera.mode: files` reads one or two video files in lockstep
  (single file → monocular 2D run; used by recorded/synthetic tests).
* **GoPro**: a Hero 9 (or later) over USB does **not** stream by default. Put
  it into **USB Webcam mode** (GoPro Quik / Open GoPro → Webcam); Windows then
  shows it as a UVC device (usually “GoPro Webcam”), classified `gopro`. An HDMI
  capture dongle works if its name contains GoPro/Hero. `go_pro_transport_status()`
  reports the optional SDK paths (`open_gopro`, `gopro-wifi`): they are **not
  installed** and not required for USB Webcam mode. **No physical GoPro was
  available on the verification host — GoPro classification/selection is
  unit-tested, but real GoPro streaming was not tested.**
* **External phone cameras**: two supported paths — (1) direct Wi-Fi MJPEG URL:
  Android **IP Webcam** (`:8080/video`) or Android/iPhone **DroidCam**
  (`:4747/video`), no PC app required; (2) USB/Wi-Fi virtual webcam via the
  official **DroidCam Windows client** or **Iriun Webcam** driver (DirectShow
  names `DroidCam Source ...` / `Iriun Webcam`, classified `phone`).
  Phone apps must be installed by the user from the official store links/QR
  codes in [`phone_setup/`](phone_setup/PHONE_CAMERA_SETUP.md); Android/iOS
  cannot be silently installed and **no APK or vendor installer is bundled**
  (proprietary third-party apps). Automatic LAN discovery, connection status,
  simultaneous two-phone streaming and per-camera automatic reconnect are
  implemented; phone hardware and vendor clients were not available here and
  must be validated with `check_cameras.bat` on your PC.
* **Connection checker**: `check_cameras.bat` / `python main.py --check-cameras`
  prints every device/stream with kind, connection type, status and name, marks
  built-in webcams `EXCLUDED`, shows the selected scenario/roles, opens both
  selected feeds and verifies a frame from each (exit 0 = ready, exit 4 = fail).
  `--list-cameras` performs the scan without opening feeds; `--phone-url URL`
  probes one explicit stream. Troubleshooting: [`docs/CAMERA_SETUP.md`](docs/CAMERA_SETUP.md)
  and [`phone_setup/PHONE_CAMERA_SETUP.md`](phone_setup/PHONE_CAMERA_SETUP.md).
* **Synchronisation** (`camera/camera_sync.py`): both camera threads push
  frames with a host receive timestamp; frames are paired FIFO when
  `|t1 − t2| ≤ sync.tolerance_ms` (default 50 ms); unmatched frames are
  dropped and counted per camera. Each capture thread keeps only the newest 3
  frames, so a detector slower than the camera never builds an unbounded
  backlog (`dropped_stale` in `summary.json`). Live stats: paired count, unmatched per
  camera, max/mean delta, sync ratio — in the dashboard and `summary.json`.
  **Limits:** USB cameras expose no hardware trigger or frame counter to
  OpenCV; a ball at ~30 m/s moves ~30 cm in 10 ms, so 3D accuracy is limited by
  host timestamp jitter. Hardware sync is not available through this interface.

---

## 3. Detection models — the five required, plus two optional baselines

The five required ball-detection models are registered by their real names and
integrated through one shared detector contract (`detection/detector_base.py`,
`detection/nn_base.py`). Official architectures are **vendored verbatim** under
`models/ball_detection/<Model>/third_party/` and imported at run time — no
re-implementation, no weight conversion, no renamed weights. Every checkpoint
that exists is SHA-256 verified before every run. One shared detector instance
serves both cameras; temporal models keep **one frame window per camera**, so
neither view loses its motion history and no frames from two views are ever
stacked together.

| # | Model | Registry id | Checkpoint(s) | Output | Parameters | Trained on | Licence | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | **TrackNetV3** (official qaz812345) | `tracknetv3` | `models/ball_detection/TrackNetV3/checkpoints/best.pt` | heatmap 8×288×512 | 11,341,000 | pickleball fine-tune (init: official badminton ckpt, Tesla T4, 5 epochs, val_loss 5.90e-05) | MIT | **Available** |
| 2 | **TrackNetV4** (official TensorFlow repo) | `tracknetv4` | `models/ball_detection/TrackNetV4/checkpoints/best.pt` — **this project's own 1-epoch smoke artifact**; the official repo publishes none | heatmap 3×288×512 (PyTorch port) | 11,334,149 | nothing usable (scratch, 1 epoch, 8 samples, CPU) | MIT (code only) | **Available but NOT functional as a detector** — loads strictly, runs, measures 0 detections; labelled `SMOKE ARTIFACT` everywhere |
| 3 | **YOLO26n** | `yolo26n` | `models/ball_detection/YOLO26n/checkpoints/best.pt` (fine-tune, class `item`); `pretrained/yolo26n.pt` (COCO 80-class) | bbox | 2,504,190 / 2,572,280 | pickleball fine-tune / MS COCO | AGPL-3.0 | **Available** |
| 4 | **WASB-SBDT** (official nttcom HRNet) | `wasb_sbdt` | `models/ball_detection/WASB_SBDT/pretrained/wasb_<sport>_best.pth.tar` × 5 sports | heatmap 3×288×512 | 1,481,427 | badminton / basketball / soccer / tennis / volleyball — **not pickleball** | MIT | **Available** (default: badminton) |
| 5 | **DEIMv2** (official Intellindust engine) | `deimv2` | `models/ball_detection/DEIMv2/pretrained/DEIMv2_HGNetv2_ATTO_COCO/model.safetensors` | bbox | 508,985 | MS COCO, ball hypothesis = class 32 `sports ball` — **not pickleball** | **custom non-commercial** | **Available** (needs `requirements-extras.txt`) — but returns **zero detections** on the recorded clip (§11) |

Optional baselines kept because they are useful, not as the primary models:

| | Baseline 1 | Baseline 2 |
|---|---|---|
| Checkpoint file | `models/ball_detection/best.zip` | `models/ball_detection/pickleball_ball_best.pt` |
| Display name | **YOLOv8n-ball** | **YOLO11n-ball** |
| Registry id | `yolov8n_ball` | `yolo11n_ball` |
| Architecture | Ultralytics YOLOv8n DetectionModel, nc=1 (`ball`) | Ultralytics YOLO11n DetectionModel, nc=1 (`ball`) |
| Parameters | 3,138,003 | 2,604,883 |
| SHA-256 | `95aa463c…b45c0d` | `b4c75562…8c6326` |

Notes that matter in practice:

* **Heatmap models localise a centre, not a box.** For TrackNetV3/V4 and WASB-SBDT
  the bounding box handed to the trackers is *synthesised* as
  `heatmap_box_frac` (default 0.01) × frame width — 12.8 px at 1280 width, which
  matches the median measured ball box of the pickleball-trained YOLOv8n
  baseline (12.82 × 12.37 px). `--list-models` and `info()["box_source"]` report
  this explicitly.
* **TrackNetV3** input contract is the official `dataset.py` one (bg_mode=concat,
  seq_len=8): 9 RGB frames of 512×288 — median background + `f(t-7)…f(t)` —
  concatenated to (1, 27, 288, 512) in [0, 1]; sigmoid is applied internally and
  the **last** heatmap slot is the current frame. The median background is either
  supplied per video (`set_background`, applies to both cameras) or built from a
  **per-camera** running median of the frames seen so far, exactly like the
  official `predict.py` does per video.
* **TrackNetV4 has no published weights, and the checkpoint that ships is a smoke
  artifact.** The official repository (`docs/RESULT.md` contains literal
  `[Download](#)` placeholders) ships none. An exhaustive search of every project
  directory, archive and previous workspace found TrackNetV4 weights only under
  `_build/kaggle_work/`, produced by this project's own `training/train.py`
  (1 epoch, 8 samples, CPU, 2026-12-26). The best of those is copied
  byte-identical to `models/ball_detection/TrackNetV4/checkpoints/best.pt`
  (136,146,169 B, sha256 `db0cd667…07a1`) with its `.provenance.json`, and loads
  into the faithful PyTorch port
  (`models/ball_detection/TrackNetV4/model/architecture.py`, layer-for-layer
  translation of the official TF `TrackNetV4.py` incl. the motion prompt layer,
  power normalisation and TypeA/TypeB fusion) with `strict=True`. **It runs but
  cannot localise a ball**: its heatmap is measured to be input-independent
  (mean ≈ 0.489 ± 0.003, max pairwise deviation 0.0066 across real/black/white/
  noise inputs, peak 0.4946 < the 0.5 threshold), so the 387-frame recorded run
  returns 0 detections. The label is printed by `--list-models`,
  `--verify-weights`, the pipeline's `[init] LIMITATION (…)` line and `info()`.
  A functional TrackNetV4 needs a fine-tune on annotated pickleball data (GPU,
  explicit approval); supply it through `detection.models.tracknetv4.checkpoint`.
* **TrackNetV4 is a port, not the official TF model** — it is labelled as such in
  `models/ball_detection/TrackNetV4/configs/model_card.yaml`.
* **YOLO26n's fine-tuned checkpoint uses the class name `item`**, not `ball`, so the
  adapter accepts every class (`classes: []`) instead of filtering on a name that
  the checkpoint does not have.
* **WASB-SBDT default is the badminton weights** because that was the only sport
  checkpoint producing detections on the recorded pickleball clip during testing;
  select another sport with `detection.models.wasb_sbdt.checkpoint`.
* **DEIMv2's zero detections are a checkpoint limit, not an adapter bug.** Every
  adapter step was audited against the official notebook and engine and is
  faithful (0-based label 32 = `sports ball`, xyxy boxes, exact squash resize,
  `/255` only, correct `orig_target_sizes`). The engine runs all 387 frames at
  ~99 ms and detects `person` up to 0.81, but `sports ball` peaks at **0.0922**
  (0.1177 with 2×2 magnified tiles) against the official 0.4 threshold: a
  pickleball is ~3 px after the squash to the fixed 320×320 input, and the
  published anchors are locked to that size (a 640×640 rebuild fails with
  `size mismatch for decoder.anchors: [1,500,4] vs [1,2000,4]`). The threshold
  was **not** lowered — that would only add false positives. See section 11.
* **DEIMv2 needs extra packages** (`torchvision`, `safetensors`, `huggingface_hub`,
  `faster_coco_eval`, `tensorboard`) — see [`requirements-extras.txt`](requirements-extras.txt).
  `tensorboard` is not this project's dependency: the vendored official engine imports
  `torch.utils.tensorboard` at module level (`engine/core/_config.py:12`), and torch does
  not declare the package. Its licence is **non-commercial**; see [`LICENSES.md`](LICENSES.md).
* `best.zip` (baseline 1) is a PyTorch zip-serialised checkpoint, not an archive; it
  is copied unmodified to a temporary `*.pt` file for loading and the copy is removed.

Full hashes, provenance and per-model facts: `models/ball_detection/WEIGHTS_MANIFEST.json`,
the per-model `configs/model_card.yaml`, and `RESOURCE_INVENTORY.md` (section 2A).

---

## 4. Tracking methods and their real status

| Method | Kind | Status | Notes |
|---|---|---|---|
| **A. Physics UKF** (`ukf`) | tracker | **Available** | UKF tracker for detections, chi-square gating, coasting with covariance inflation. Also used as 3D estimator (`trajectory/trajectory_3d.py`) and as optional motion filter. |
| **B. OC-SORT (ball-tuned)** (`ocsort`) | tracker | **Available** | Observation-centric SORT: OCM, ORU, OCR. Clean-room implementation from the CVPR 2023 paper (MIT). |
| **C. ByteTrack** (`bytetrack`) | tracker | **Available** | Two-stage high/low confidence association with lost-track buffer. Clean-room implementation from the ECCV 2022 paper (Apache-2.0). |
| **D. MonoTrack** (`monotrack`) | trajectory module | **UNAVAILABLE** | No pretrained checkpoints are published; badminton research pipeline needing MMDet/MMPose + HitNet training. Adapter reports exact reason; exit code 5. |
| **E. SynthNet** (`synthnet`) | trajectory module | **UNAVAILABLE** | No pretrained weights published; tennis-specific GRU + FC 3D networks trained on synthetic data. Adapter reports exact reason; exit code 5. |
| UKF motion filter (`motion_filter: ukf`) | motion component | **Available** | 4-state UKF smoothing the 2D track; pairs with any tracker (config `*_OCSORT_UKFMOTION`). Triangulated points from filtered 2D inputs are labelled *estimated*, not *measured*. |

Details and evidence: `docs/MONOTRACK_SYNTHNET_INVESTIGATION.md`.
MonoTrack/SynthNet are intentionally not forced into the tracker interface —
they are different kinds of pipelines and are exposed through availability
adapters. No placeholders, no invented weights.

---

## 5. Test configurations (one `.bat` per valid combination)

Each `.bat` activates the project venv if present, checks dependencies (DEIMv2
launchers also check `requirements-extras.txt`), loads the named model,
initialises the named tracker, runs the shared pipeline on both cameras, shows
the live dashboard and saves results to its own session folder
(`output.session_name`). Every combination also has a recorded-footage and a
synthetic-stereo test profile under `tests/configs/`.

**The five required models (13 combinations)**

| # | Configuration | Config file | Launcher (`.bat` in `tests/`) | Status |
|---|---|---|---|---|
| 13 | TrackNetV3 + OC-SORT | `config/combos/TrackNetV3_OCSORT.yaml` | `TrackNetV3_OCSORT.bat` | Available |
| 14 | TrackNetV3 + ByteTrack | `config/combos/TrackNetV3_BYTETRACK.yaml` | `TrackNetV3_BYTETRACK.bat` | Available |
| 15 | TrackNetV3 + UKF | `config/combos/TrackNetV3_UKF.yaml` | `TrackNetV3_UKF.bat` | Available |
| 16 | TrackNetV4 + OC-SORT | `config/combos/TrackNetV4_OCSORT.yaml` | `TrackNetV4_OCSORT.bat` | Runs (exit 0) but **detects nothing** — the shipped checkpoint is this project's SMOKE ARTIFACT (§11) |
| 17 | YOLO26n + OC-SORT | `config/combos/YOLO26n_OCSORT.yaml` | `YOLO26n_OCSORT.bat` | Available |
| 18 | YOLO26n + ByteTrack | `config/combos/YOLO26n_BYTETRACK.yaml` | `YOLO26n_BYTETRACK.bat` | Available |
| 19 | YOLO26n + UKF | `config/combos/YOLO26n_UKF.yaml` | `YOLO26n_UKF.bat` | Available |
| 20 | WASB-SBDT + OC-SORT | `config/combos/WASB_SBDT_OCSORT.yaml` | `WASB_SBDT_OCSORT.bat` | Available |
| 21 | WASB-SBDT + ByteTrack | `config/combos/WASB_SBDT_BYTETRACK.yaml` | `WASB_SBDT_BYTETRACK.bat` | Available |
| 22 | WASB-SBDT + UKF | `config/combos/WASB_SBDT_UKF.yaml` | `WASB_SBDT_UKF.bat` | Available |
| 23 | DEIMv2 + OC-SORT | `config/combos/DEIMv2_OCSORT.yaml` | `DEIMv2_OCSORT.bat` | Runs (exit 0), **zero ball detections** on this footage — generic COCO checkpoint (§11); non-commercial licence |
| 24 | DEIMv2 + ByteTrack | `config/combos/DEIMv2_BYTETRACK.yaml` | `DEIMv2_BYTETRACK.bat` | Runs (exit 0), **zero ball detections** on this footage — generic COCO checkpoint (§11); non-commercial licence |
| 25 | DEIMv2 + UKF | `config/combos/DEIMv2_UKF.yaml` | `DEIMv2_UKF.bat` | Runs (exit 0), **zero ball detections** on this footage — generic COCO checkpoint (§11); non-commercial licence |

**Optional baselines — the two original checkpoints (12 combinations)**

| # | Configuration | Config file | Launcher (`.bat` in `tests/`) | Status |
|---|---|---|---|---|
| 1 | YOLOv8n-ball + OC-SORT | `config/combos/YOLOv8n_ball_OCSORT.yaml` | `YOLOv8n_ball_OCSORT.bat` | Available |
| 2 | YOLOv8n-ball + ByteTrack | `config/combos/YOLOv8n_ball_BYTETRACK.yaml` | `YOLOv8n_ball_BYTETRACK.bat` | Available |
| 3 | YOLOv8n-ball + UKF | `config/combos/YOLOv8n_ball_UKF.yaml` | `YOLOv8n_ball_UKF.bat` | Available |
| 4 | YOLOv8n-ball + OC-SORT + UKF motion filter | `config/combos/YOLOv8n_ball_OCSORT_UKFMOTION.yaml` | `YOLOv8n_ball_OCSORT_UKFMOTION.bat` | Available |
| 5 | YOLOv8n-ball + MonoTrack | `config/combos/YOLOv8n_ball_MONOTRACK.yaml` | `YOLOv8n_ball_MONOTRACK.bat` | Unavailable (adapter explains) |
| 6 | YOLOv8n-ball + SynthNet | `config/combos/YOLOv8n_ball_SYNTHNET.yaml` | `YOLOv8n_ball_SYNTHNET.bat` | Unavailable (adapter explains) |
| 7 | YOLO11n-ball + OC-SORT | `config/combos/YOLO11n_ball_OCSORT.yaml` | `YOLO11n_ball_OCSORT.bat` | Available |
| 8 | YOLO11n-ball + ByteTrack | `config/combos/YOLO11n_ball_BYTETRACK.yaml` | `YOLO11n_ball_BYTETRACK.bat` | Available |
| 9 | YOLO11n-ball + UKF | `config/combos/YOLO11n_ball_UKF.yaml` | `YOLO11n_ball_UKF.bat` | Available |
| 10 | YOLO11n-ball + OC-SORT + UKF motion filter | `config/combos/YOLO11n_ball_OCSORT_UKFMOTION.yaml` | `YOLO11n_ball_OCSORT_UKFMOTION.bat` | Available |
| 11 | YOLO11n-ball + MonoTrack | `config/combos/YOLO11n_ball_MONOTRACK.yaml` | `YOLO11n_ball_MONOTRACK.bat` | Unavailable (adapter explains) |
| 12 | YOLO11n-ball + SynthNet | `config/combos/YOLO11n_ball_SYNTHNET.yaml` | `YOLO11n_ball_SYNTHNET.bat` | Unavailable (adapter explains) |

The four MonoTrack / SynthNet launchers still run the real launcher; they stop after the
tracker availability check with a clear message (exit code 5). The TrackNetV4 launcher
runs end to end (exit 0) and prints `[init] LIMITATION (TrackNetV4)` — its checkpoint is
this project's smoke artifact, so it detects nothing (§11). The three DEIMv2 launchers
also run end to end and print their zero-detection limitation.

---

## 6. Calibration and 3D reconstruction

World frame: origin at court centre on the floor, +X across the court (6.096 m),
+Y along the court (13.4112 m), +Z up; kitchen ±2.1336 m; net 0.8636 m centre /
0.9144 m posts; ball radius 0.037 m.

| `calibration.mode` | What it does |
|---|---|
| `none` | 2D tracking only. |
| `file` | Loads `calibration.file` (a `StereoCalibration` JSON: intrinsics + poses of both cameras). Produced by the chessboard routines (`calibration/stereo_calibration.py: calibrate_stereo`, `calibration/camera_calibration.py: calibrate_intrinsics`) or by `tools/make_synthetic_stereo.py`. |
| `court_homography` | Locates the 4 outer court corners in each image (configured pixels or classical white-line detection) → planar-homography pose. Intrinsics are **assumed** from `calibration.cameras.*.hfov_deg`, which limits 3D accuracy — every report says so. |

Triangulation: DLT with undistortion; gates on reprojection error (8 px),
epipolar error (6 px), depth (0.3–45 m) and height. 3D estimation: 6-state UKF
`[x,y,z,vx,vy,vz]` with gravity (+ optional drag), chi-square gating, coasting
up to 0.5 s that is dropped when the state reaches the floor, plus a short
ballistic forecast (`predict_ballistic`, with drag and bounces).

**Measured vs estimated vs predicted** are kept strictly separate in data and
on screen:

| Label | Colour | Meaning |
|---|---|---|
| `measured` / `triangulation` | cyan | raw triangulated pair from both cameras (carries reprojection error, sync delta) |
| `estimated` / `ukf_filtered` | amber | UKF-smoothed 3D state |
| `estimated` / `triangulation_ukf2d` | amber | triangulated from UKF-filtered 2D positions (motion filter active) |
| `predicted` / `ukf_coasted` | amber dashed | UKF prior during detection gaps (not measured) |
| `predicted` / `physics_forecast` | magenta dashed | future ballistic path with bounces |

**Do not claim accurate 3D without a real calibration.** The synthetic stereo
test fixture uses an exact generated calibration; no physical stereo
calibration has been performed or validated on this machine.

---

## 7. Live dashboard

Rendered with OpenCV on a 1600×900 canvas (no extra UI toolkit):

* annotated Camera 1 and Camera 2 feeds: boxes (solid = tracked, dashed =
  coasted), centre, track ID, state, score/confidence, direction arrow,
  measured / estimated trails, predicted 2D path;
* 3D trajectory panel (world frame, metres): measured points, estimated
  history, predicted path, current X/Y/Z, confidences;
* top-down court view (measured / estimated positions, predicted path);
* metrics/status panel: FPS, frame/detect/track/3D milliseconds, CPU %,
  RAM MB, detections, sync paired/unmatched/delta, calibration status chip;
* legend / sync / messages panel with the last estimator message and
  calibration warnings.

---

## 8. Outputs

```
results/
  tracking_data/<session>_<ts>/frames.jsonl         one JSON record per frame pair
  test_results/<session>_<ts>/summary.json          full run summary + performance
  test_results/<session>_<ts>/dashboard_final.png   final dashboard frame
  test_results/comparison/                          automated matrix reports (all combos)
    comparison.md, comparison_synthetic.csv, comparison_recorded.csv,
    synthetic_<combo>.json, recorded_<combo>.json
  test_results/comparison_five_models/               five-model + baseline comparison on the recorded clip
    comparison.md, comparison_recorded.csv, recorded_<combo>.json
  recorded_videos/<session>_<ts>.mp4                optional (output.save_dashboard_video)
```

Every combination writes results separately under its own `session_name`.

---

## 9. Tests and evidence

```bat
tests\run_unit_tests.bat        :: pure-Python unit tests (python tests\test_units.py)
tests\run_test_matrix.bat       :: every combo x both fixtures -> results\test_results\comparison\
                                  (options: --suite synthetic|recorded|all, --combos A,B,C, --out-dir DIR)
```

| Suite | Fixture | What can legitimately be concluded |
|---|---|---|
| Unit tests | none (synthetic data in code) | **26 of 26 passed** (2026-12-28). Components behave as specified: config, sync pairing, camera reconnection, external camera classification + all three selection scenarios + built-in webcam never selected, phone URL probing/discovery, camera manager selection, phone setup assets/CLI, trackers, UKF, triangulation, calibration geometry, 3D labelling, dashboard render, the five required models' registration/ports/geometry (heatmap threshold + synthesised box, WASB affine inverse, DEIMv2 ball-class selection, TrackNetV4 checkpoint labelling), empty class filter, automatic CPU/CUDA device selection and runtime CUDA-error fallback to CPU |
| Synthetic stereo | `tests/fixtures/synthetic_dual/` — calibrated dual-camera clip with exact generated ground truth | detection recall vs GT projection, tracking coverage, raw triangulation / UKF 3D error, prediction error, FPS / CPU / RAM. **Synthetic validation, not real-world accuracy.** |
| Recorded monocular | `tests/fixtures/recorded/demo.mp4` — real public footage, 1 camera, **no labels** | detector runs on real footage, tracking continuity / ID switches, 2D smoothness, speed, per-model FPS / CPU / RAM. Descriptive only — **not** accuracy against manual ground truth. |
| Five-model comparison | the recorded clip, identical for every model | **15 runs, all exit 0** (five required models × their available trackers + both baselines), written to `results/test_results/comparison_five_models/`. Apples-to-apples detection volume, tracking continuity, FPS, CPU %, RSS, and the measured basis for the shipped default (**YOLO26n + OC-SORT**, `docs/PERFORMANCE_REPORT.md` §7.5). **No ground truth exists for this clip**, so detection *quality* can only be compared through consistency, score distributions and tracking continuity — never as accuracy. Two of the five required models (`tracknetv4`, `deimv2`) return zero detections and their rows are smoke tests. |
| Live cameras | host DirectShow devices | enumeration only on this machine; **no physical GoPro camera, phone, USB/Wi-Fi camera or vendor virtual-camera client was available on the verification host.** Selection rules, classification, phone URL probing (local MJPEG test server), built-in exclusion and reconnection are unit-tested; use `check_cameras.bat` on your PC for physical hardware validation. |

**v2.2.0 release verification (2026-12-28, CPU-only Linux sandbox, no camera
hardware):** 26/26 unit tests passed (includes camera classification, scenarios
A/B/C, built-in webcam never selected, phone MJPEG/RTSP probing against a local
test server, LAN discovery with mocked hosts, camera-manager selection and phone
setup assets); `--self-test` PASS; `--verify-weights` 7/7; CLI `--list-cameras`
and `--check-cameras` report a clear "no GoPro / phone camera found" error on
this camera-less host and exit 4; recorded/synthetic pipeline smoke tests still
pass unchanged. **Physical GoPro, phone, USB/Wi-Fi and Windows DirectShow
hardware were not available, so live camera hardware operation was not
validated here** — see `docs/TESTING_RESULTS.md` §9 and `docs/CAMERA_SETUP.md` §9.

**v2.1.0 release verification (2026-12-28, CPU-only Linux sandbox: Intel Xeon
4 threads, 7.76 GB RAM, PyTorch 2.16.0+cpu, no NVIDIA GPU):** 22/22 unit tests
passed; `--self-test` PASS; `--verify-weights` 7/7 OK; dry-run load of all 7
models exit 0; five-model recorded smoke (5 frames each, `device=cpu`) all exit 0
(TrackNetV3 1.84 fps, TrackNetV4 1.90, YOLO26n 41.26, WASB-SBDT 3.50, DEIMv2
45.88); synthetic calibrated stereo smoke (12 frames) exit 0 with 11/11
triangulations OK; `--device auto` → cpu, `--device cpu` → cpu, `--device cuda`
on this CPU-only host → cpu with `fallback=True` and exit 0. **No physical NVIDIA
GPU was available, so GPU execution itself was not validated** — only simulated
selection/fallback logic was tested. See `docs/TESTING_RESULTS.md` for what is
verified, what is recorded-video-only, and what requires physical hardware;
`docs/PERFORMANCE_REPORT.md` for measured numbers, the model comparison and the
recommendation; `docs/ARCHITECTURE.md` for the design.

---

## 10. Configuration (central: `config/settings.yaml`)

| Section | Key settings |
|---|---|
| `detection` | `model` (the five required: `tracknetv3` / `tracknetv4` / `yolo26n` / `wasb_sbdt` / `deimv2`; optional baselines `yolov8n_ball` / `yolo11n_ball`), `imgsz` (Ultralytics adapters only), `conf_threshold`, `iou_threshold`, `max_detections`, `device` (`auto` default; `cpu`; `cuda[:N]` — auto falls back to CPU), `cpu_threads` (optional PyTorch CPU threads), `classes` (`[]` = accept every class), and the per-model `models.<id>` block (checkpoint, `threshold`, `heatmap_box_frac`, `threads`, `conf_threshold`, `model_type`) |
| `tracking` | `method` (`ocsort` / `bytetrack` / `ukf` / `monotrack` / `synthnet`), `motion_filter` (`none` / `ukf`), per-method parameter blocks |
| `camera` | `mode` (`auto` / `explicit` / `files`), `auto` (width/height/fps/backend/probe_max_index), `phone` (auto_discover, scan_subnet, hosts, ports, streams, timeouts, network.open_timeout_s), `reconnect`, `explicit` indexes/URLs, `files` and timestamp offsets. Auto rule: A GoPro+GoPro, B GoPro+Phone, C Phone+Phone; built-in webcam never used |
| `sync` | `tolerance_ms`, `buffer_size` |
| `calibration` | `mode`, `file`, assumed per-camera FOV, court corner pixels, `auto_detect` |
| `court` | court dimensions, net heights, ball radius |
| `trajectory` | UKF/3D settings, triangulation gates, forecast parameters, 2D trail length |
| `display` | `show`, window name, dashboard size |
| `output` | `save_results`, `output_dir`, `save_tracking_jsonl`, `save_summary`, optional dashboard frames/video |
| `runtime` | `max_frames`, `duration_s`, `warmup`, `progress_every` |

Combination configs use `extends: ../settings.yaml` and override only what
differs; `config_loader.py` deep-merges them.

---

## 11. Known limitations (stated plainly)

* **TrackNetV4's checkpoint is a smoke artifact, not a trained detector.** The
  official repository (ICASSP 2025, TensorFlow) publishes **no** weights — the
  links in its `docs/RESULT.md` are literal `[Download](#)` placeholders — and an
  exhaustive search of every project directory, archive and previous workspace
  found TrackNetV4 weights in exactly one place: `_build/kaggle_work/`, produced
  by this project's own `training/train.py` (1 epoch, 8 samples, CPU,
  2026-12-26). That file (136,146,169 B, sha256 `db0cd667…07a1`) is copied
  byte-identical into `models/ball_detection/TrackNetV4/checkpoints/best.pt` with
  its provenance JSON, loads into the preserved PyTorch port with `strict=True`
  at 11,334,149 parameters, and **runs** — but its measured output is
  input-independent (mean ≈ 0.489 ± 0.003, max pairwise deviation 0.0066 across
  real/black/white/noise inputs, peak 0.4946 < the 0.5 threshold), so it yields
  **zero detections**. "Available" is therefore not "functional". The label is
  printed by `--list-models`, `--verify-weights`, the pipeline's
  `[init] LIMITATION (…)` line and `info()`. No weights were fabricated and no
  threshold was lowered to force output. A real TrackNetV4 needs a fine-tune on
  annotated pickleball data (GPU, explicit approval) — see
  `RESOURCE_INVENTORY.md` §2B and `docs/PERFORMANCE_REPORT.md` §7.3.
* **DEIMv2 found no ball on the recorded clip, and the cause is the checkpoint.**
  The adapter was audited step by step against the official notebook and engine
  and is faithful (0-based label 32 = `sports ball`, xyxy boxes, exact squash
  resize, `/255` only). The engine runs all 387 frames at ~99 ms and localises
  `person` up to 0.81, but its `sports ball` head peaks at **0.0922** (0.1177
  with 2×2 magnified tiles) against the official 0.4 threshold — a pickleball is
  ~3 px after the squash to the checkpoint's fixed 320×320 input, and the
  published anchors are locked to 320×320 (a 640×640 rebuild fails with
  `size mismatch for decoder.anchors: [1,500,4] vs [1,2000,4]`). Lowering the
  threshold would only add false positives, so none was. This is a
  model-capability limit, not an integration defect; the only real fix is a
  pickleball fine-tune. See `docs/PERFORMANCE_REPORT.md` §7.4.
* **Three of the five required models are not pickleball-trained.** WASB-SBDT's
  MODEL_ZOO covers badminton/basketball/soccer/tennis/volleyball only; DEIMv2's
  released weights are MS COCO (ball = generic `sports ball`); TrackNetV4's only
  checkpoint is the 1-epoch smoke artifact above. YOLO26n's `checkpoints/best.pt`
  and TrackNetV3's `checkpoints/best.pt` are pickleball fine-tunes. Results on
  non-pickleball weights are reported as such and never presented as pickleball
  accuracy.
* **YOLO26n's class is `item`, not `ball`.** Its fine-tuned checkpoint outputs a
  single class named `item`, so `detection.models.yolo26n.classes: []` accepts
  every class the checkpoint emits instead of filtering on a name that does not
  exist. The COCO alternative (`pretrained/yolo26n.pt`) would need
  `classes: ["sports ball"]`.
* **The selected default is a descriptive winner, not an accuracy winner.**
  YOLO26n + OC-SORT has the best detection rate (1.0000), tracked coverage
  (0.9664), smoothness (accel p95 564.8 px/s²), FPS (10.21) and RSS (496.2 MB) of
  all 15 recorded runs, but it emits **1.382 detections per frame** (> 1, so it
  also fires on non-ball objects or duplicates) and the clip has **no ground
  truth**. YOLOv8n-ball + OC-SORT is more stable per frame (1.003 det/frame,
  3 IDs / 2 switches) — use `config/combos/YOLOv8n_ball_OCSORT.yaml` if false
  boxes matter more than coverage on your footage.
* **Heatmap models give a centre, not a box.** Boxes handed to the trackers are
  synthesised at 1 % of frame width (see section 3). Track-level box quality for
  TrackNetV3/V4 and WASB-SBDT is therefore not comparable to a real detector box.
* **The recorded clip has no ground-truth labels** — every detection comparison on
  it (volume, continuity, FPS, CPU, RAM) is descriptive. Only the synthetic stereo
  fixture has exact ground truth, and it is synthetic.
* **DEIMv2 is non-commercial.** Its code and weights carry a custom licence
  (c) 2026 INTELLINDUST — "No rights are granted for Commercial Use." It also needs
  `requirements-extras.txt` (`torchvision`, `safetensors`, `huggingface_hub`,
  `faster_coco_eval`, `tensorboard`). See `LICENSES.md`.
* **No real camera hardware test** was possible on the build host: no physical
  GoPro, no physical phone, no USB/Wi-Fi camera and no Windows DirectShow
  devices. External-camera selection rules, classification, phone URL/MJPEG
  probing, LAN discovery, built-in webcam exclusion, connection-check logic and
  reconnection are implemented and unit-tested with simulated devices and a
  local test server; physical GoPro/phone streaming, vendor Windows virtual
  camera drivers (DroidCam/Iriun) and `pygrabber` name ordering remain to be
  validated on your Windows PC with `check_cameras.bat`.
* **Phone app installation is manual by platform design.** Android and iOS do
  not permit silent PC-side app installation. This ZIP includes official
  download links, QR codes, detailed phone setup and troubleshooting guides and
  an automatic Python dependency installer, but no APK/vendor installer binary
  (third-party proprietary apps are not redistributed).
* **Software timestamp sync only** — hardware sync is unavailable through USB
  webcams; 3D accuracy is bounded by host timestamp jitter.
* **3D accuracy is only demonstrated on synthetic data with exact calibration.**
  Court-homography calibration assumes intrinsics; real chessboard stereo
  calibration with your two cameras is required for meaningful metric 3D.
* **MonoTrack and SynthNet are unavailable** — no pretrained weights exist
  publicly and no training was run.
* **CPU-only throughput varies widely between models** — heatmap models (TrackNetV3
  ≈ 2.5 s/frame at 512×288×9 channels) are far slower than the small bbox
  detectors. See `docs/PERFORMANCE_REPORT.md` for measured numbers; reduce
  `detection.imgsz` or raise `detection.conf_threshold` if you need more speed.
* **Physical NVIDIA GPU validation has not been performed.** This release was
  verified end-to-end on a CPU-only host (Linux sandbox, PyTorch CPU build, no
  NVIDIA GPU). Automatic CUDA selection, explicit `--device cuda` fallback,
  load-time CUDA fallback and runtime inference fallback are unit-tested with
  simulated hardware/errors, but no real CUDA execution, benchmark or GPU-vs-CPU
  throughput comparison has been run on physical NVIDIA hardware. Run
  `python main.py --self-test`, `--device cpu` and `--device cuda` on a machine
  with a manually installed NVIDIA driver + CUDA PyTorch build before relying on
  GPU throughput numbers (see `docs/DEVICE_COMPATIBILITY.md` §7).
* **The TrackNetV4 provenance refers to `training/train.py` from the prior
  training workspace.** That script is not part of this application repository;
  the resulting smoke checkpoint and its `best.pt.provenance.json` sidecar are
  included. The v2.2.0 release package and application do not need the training
  script to run.
* **Licences**: Ultralytics (and the checkpoints trained with it) is AGPL-3.0;
  TrackNetV3/V4 and WASB-SBDT are MIT; DEIMv2 is custom non-commercial; see
  `LICENSES.md` before distributing.

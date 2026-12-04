# Two-Camera Pickleball Line-Call System

> Live webcam/USB-camera Pickleball detector (the mandatory single-camera
> deliverable) is included: run `python run_live.py` and see
> [`docs/README_pickleball_live.md`](docs/README_pickleball_live.md) for controls,
> validation numbers and the physical acceptance checklist.

A Python system that watches a pickleball court through two calibrated cameras,
detects the ball with the trained YOLO model, finds every ball/ground contact
(bounce), estimates the landing point in court feet, and issues a technical
**IN / OUT / ON LINE** classification plus the official ruling (**ON LINE counts
as IN**). Every bounce is written to a JSON history and gets annotated stills
from both cameras plus a slow-motion replay. The same pipeline runs headless
(`main.py`) or in a dual-feed live window (`run_live_dual.py`).

```
video/camera 1 ─► YOLO ball detection ─► tracking ─► bounce candidate ─┐
                                                                        ├─► court homography / PnP
video/camera 2 ─► YOLO ball detection ─► tracking ─► bounce candidate ─┘        │
                                                                                ▼
                                              binocular 3-D ballistic refinement (pose only)
                                                                                │
                                                                                ▼
                                    IN / OUT / ON LINE + confidence + evidence bundle
```

## What the system does (and does not do)

Implemented:

* Dual live capture (USB camera index, RTSP/HTTP stream) or two prerecorded
  files, with timestamps, frame synchronisation, frame-drop handling and
  automatic reconnection of live streams.
* Ball-only detection with the existing trained YOLO weights (no retraining).
* Temporal ball tracking with gating, coasting through short occlusions and
  unique track IDs.
* Bounce detection from vertical motion reversal, with sub-frame parabola
  fitting and a guard that rejects fits spanning dropped frames.
* Ground-contact estimation from the fitted ball centre plus apparent radius
  (never the bounding-box centre); with camera pose the contact is computed by
  intersecting the camera ray with the plane at ball radius.
* Intrinsic calibration (chessboard), court-corner calibration with pose
  solving (PnP), and a homography-only fallback.
* Automatic court boundary-line detection for calibration when no file is
  supplied (lines only; the net, players, ball and painted non-boundary
  markings are excluded).
* Two-camera fusion in calibrated court coordinates; when both cameras have a
  pose the landing point is triangulated and refined with a 3-D ballistic fit.
* IN/OUT/ON LINE engine with separate technical and official rulings, dynamic
  uncertainty, and an evidence score/status (`CONFIRMED`, `LOW_EVIDENCE`,
  `UNCERTAIN`). Insufficient evidence yields `UNCERTAIN` / `UNDETERMINED`,
  never a fabricated call.
* JSON decision history, per-bounce event JSON, annotated contact stills from
  both cameras, and ~3-second source-window slow-motion replays.
* Automated tests, a synthetic two-camera end-to-end check and an evaluation
  tool that measures detection precision/recall, landing error and
  classification accuracy.

Deliberately out of scope: player detection/tracking, shot analysis,
training another ball model, and detecting court objects other than boundary
lines.

## Project layout

| Item | Path |
| --- | --- |
| Base trained YOLO weights | `runs/pickleball_v1/weights/best.pt` |
| Shipped deployment weights (fine-tuned for close-range webcam use) | `models/pickleball_yolov8n.pt` |
| Base broadcast-only copy of the deployment family | `models/pickleball_yolov8n_broadcast.pt` |
| Two-camera application | `src/pickleball_ai/` |
| CLI entry point | `main.py` |
| Dual-camera live window | `src/pickleball_ai/live_dual_cli.py`, `run_live_dual.py` |
| Dual-camera live window docs | `docs/live_dual_line_caller.md` |
| Settings | `config/settings.yaml` |
| Calibration tools | `tools/calibrate_intrinsics.py`, `tools/calibrate_court.py` |
| Synthetic data generator / E2E check | `tools/synth_court_video.py`, `tools/run_synthetic_e2e.py` |
| Evaluation CLI | `python -m pickleball_ai.evaluation.evaluate_system` |
| AI test suite | `tests/ai/` |
| Synthetic fixtures and verification output | `data/synthetic/dual/`, `output/synth_e2e/` |
| Legacy single-camera live demo (unchanged code) | `src/pickleball_live/`, `run_live.py` |
| Live app documentation and acceptance checklist | `docs/README_pickleball_live.md` |
| Optional court-line segmentation | `src/pickleball_ai/segmentation/`, `src/pickleball_ai/calibration/segmentation_calibration.py` |
| Court-line dataset tools | `tools/extract_frames.py`, `tools/extract_camera_pair.py`, `tools/assisted_court_line_labels.py`, `tools/review_court_line_labels.py`, `tools/labelme_to_yolo_seg.py`, `tools/prepare_court_line_dataset.py`, `tools/check_split_leakage.py` |
| Court-line Colab notebook | `notebooks/court_line_segmentation_colab.ipynb` |
| Court-line docs | `docs/real_camera_dataset_workflow.md`, `docs/court_line_dataset.md`, `docs/court_line_training.md`, `docs/court_line_evaluation.md`, `docs/court_line_integration.md` |
| Verified public resources and public-footage checks | `docs/public_datasets.md`, `data/public/good_pickleball/README.md` |
| Manual review workflow, annotation format and bounce evaluation | `docs/annotation_and_evaluation.md`, `tools/annotate_video.py`, `tools/evaluate_annotations.py` |

The base checkpoint in `runs/pickleball_v1/weights/best.pt` is untouched
(MD5 `e4cccb7a9cde9f5276a350c8ca603df5`). `models/pickleball_yolov8n.pt` is a
near-range fine-tune of that model (MD5
`476064b24ff83ec2153d89d050be72b6`, single class `pickleball`); the base
broadcast-only weight is preserved as
`models/pickleball_yolov8n_broadcast.pt` (same MD5 as the original). Both runs
work with the two-camera code and the live app; the live app additionally
normalises a generic single-class name to `pickleball`.

> **Current file-state note:** `models/pickleball_yolov8n.pt` currently matches
> the base checkpoint (`e4cccb…`); the documented fine-tune (`476064…`) is
> preserved unchanged as `models/pickleball_yolov8n_ft2.pt`. Because the model
> files must not be overwritten without your approval, swapping the fine-tune
> back into the deployment path is a manual step. Until then, `main.py`
> reports the base MD5 at startup.

## Installation

Requires Python 3.9+ (tested on Python 3.13, Windows 10, CPU-only).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install pytest          # only needed for the test suite
```

The model ships with the repository; no download is required at run time.

## Verify the installation

```bash
# Load the weights, print classes, run one warm-up inference
python main.py --validate-model

# Probe local camera devices (index, resolution, backend)
python main.py --list-cameras
```

Example `--validate-model` output:

```
Model: ...\models\pickleball_yolov8n.pt
MD5:   476064b24ff83ec2153d89d050be72b6
Device: cpu
Class names: {0: 'pickleball'}
Ball class ids: [0]
Warm-up inference: 3063.5 ms
```

## Quick start

```bash
# Automatic selection: connect 0, 1 or 2 USB cameras and launch.
# CASE 1 (no USB): built-in webcam, single-camera diagnostic (UNDETERMINED).
# CASE 2 (one USB): camera1 = built-in webcam, camera2 = USB camera.
# CASE 3 (two+ USB): both USB cameras; the built-in webcam is not opened.
python main.py

# Force capture indexes when names and indexes are swapped
python main.py --camera1 0 --camera2 1

# Two prerecorded videos
python main.py --video1 camera1.mp4 --video2 camera2.mp4

# Two RTSP streams
python main.py --video1 "rtsp://user:pass@192.168.1.10/stream1" \
               --video2 "rtsp://user:pass@192.168.1.11/stream2"

# With saved calibration and a custom output directory
python main.py --video1 clip1.mp4 --video2 clip2.mp4 \
               --cal1 calib/court_cam1.json --cal2 calib/court_cam2.json \
               --intrinsics1 calib/intr_cam1.json --intrinsics2 calib/intr_cam2.json \
               --output-dir output/session1
```

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--config PATH` | YAML settings (default `config/settings.yaml`) |
| `--imgsz`, `--conf`, `--device` | YOLO inference size, confidence, `auto`/`cpu`/`cuda:0`/`mps` |
| `--cal1/--cal2` | Court calibration JSON per camera |
| `--intrinsics1/--intrinsics2` | Intrinsics JSON per camera (enables pose + binocular) |
| `--ball-radius FT` | Ball radius in feet (default 0.12) |
| `--max-frames N` | Stop after N processed frames per camera (file mode) |
| `--max-seconds S` | Stop a live run after S seconds |
| `--stride N`, `--max-fps F` | Reduce inference load |
| `--no-auto-calibrate` | Disable automatic boundary detection |
| `--threaded` / `--no-threaded` | Force/disable background capture threads |
| `--quiet` | Suppress per-frame progress output |
| `--debug` | Full traceback on error |

Everything in `config/settings.yaml` can also be set there instead of on the
command line.

The two-camera CLI above is the main headless workflow. For the real-time
dual-feed window with one unified decision, both live images, sync/confidence
status, evidence stills and slow-motion replays, run:

```bash
python run_live_dual.py --camera1 0 --camera2 1 \
  --cal1 calib/court_cam1.json --cal2 calib/court_cam2.json \
  --intrinsics1 calib/intr_cam1.json --intrinsics2 calib/intr_cam2.json
```

See [docs/live_dual_line_caller.md](docs/live_dual_line_caller.md). For a
single-camera live window see
[docs/live_line_caller.md](docs/live_line_caller.md).

## Camera configuration

`config/settings.yaml` has one block per camera:

```yaml
cameras:
  camera1:
    source: 0                 # index, RTSP URL, or video file
    width: 1280
    height: 720
    fps: 30
    backend: auto             # auto | dshow | msmf | gstreamer | ffmpeg
    loop: false
    calibration: null         # court calibration JSON (null = auto-detect)
    intrinsics: null          # intrinsics JSON
    time_offset_s: 0.0        # added to this camera's timestamps

  camera2:
    source: 1
    ...
```

* **Synchronisation** – live streams are timestamped with host monotonic time at
  capture; files use container timestamps (falling back to frame/fps). The
  processor pairs frames within `processing.sync_tolerance_s` and adds
  `time_offset_s` so two unsynchronised cameras can be aligned manually (e.g.
  clap once in view of both cameras and measure the offset).
* **Frame drops / disconnects** – every captured frame is timestamped, the
  evidence recorder keeps a JPEG ring buffer, and live sources reconnect
  automatically after repeated read failures (`--list-cameras` helps find the
  right backend if a camera does not open).
* Both cameras should run at the same frame rate. The bounce detector works on
  processed frames, so keep `process_stride` at 1 around the action.

## Calibration

Two artefacts per camera, both saved as JSON. Calibration is optional: without
it, the system asks the boundary detector for corners; without intrinsics it
uses the homography fallback (less accurate for high bounces).

### 1. Intrinsics (recommended)

Print a chessboard, record 10–20 stills per camera from different angles, then:

```bash
python tools/calibrate_intrinsics.py \
  --images calib/cam1_chessboard \
  --cols 9 --rows 6 --square-size 0.0833 \
  --width 1280 --height 720 \
  --output calib/intr_cam1.json
```

(`--cols/--rows` are inner corners; `--square-size` is in any consistent unit —
it does not affect the pixel geometry.) Repeat for camera 2. Use the raw
resolution you will run at.

### 2. Court corners

Supply a still frame (or a video + frame index) and the four **outer** court
corners in this physical order:

| Corner | Court feet |
| --- | --- |
| C0 – origin | (0, 0) |
| C1 – +width | (20, 0) |
| C2 – diagonal | (20, 44) |
| C3 – +length | (0, 44) |

```bash
# Click the four corners interactively (OpenCV window)
python tools/calibrate_court.py --image calib/cam1_frame.jpg --pick \
  --camera camera1 --intrinsics calib/intr_cam1.json \
  --output calib/court_cam1.json --overlay calib/cam1_overlay.jpg

# Or provide pixel coordinates / a JSON file of four [x, y] points
python tools/calibrate_court.py --video calib/cam1.mp4 --frame-index 0 \
  --corners "661.9,626.7; 1058.1,401.6; 395.5,159.1; 97.1,210.3" \
  --camera camera1 --intrinsics calib/intr_cam1.json \
  --output calib/court_cam1.json
```

**Both cameras must use the same physical corner order** (the tool passes the
points in the given order to the pose solver). Use the overlay image to verify
the four clicked points sit on the outer edge of the painted lines.

The tool prints the corner reprojection RMS, pose and camera height. A large
reprojection error usually means a mis-clicked corner or wrong intrinsics.

### 3. Automatic boundary detection

With `court.auto_detect: true` (default) and no calibration file, the system
builds a white-line mask, merges Hough segments into line families, enumerates
four-line quadrilaterals and validates the best one with the centre line via a
court homography. On the three public clips this detects every diagnostic frame
(score 0.885–0.911, 129–255 ms/frame on CPU). It is still a fallback for quick
trials: painted non-boundary markings, the net and players are filtered, but a
partially visible court or unusual colours reduce accuracy. For official-style
calls use a saved corner calibration with intrinsics.

### 4. Optional court-line segmentation

An optional YOLO segmentation model can replace the classical boundary
detector for automatic calibration. It predicts five classes (baseline,
sideline, kitchen line, centre line, other court line), fits the outer lines to
four corners, and validates the result with the kitchen/centre lines. It runs
only for cameras without a saved calibration, is throttled and cached per
camera, and hands back to the classical detector when the geometry is
unreliable. With no calibration at all, decisions are reported as `UNCERTAIN`
rather than guessed.

The repository does **not** ship trained court-line weights, and
`court_segmentation.enabled` is `false` by default. No suitable five-class
public dataset was found, so training requires your own annotated frames. Start
with [`docs/real_camera_dataset_workflow.md`](docs/real_camera_dataset_workflow.md)
for the beginner, Camera 1/2 recording-to-Drive workflow. Background and
protocols: [`docs/court_line_dataset.md`](docs/court_line_dataset.md),
[`docs/court_line_training.md`](docs/court_line_training.md),
[`docs/court_line_evaluation.md`](docs/court_line_evaluation.md) and
[`docs/court_line_integration.md`](docs/court_line_integration.md); the Colab
notebook is `notebooks/court_line_segmentation_colab.ipynb`.

## Outputs

Each run creates a session directory under `output/` (or `--output-dir`):

```
output/session_YYYYMMDD_HHMMSS/
  session_summary.json       # configuration, per-camera stats, calibration, summary
  bounce_decisions.json      # full decision history (atomic writes)
  bounce_001/
    camera1_contact.jpg      # annotated still: boundary, ball bbox + centre,
                             # trajectory trail, contact cross, frame/time, call
    camera1_contact_original.jpg  # unannotated source frame at contact time
    camera2_contact.jpg
    camera1_replay.mp4       # ~3 s source window at 1/3 speed
    camera2_replay.mp4
    event.json               # this bounce, plus evidence metadata (playback fps,
                             # calibration source, original still path)
```

Per bounce, `bounce_decisions.json` contains:

* `event_id`, `timestamp` (`hh:mm:ss.mmm`) and `timestamp_s`
* `technical_classification` – `IN`, `OUT`, `ON` or `UNCERTAIN`
* `official_ruling` – `IN`, `OUT` or `UNDETERMINED` (ON LINE is officially IN)
* `evidence_status`, `evidence_score`, `uncertainty_ft`, `borderline`
* `contact_court_ft` (court feet), `signed_distance_to_boundary_ft`,
  `nearest_boundary_line`
* per-camera `observations` (pixel contact, fitted speed, residual, per-camera
  court point), `cameras`, `refinement` (`binocular-stereo`,
  `monocular-fusion` or `none`), `replays`, `stills`

The court frame is the 20 × 44 ft rectangle measured to the **outside** edge of
the painted lines. Signed distance is positive inside, zero on the outer edge
and negative outside; the 2-inch line itself is ON LINE (playable, official IN).

Replays use `evidence.slowmo_factor: 3.0` over `replay_before_s` +
`replay_after_s` = 1.5 + 1.5 s, so a 30 fps source is written at 10 fps.

## Testing

### AI test suite

```bash
python -m pytest tests/ai -q
```

The AI suite covers court geometry and ON LINE rules, calibration round trips,
bounce detection (including occlusion), binocular contact accuracy, decision
fusion, evidence/history files, model loading, a full synthetic two-camera
end-to-end run, the headless dual-camera live window (both feeds, one fused
call, both stills and both replays), and the court-line tooling: label validation, leakage-safe
splitting, synthetic homography recovery from masks, reliability gating,
segmentation-calibration voting and pipeline adoption. The court-line tests do
not require trained court-line weights.

### Synthetic two-camera end-to-end

```bash
python tools/run_synthetic_e2e.py --regenerate --quiet
```

This renders a synthetic court and three bounces (IN, ON LINE, OUT) from two
virtual cameras, runs the complete pipeline with a colour-threshold ball
detector (the synthetic ball is not representative of real YOLO input),
and evaluates the result against exact ground truth. Latest measured result:

| Metric | Result |
| --- | --- |
| Bounces: truth / predicted / matched | 3 / 3 / 3 |
| Missed / false positives / duplicates | 0 / 0 / 0 |
| Detection precision / recall | 1.000 / 1.000 |
| Landing error mean / median / max | 0.250 / 0.279 / 0.421 ft |
| Within 1 ft tolerance | 3 / 3 |
| Technical classification correct | 3 / 3 |
| Official ruling correct | 3 / 3 |
| Evidence status | 2 CONFIRMED, 1 LOW_EVIDENCE |

Full details: `output/synth_e2e/evaluation.json`.

### Evaluating a real session

Annotate bounces in a JSON list with `timestamp` / `court_point_ft` (and
optionally `technical` / `official`), then:

```bash
python -m pickleball_ai.evaluation.evaluate_system \
  --session output/session_20260101_120000 \
  --ground-truth annotations.json \
  --json-output output/session_20260101_120000/evaluation.json
```

The report gives one-to-one time matching, landing-position errors,
classification accuracy and a `passed` flag; it never claims accuracy beyond
the annotated ground truth.

### Legacy demo tests

```bash
python -m unittest discover -s tests -v
```

These cover the original single-camera `pickleball_live` demo and are
independent of the two-camera system. See `docs/README_pickleball_live.md`
for the legacy documentation.

## Tuning

All thresholds live in `config/settings.yaml`:

* `bounce.*` – minimum pre/post vertical speed, required travel, minimum time
  between bounces, fit residual limit.
* `decision.*` – evidence thresholds (`min_evidence_score`,
  `max_uncertainty_ft`), camera pairing window and maximum distance, pixel
  noise sigma.
* `tracking.*` – gate size and coast frames.
* `court.ball_radius_ft` – must match the ball used (real pickleball ≈ 0.12 ft).

Lower `bounce.min_pre_speed_px_s` / `min_post_speed_px_s` if slow bounces are
missed; raise them if net hits or hand movements create false candidates.

## Limitations and real-world validation still needed

These are honest limitations, not a claim of certified accuracy:

* **Synthetic-only end-to-end validation.** The measured numbers above come
  from a rendered court with exact ground truth and a colour detector. The
  real YOLO path was verified to load and predict, but accuracy on real
  footage has not been measured here. Real-world validation needs recorded
  dual-camera clips with manually annotated bounce times and landing points.
* **No court-line segmentation model is shipped.** No five-class public
  dataset was found, so the optional segmentation path is untrained until you
  annotate frames and run the Colab notebook. Its accuracy is unmeasured here;
  the model must be evaluated per venue before it replaces the classical
  boundary detector.
* Trial recordings are required for each venue: fixed camera mounts,
  lighting, court colour and line contrast all affect the automatic boundary
  detector. Favour saved corner + intrinsic calibration.
* The homography-only fallback maps the ball's lowest pixel to the ground and
  cannot remove ball-height parallax, so it is less accurate for high bounces.
  Binocular refinement requires intrinsics + pose on both cameras and at least
  5 frames where the ball is visible in both views.
* Bounce detection depends on temporal resolution: very fast balls or heavy
  frame drops may hide the contact; the detector reports UNCERTAIN rather than
  guessing.
* Two consumer cameras without hardware sync have small timing skew; use
  `time_offset_s` and keep the cameras on the same host. Replays are evidence
  clips, not multi-angle broadcast output.
* The system is not a certified officiating device. ON LINE is officially IN
  per the USA Pickleball rule, and the JSON keeps technical and official
  results separate for review.

## Troubleshooting

| Symptom | What to try |
| --- | --- |
| Camera will not open | Close other video apps; try `--backend dshow` (Windows) or run `--list-cameras` |
| Stream drops repeatedly | Check network/RTSP URL; live sources reconnect automatically every few seconds |
| No bounces detected | Check `session_summary.json` → `detections` and `bounce_candidates`; lower `--conf`, keep `--stride 1`, verify frame rate |
| Calls drift toward the court centre | Calibrate intrinsics and corners; verify the corner overlay; both cameras must use the same corner order |
| `UNCERTAIN` on close calls | Expected when uncertainty overlaps the line; improve calibration or camera placement |
| Very slow on CPU | Lower `--imgsz`, use `--max-fps`, or run on a CUDA device (`--device cuda:0`) |

## Not in scope

No GUI, no player detection/tracking, no shot analysis, no unnecessary court
objects, no hardcoded camera angles or boundary pixel coordinates, no
fabricated confidence values. The original weights are preserved and are not
retrained by the normal run path.

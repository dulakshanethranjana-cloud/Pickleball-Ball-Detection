# Live line caller (one camera)

`pickleball_ai.live_cli` is a single-window line caller built from the existing
pipeline. It reads a webcam, USB camera, video file or RTSP stream, detects and
tracks the ball, detects the first ground contact, maps it into court feet and
shows **IN / OUT / ON** plus the official ruling (**ON counts as IN**).

It is a monocular tool. Without calibration it falls back to automatic boundary
detection; near a line a single viewpoint cannot resolve the bounce, so the
decision is reported as **UNCERTAIN** instead of guessed.

## 1. Check the weights and cameras

```bash
.venv/Scripts/python.exe main.py --validate-model
.venv/Scripts/python.exe main.py --list-cameras
```

The deployment ball weights stay where they are; `--model` only selects which
file to load for this run.

## 2. Calibrate (recommended once per camera position)

Follow [README.md](../README.md#calibration) sections 1 and 2 to produce
`calib/intr_cam1.json` and `calib/court_cam1.json`. The court calibration alone
(without intrinsics) gives a homography; intrinsics enable the pose model and
are more accurate for high bounces.

## 3. Run

```bash
# USB webcam (index from --list-cameras)
.venv/Scripts/python.exe -m pickleball_ai.live_cli --source 0 \
  --calibration calib/court_cam1.json --intrinsics calib/intr_cam1.json

# Recorded video
.venv/Scripts/python.exe -m pickleball_ai.live_cli --source clip1.mp4 \
  --calibration calib/court_cam1.json --intrinsics calib/intr_cam1.json

# RTSP camera
.venv/Scripts/python.exe -m pickleball_ai.live_cli \
  --source "rtsp://user:pass@192.168.1.10/stream1" \
  --calibration calib/court_cam1.json --intrinsics calib/intr_cam1.json
```

Local video files are processed in order using their own timestamps: slow
inference does not drop frames or change the apparent ball speed. Live cameras
and network streams keep the newest frame so the window stays in real time.

Useful options:

| Option | Meaning |
| --- | --- |
| `--source`, `--video` | Camera index, file path or RTSP URL |
| `--calibration` | Court calibration JSON (omit for auto-detect) |
| `--intrinsics` | Intrinsics JSON (enables pose geometry) |
| `--model` | Ball weights path (default from config) |
| `--imgsz`, `--conf`, `--device` | YOLO size, confidence, `auto`/`cpu`/`cuda:0`/`mps` |
| `--detector yolo\|color` | `color` is the no-weights test detector |
| `--record out.mp4` | Write the annotated feed |
| `--width`, `--height`, `--fps` | Requested capture format |
| `--output-dir` | Session directory (default `output/`) |
| `--headless` | No window; useful on servers and for tests |
| `--max-seconds` | Wall-clock stop after N seconds (normally omit for files) |

Keys in the window: `q`/`Esc` quit, `p` snapshot to `<session>/snapshots`,
`h` toggle help. At end of file the last decision stays on screen for 2 s so
the call can be read before the window closes.

## 4. How bounces are detected

Ball confidence drops while the ball is fast, small or motion-blurred, which is
exactly when contacts happen. The pipeline therefore uses two confidence tiers:

* **Strong boxes** (score >= `model.conf`, default 0.35) start and confirm
  tracks.
* **Recovery boxes** (score in [`model.recovery_conf`, `conf`), default
  0.10-0.35) are requested from the same YOLO pass but can only *extend an
  already confirmed track* inside `tracking.recovery_gate_px` (default 90 px,
  or three ball radii if larger). An unmatched recovery box never starts a
  track, so a spurious weak detection cannot create a bounce.

Bounce candidates come from a multi-frame fitted parabola on the tracked
centre, not from a single frame where the ball moves downwards:

* the ball must fall before the apex, rise after it, and keep a plausible
  speed ratio (`min_pre_speed_px_s`, `post_speed_px_s`, `max_energy_ratio`);
* the fit residual must be small and the fitted apex must lie inside the
  sample window (`max_vertex_offset_s`);
* a short detection gap is bridged only when the fitted apex lies strictly
  inside the largest gap and is not above every observed sample
  (`max_sample_gap_s`, `max_bridge_gap_s`). Longer gaps are rejected; a contact
  recovered across a bridged gap is flagged in the evidence notes and its
  uncertainty grows, so it usually becomes **UNCERTAIN**;
* contacts on the same track closer than `min_interval_s` (0.30 s) are merged,
  so one physical bounce produces one event;
* only the first-contact phase is sent to the decision engine.

Rejected candidates are counted per reason in the session stats. They are not
decisions and never appear as invented bounces.

## 5. What is written

Each session gets:

```
output/live_<timestamp>/
  session_summary.json        # mode live-monocular, stats, decisions, calibration
  bounce_decisions.json       # one BounceDecision per first contact (atomic writes)
  bounce_001/
    camera1_contact.jpg       # annotated still: boundary, ball bbox + centre,
                              # trajectory trail, contact cross, frame/time, call
    camera1_contact_original.jpg
    camera1_replay.mp4        # ~3 s slow motion
    event.json                # decision + evidence metadata (calibration, fps)
  snapshots/                  # manual snapshots from the p key
```

`bounce_decisions.json` records `technical_classification` (`IN`, `OUT`, `ON`,
`UNCERTAIN`), `official_ruling` and the calibration actually used; each
observation carries its `phase`, so a rolling ball that touches the ground
again is not scored as a landing.

## 6. Batch validation on public clips

```bash
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe tools\validate_bounces.py
```

The tool runs `live_cli` headless on every `*.mp4` in
`data/public/good_pickleball/videos/` and writes:

* `output/validation/bounce_validation_report.json` and `.md` — frame and
  detection totals, candidates, confirmed bounces, every rejection reason,
  decisions and possible-missed intervals (rejected apexes with the time and
  reason);
* `output/validation/sessions/<stamp>/validation_<clip>/` — the normal
  per-session evidence (stills, replays, `bounce_decisions.json`).

The public clips have **no frame-accurate manual labels**, so the report is
system output only. It measures consistency and exposes candidates for review;
it is not an accuracy score. Use `tools/annotate_video.py` and
`tools/evaluate_annotations.py` for labelled evaluation.

## 7. Honest limits

* Single viewpoint: a contact within about 1 ft of a boundary is **UNCERTAIN**.
* The phase heuristics (first contact vs. subsequent/rolling/stopped) were
  tested on synthetic data only and still need real-footage tuning.
* Accuracy on a real court is not claimed until you benchmark your own
  cameras. Use the two-camera `main.py` workflow with per-camera calibration
  when you need the best calls.

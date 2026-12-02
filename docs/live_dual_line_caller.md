# Dual-camera live line caller

`pickleball_ai.live_dual_cli` is the two-camera live window. Both feeds are
captured and processed at the same time, and their bounce observations are
fused into **one** IN / OUT / ON / UNCERTAIN ruling. There is no separate
final decision per camera.

```bash
python run_live_dual.py                      # USB cameras 0 and 1
python run_live_dual.py --camera1 1 --camera2 2
python run_live_dual.py --video1 a.mp4 --video2 b.mp4
python run_live_dual.py --list-cameras
```

The module can also be used directly:

```bash
python -m pickleball_ai.live_dual_cli --camera1 0 --camera2 1
```

## What the window shows

| Area | Content |
| --- | --- |
| Left / right feed | Live image, court boundary, ball detections with confidence, track circle with velocity arrow, recent trajectory trail, ground-contact cross. |
| Camera band | `LIVE` / `PLAY` / `WAIT` / `RECONNECT` / `EOF`, processing FPS, per-frame processing latency, detection count, mean confidence and skipped capture frames. |
| Shared bottom panel | The one unified decision: IN / OUT / ON / UNCERTAIN, the official ruling, bounce number and time, fused court point, nearest boundary, signed distance, uncertainty, evidence status, refinement (monocular fusion or binocular stereo), contributing cameras, sync state, CPU/RAM when `psutil` is installed and the key help. |

`ON` is kept as the technical classification; the official ruling is `IN` and
the panel says so. When the evidence is insufficient the panel shows
`UNCERTAIN` / `official: UNDETERMINED`; it never forces a call.

## Calibration

Each camera must be calibrated independently. The recommended setup for
stereo refinement is:

1. Intrinsics: `calib/intr_cam1.json`, `calib/intr_cam2.json`
   (`tools/calibrate_intrinsics.py`).
2. Court corners: `calib/court_cam1.json`, `calib/court_cam2.json`
   (`tools/calibrate_court.py`).
3. The same physical court corners in both files, in the same world order.

Without intrinsics the homography-only path still produces a court point, but
contact bias is larger and stereo refinement is unavailable. Without any
calibration file the classical court-boundary detector is used when
`court.auto_detect` is true. Near a boundary a single calibrated view is
reported `UNCERTAIN` instead of guessed.

Example with saved files:

```bash
python run_live_dual.py \
  --camera1 0 --camera2 1 \
  --cal1 calib/court_cam1.json --cal2 calib/court_cam2.json \
  --intrinsics1 calib/intr_cam1.json --intrinsics2 calib/intr_cam2.json
```

## Controls

| Key | Action |
| --- | --- |
| `q` / `Esc` | Quit. |
| `r` | Open the latest bounce replay for the selected camera. |
| `1` / `2` | Select camera 1 or camera 2 for the next replay. |
| `space` | Pause / resume inside the replay. |
| `left` / `right` or `a` / `d` | Step one frame in the replay. |
| `p` | Save a snapshot of the composed dual view. |
| `h` | Toggle the help overlay. |

Replays are the same ~3-second source window (1.5 s before and after the
contact) rendered at 3× slow motion by the evidence writer, so frame stepping
shows the contact frame by frame.

## Evidence per decision

Every emitted bounce writes, under `output/<session>/bounce_NNN/`:

* `camera1_contact_original.jpg`, `camera2_contact_original.jpg`
* `camera1_contact.jpg`, `camera2_contact.jpg` (annotated)
* `camera1_replay.mp4`, `camera2_replay.mp4` (slow motion)
* `event.json` with the fused point, boundary distance, uncertainty,
  explanation and per-camera observations

The session also gets `bounce_decisions.json` and `session_summary.json`.
The summary includes a `gui` block with the latest decision and the input
mode (`live-dual` for live sources, `file-dual` for two files).

## How the two cameras are combined

1. Each camera runs its own detector, tracker, bounce detector and phase
   classifier. These are independent; no pixel data is compared across views.
2. Each bounce candidate is mapped into court feet with its own calibration.
3. `OnlineBounceAssembler` pairs candidates from different cameras within
   `decision.max_sync_gap_s` and `decision.max_pair_distance_ft`.
4. `LandingDecisionEngine` fuses the calibrated points by inverse-variance
   weighting.
5. When both cameras have pose calibration and overlapping track samples,
   `stereo_contact.binocular_contact` triangulates the ball and fits a 3-D
   ballistic model; that contact supersedes the per-camera apex estimates.
6. The fused point is classified against the court model. The official ruling
   maps `ON` to `IN`.

A candidate that never finds a partner is emitted after
`decision.pair_wait_s` and scored as a single-camera observation. That is
deliberate: one camera alone cannot verify contact bias near a line.

## Timing and performance

* Live sources are timestamped with host monotonic time at capture.
* The sync line is the difference between the two adjusted frame timestamps;
  it is green (`SYNCED`) inside `processing.sync_tolerance_s` and amber
  (`LAG`) outside it.
* `processing.process_stride` and `processing.max_process_fps` reduce
  inference load. Keep the stride at 1 around the action: the bounce detector
  works on processed frames.
* Capture threads keep only the newest frame for inference and record every
  captured frame for evidence, so skipped frames are counted without losing
  the replay window.
* Video files are read synchronously so every frame is used; live cameras use
  the threaded newest-frame path.

## Verification and limits

The headless integration test exercises the complete dual GUI path with the
synthetic two-camera fixture:

```bash
python -m pytest tests/ai/test_live_dual_line_caller.py -q
```

It checks that both cameras contribute to every decision, that the three
synthetic bounces come out IN / ON / OUT (official IN / IN / OUT), and that
both stills and both replays exist for every bounce. A second test renders the
composed dual view without a window.

Synthetic results are deterministic and are **not** a real-world accuracy
claim. Real-camera accuracy still requires labelled footage from the actual
court, with the cameras fixed in their match positions.

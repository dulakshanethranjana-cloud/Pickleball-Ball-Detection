# Dual-camera live line caller

`pickleball_ai.live_dual_cli` is the two-camera live window. Both feeds are
captured and processed at the same time, and their bounce observations are
fused into **one** IN / OUT / ON / UNCERTAIN ruling. There is no separate
final decision per camera.

```bash
python run_live_dual.py                      # validated automatic selection (same as main.py)
python run_live_dual.py --camera1 1 --camera2 2   # force indexes
python run_live_dual.py --video1 a.mp4 --video2 b.mp4
python run_live_dual.py --list-cameras
```

Without `--camera1/--camera2` the window uses the same selection logic as
`main.py` (`automation/camera_selection.py`): Windows PnP classification,
learned device-to-index bindings in `output/camera_state.json`, iVCam priority,
and live feed validation (black, frozen and duplicated feeds are rejected and
selection re-runs). On a machine where iVCam devices shift the DirectShow
order, the learned built-in index is re-verified and corrected automatically.
Forced indexes are honored, but they are still validated, and the window warns
when they differ from the validated plan; remove the flags to use automatic
selection.

The module can also be used directly:

```bash
python -m pickleball_ai.live_dual_cli --camera1 0 --camera2 1
```

## What the window shows

| Area | Content |
| --- | --- |
| Left / right feed | Live image, court boundary, ball detections with confidence, track circle with velocity arrow, recent trajectory trail, ground-contact cross. |
| Camera band | `LIVE` / `PLAY` / `WAIT` / `RECONNECT` / `EOF`, processing FPS, per-frame processing latency, detection count, mean confidence and skipped capture frames. |
| Shared result panel | The latest unified decision: IN / OUT / ON / UNCERTAIN, the official ruling, bounce number and time, fused court point, nearest boundary, signed distance, uncertainty, evidence status, refinement (monocular fusion or binocular stereo), contributing cameras, sync state, CPU/RAM when `psutil` is installed and the key help. |
| Decision history | Every fused bounce of the session, oldest first, with bounce number, time, technical call (including `ON`) and official ruling. The latest row is highlighted. When the list is longer than the panel, previous/next selection scrolls the visible rows; the full list is still kept in memory and in `session_summary.json`. |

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
| `[` / `]` or `,` / `.` | Select the previous / next bounce decision. The latest is selected automatically when a new call arrives. |
| `r` | Open the selected bounce replay for the selected camera. |
| `1` / `2` | Select camera 1 or camera 2 for the next replay. |
| `space` | Pause / resume inside the replay. |
| `left` / `right` or `a` / `d` | Step one frame in the replay. |
| `p` | Save a snapshot of the composed dual view. |
| `h` | Toggle the help overlay. |

Replays are the same ~3-second source window (1.5 s before and after the
contact) rendered at 3× slow motion by the evidence writer, so frame stepping
shows the contact frame by frame.

## Looping file playback

`--loop` is handled by the dual-camera runner, not by each `VideoSource`
independently. Both cameras finish a pass before the tracker, bounce detector,
phase analyzer, evidence ring buffer, assembler and duplicate filter are reset.
The second pass is therefore treated as a new sequence and emits its own
decisions and `bounce_NNN` evidence instead of being rejected as duplicates.
Event numbering and cumulative session statistics are preserved across passes.

`--max-seconds` and `--max-frames` still stop a looped session. Use `q` in the
window for an unbounded interactive loop.

## Evidence per decision

Every emitted bounce writes, under `output/<session>/bounce_NNN/`:

* `camera1_contact_original.jpg`, `camera2_contact_original.jpg`
* `camera1_contact.jpg`, `camera2_contact.jpg` (annotated)
* `camera1_replay.mp4`, `camera2_replay.mp4` (slow motion)
* `event.json` with the fused point, boundary distance, uncertainty,
  explanation and per-camera observations

The session also gets `bounce_decisions.json` and `session_summary.json`.
The summary includes a `gui` block with:

* `latest_decision` — the most recent call, kept for backward compatibility.
* `decisions` — the complete ordered history, including every playback pass.
* `decision_count`, `selected_decision`, `playback_passes` and `loop_files`.

The input mode is `live-dual` for live sources and `file-dual` for two files.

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
both stills and both replays exist for every bounce. Additional tests cover the
GUI decision history and summary, previous/next replay selection, and a second
looped playback pass, which must produce a fresh set of decisions and evidence.
A further test renders the composed dual view without a window.

Synthetic results are deterministic and are **not** a real-world accuracy
claim. Real-camera accuracy still requires labelled footage from the actual
court, with the cameras fixed in their match positions.

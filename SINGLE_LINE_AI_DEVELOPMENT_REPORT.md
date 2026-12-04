# SINGLE_LINE_AI_DEVELOPMENT_REPORT

Date: 2026-12-03
Repository: `C:\Users\HP\Documents\Qoder\Pickleball-AI-GitHub`
Entry point: `python main.py`

## 1. Scope and audit

The master prompt asked for a fully automatic two-camera single-line referee:
connect two USB cameras, launch one entry point, and receive IN / OUT / ON LINE
rulings with ON LINE = official IN, with no camera selection, line drawing,
calibration points or module selection.

Audit findings that shaped the implementation:

* The existing pipeline already provides a verified ball detector, bounce
  detector, candidate fusion, landing decision engine, evidence writer,
  decision history and dual-feed GUI. **None of these were modified.** The
  bounce detector and its thresholds are untouched.
* `BounceDecision` already carries the fused ground-contact point in court feet,
  per-camera observations (`BounceCandidate.court_point`, `contact_px`,
  `pre_speed_px_s`) and uncertainty, so a single-line ruling layer can be added
  above it without touching bounce physics.
* `CameraManager`/`VideoSource` handle independent capture threads, pacing and
  basic disconnect recovery; `DualLiveLineCaller` already runs recorded files
  and live feeds and writes ~3 s slow-motion replays per bounce.
* `CourtCalibration.from_corners` / `from_pose` and `CourtBoundaryDetector`
  provide the classical calibration fallback used by this layer.
* The four scripts named in the brief (`court_line_live.py`,
  `ball_line_detection.py`, `consolidated_camera_scripts.py`,
  `line_detection.py`) **do not exist anywhere in the workspace** (searched
  `C:\Users\HP\Documents\Qoder` down five levels). They were not assumed active
  and nothing was built on them.
* Working tree inspected with `git status`; no reset, no discard, no commit was
  performed. `main.py`, `tools/synth_court_video.py` are the only pre-existing
  tracked files modified by this work (additive behavior, defaults preserved).

## 2. Architecture

New package `src/pickleball_ai/automation/`:

| Module | Responsibility |
| --- | --- |
| `state.py` | 12-state startup machine with explicit legal transitions; illegal transitions raise |
| `cameras.py` | device probing, best-pair selection with per-index dedupe, `WAITING FOR TWO CAMERAS` loop, identical-view detection |
| `sync.py` | timestamp pairing, median/p95/max skew in seconds, accept/reject report; file mode uses the shared media timeline |
| `line_detection.py` | measured white-paint evidence (coverage, gap, straightness, width, edge contrast), association to one of the four projected outer lines, evidence + aim + consistency scoring, `TARGET_LINE_UNCERTAIN` instead of guessing |
| `court_reference.py` | automatic calibration via `CourtBoundaryDetector` + `CourtCalibration.from_corners`, quad plausibility validation |
| `correspondence.py` | fits identity / mirror-x / mirror-y / 180-degree symmetry over paired contacts; rejects mirrored or inconsistent frames |
| `ruling.py` | signed-distance classification with combined calibration + sync + contact uncertainty; conservative two-camera fusion |
| `app.py` | orchestration, gates, session run through `DualLiveLineCaller`, audit report |

`main.py` now routes to this package. The previous single-camera processor
remains available via `python main.py --legacy` and the detailed dual CLI
(`python -m pickleball_ai.live_dual_cli`) is unchanged.

### Startup gates

```
WAITING_FOR_CAMERAS -> CAMERA_DISCOVERY -> CAMERA_INITIALIZATION
-> CAMERA_VALIDATION -> SYNCHRONIZATION -> AUTOMATIC_CALIBRATION
-> LINE_DETECTION -> GEOMETRY_VALIDATION -> READY -> RUNNING
```

`RECOVERING` covers open retries and is reachable only from initialization,
validation, sync and calibration. `ERROR` is terminal. A ruling pass is only
reached from `RUNNING`.

### Ruling geometry

* The calibration boundary is the line centre; paint spans +/- 1 in (2 in line).
* `d` is the ground-contact signed distance from the line centre, positive
  inside. `|d| <= 1 in` -> ON LINE (official IN).
* `u = sqrt(u_calibration^2 + (pre_speed * ft_per_px * skew)^2 + (0.5 * ball_radius)^2)`.
* `d - half > u` -> IN; `-d - half > u` -> OUT; otherwise UNCERTAIN.
* Two cameras: labels must agree and measured distances must agree within
  1.5 ft after symmetry alignment; otherwise UNCERTAIN with an explicit
  "mirrored or inconsistent coordinate frames" reason. No averaging of
  disagreeing views.
* Single-camera events keep the label but are flagged `single_camera: true`.

ON LINE maps to official IN in the ruling layer, preserving the existing rule.

## 3. Reused components (unmodified)

* `detection/ball_detector.py` (YOLO weights and thresholds untouched)
* `tracking/` + bounce detector and its acceptance thresholds
* `decision/landing_decision.py`, `decision/event_fusion.py`
* `evidence/bounce_replay.py` (~3 s slow motion), `evidence/decision_history.py`
* `camera/camera_manager.py`, `camera/video_capture.py`
* `calibration/court_calibration.py`, `detection/court_boundary_detector.py`
* GUI of `DualLiveLineCaller` (dual feeds, detections, contact point, history)

The court-line segmentation model from the previous phase remains
`court_segmentation.enabled: false`; the classical fallback is unchanged.

## 4. New / modified files

New:

```
src/pickleball_ai/automation/__init__.py
src/pickleball_ai/automation/state.py
src/pickleball_ai/automation/cameras.py
src/pickleball_ai/automation/sync.py
src/pickleball_ai/automation/line_detection.py
src/pickleball_ai/automation/court_reference.py
src/pickleball_ai/automation/correspondence.py
src/pickleball_ai/automation/ruling.py
src/pickleball_ai/automation/line_calibration.py
src/pickleball_ai/automation/app.py
src/pickleball_ai/geometry/monocular_contact.py
tests/ai/test_single_line_automation.py
tests/ai/test_target_line_selection.py
tools/evaluate_target_line_selection.py
data/synthetic/single_line/  (two videos, intrinsics, pose calibrations, GT)
docs/single_line_referee.md
SINGLE_LINE_AI_DEVELOPMENT_REPORT.md
```

Modified (additive):

```
main.py                      single entry point + --legacy route
tools/synth_court_video.py   camera/bounce CLI arguments plus scene effects (shadows, occluders, white distractors, paint gaps, faded paint, gain); defaults unchanged
src/pickleball_ai/automation/ruling.py   contact_ft / estimate audit fields
src/pickleball_ai/automation/app.py      ballistic per-camera fit, camera health, runtime block
src/pickleball_ai/processing/dual_camera_processor.py  CameraHealth (lost/recovered)
src/pickleball_ai/live_dual_cli.py       file/live health polling, media-time cap
```

Regenerated assets use exact synthetic geometry:

```bash
python tools/synth_court_video.py --out data/synthetic/single_line \
  --eye1 5,-11,7 --eye2 15,-11,7 \
  --target1 10,0.5,0.7 --target2 10,0.5,0.7 \
  --bounce-points "6.5,2.0;13.5,-1.0;9.95,0.06" \
  --start-point 8,7 --end-point 12,4
```

## 5. Tests and measured results

Full suite: **185 passed** (175 s on this machine; 137 pre-existing + 30 in
`tests/ai/test_single_line_automation.py` + 18 in
`tests/ai/test_target_line_selection.py`). The single-line tests cover the
state machine, camera pair selection/dedupe/waiting, identical-view detection,
sync accept/reject and physical tolerance derivation, ruling geometry, fusion
disagreement, single-camera official suppression, mid-session camera loss,
symmetry recovery, target-line selection and joint two-view correspondence,
blank-frame rejection, automatic single-line calibration (pitch recovery and
paint-strip detection), CLI flags, one recorded end-to-end session, and the
monocular ballistic contact estimator (recovery, refusal without a visible
reversal, missing-side refusal).

Recorded synthetic session (both cameras behind the same baseline y=0, pose
calibrations supplied), after the phase-2 contact fix:

| Event | GT contact (ft) | Tracker contact (ft) | Ballistic per-camera (ft) | Official | Match |
| --- | --- | --- | --- | --- | --- |
| 1 (0.55 s) | (6.5, 2.0) | (6.67, 2.73) / (6.22, 2.73) | (6.50, 1.95) / (6.56, 1.93) | IN (binocular 3-D, y=2.197) | yes |
| 2 (1.65 s) | (13.5, -1.0) | (14.00, -0.27) | (13.50, -1.05) | UNDETERMINED (camera1 diagnostic OUT, 0.96 ft outside) | safe no-call |
| 3 (2.75 s) | (9.95, 0.06) | (9.67, 0.88) | (9.97, 0.05) | UNDETERMINED (camera2 diagnostic ON LINE) | safe no-call |

Contact errors of the ballistic estimator are +0.00 to +0.02 ft in x and
-0.05 to -0.08 ft in y on this recording (ball radius 0.2 ft); the tracker
contact carried a +0.73/+0.82 ft outside bias on events 2 and 3. Event 1 is
ruled by the binocular 3-D contact (2.197 ft, +0.20 ft from GT) because both
cameras produced a paired bounce; its two per-camera ballistic estimates are
within 0.08 ft of GT and mutually consistent (spread 0.02 ft after the
per-camera fit). The binocular estimate now takes its contact instant from
the per-view hinge fit instead of the blurred triangulated-height roots,
which reduced its error from +0.235 ft to +0.197 ft. Events 2 and 3 are
officially UNDETERMINED because only one
camera's bounce detector accepted the contact — the other camera's single
candidate was rejected by the existing quadratic-fit residual gate (10 px),
which is preserved unchanged without explicit approval. Both single-view
diagnostic labels (OUT, ON LINE) match GT.

Measured performance on this development machine (CPU, YOLO imgsz 512):

* 111 frames per camera in about 12 s wall time.
* 3 fused bounce decisions, replays written for every bounce.
* Ball detector device: `auto -> cpu [CUDA unavailable; torch threads=10]`.
* PyTorch 2.10.0+cpu; CUDA not available.

The 60 fps target in the brief is **not** met on this CPU-only machine and no
60 fps claim is made.

Automatic-calibration paths implemented in this phase:

* **Four-corner auto-calibration** (`court_reference.auto_calibrate`) remains
  for cameras that see the full outer boundary.
* **Single-line self-calibration** (`line_calibration.auto_calibrate_from_line`)
  recovers camera pitch and distance from the one painted target line using a
  surveyed mount height, the 2 in line width and the court geometry. It
  measures a scale uncertainty from depth · 0.5 / paint-width-px and rejects
  the attempt when that exceeds 0.5 ft. It requires the surveyed height and a
  level mount; it cannot fix the position along the line, so binocular 3-D
  contacts are disabled for `line-self` sessions and per-camera contacts are
  fused through the verified line correspondence instead.
* On the synthetic renders the classical boundary detector does not find a
  quad; the app refuses with `AUTOMATIC CALIBRATION FAILED` rather than
  inventing a calibration, and the recorded demo uses `--cal1/--cal2`.

## 6. Blockers and limitations

1. **Only one physical camera is attached.** `python main.py --list-cameras`
   reports a single device (index 0, 1280x720). Real dual-camera behavior,
   real sync numbers, real auto-calibration and real rulings are **not
   verified**; every live-path claim above is code-complete but untested on
   physical hardware.
2. **No real ground-truth evaluation.** Synthetic results validate plumbing
   against exact synthetic contacts only. No accuracy figure is claimed for
   real footage.
3. **Automatic calibration unproven on real frames.** It reuses the existing
   classical detector, which previously auto-calibrated real sessions, but the
   new startup gate requires a detectable boundary within the first frames.
   If that fails, supply `--cal1/--cal2` from `tools/calibrate_court.py`.
4. **Software sync only.** Timestamps are paired in software; no hardware sync
   is claimed. File mode uses the shared media timeline and measures nothing.
5. **Single-camera observations never become official.** When only one camera
   produced a contact, the label is diagnostic and the official ruling is
   UNDETERMINED. The audit JSON keeps both the diagnostic label and the exact
   contact point it came from (`contact_ft`, per-camera `estimate`).
6. **GUI is reused, not redesigned.** The dual-feed window shows feeds,
   detections, contact point and history; calibration/sync/line status is
   printed on the console and written to `single_line_report.json`.
7. **`ON LINE` vs `IN` label on near-line contacts** depends on the estimated
   contact point; both map to the same official call, and near-line ambiguity
   inside the uncertainty band already becomes UNCERTAIN.
8. **Bounce detector residual gate can cost a camera.** In the recorded
   session one camera's candidate per event exceeded the existing 10 px
   quadratic-fit residual limit and was rejected, leaving a single-camera
   observation. The gate was **not changed** (no explicit approval); the
   system's response — diagnostic label plus UNDETERMINED official ruling —
   is the safe behavior.
9. **The monocular ballistic estimator needs a visible image-space reversal.**
   It refuses when the ball only approaches or recedes (strong depth motion)
   or when the silhouette-bottom path is monotone, rather than guessing. In
   those cases the tracker contact and its (larger) uncertainty stand.
10. **Binocular 3-D contact still carries a small bias.** On event 1 the
    stereo contact was +0.20 ft from GT (down from +0.235 ft after moving the
    contact instant to the per-view hinge fit) versus ±0.08 ft for the
    per-camera ballistic fit. The stereo path remains the primary two-camera
    ruling; the residual is within the reported uncertainty and is measured,
    not hidden.

## 7. Exact commands

```bash
# real session: connect two cameras, aim them at the target line
python main.py

# debug device list
python main.py --list-cameras

# recorded validation used in this report
python main.py \
  --video1 data/synthetic/single_line/camera1.mp4 \
  --video2 data/synthetic/single_line/camera2.mp4 \
  --cal1 data/synthetic/single_line/calibration_camera1.json \
  --cal2 data/synthetic/single_line/calibration_camera2.json \
  --headless

# all tests
python -m pytest

# legacy single-camera processor
python main.py --legacy --video1 some.mp4
```

## 8. Physical camera acceptance procedure (pending)

1. Connect two USB cameras. `python main.py --list-cameras` must list two
   distinct indexes; two resolutions are preferred for the best common setting.
2. Mount both cameras on one side of the court, each near an end of the target
   line, aimed along/across it; the full outer boundary must be visible at
   startup.
3. Run `python main.py`. Expect the state log to pass every gate and print the
   target line for both cameras. If it prints `WAITING FOR TWO CAMERAS`,
   `TARGET_LINE_UNCERTAIN`, `SYNCHRONIZATION REJECTED` or
   `AUTOMATIC CALIBRATION FAILED`, follow the printed reason; do not override.
4. Feed balls to land clearly IN, clearly OUT and directly on the paint.
   Verify ON LINE reports official IN.
5. Unplug one camera mid-session. Expect a `[camera] ... delivered no frame`
   line, `camera_health` marked `lost` in the report, reconnection attempts by
   the capture layer, and UNDETERMINED official rulings while the camera is
   absent; when frames resume the stream should mark `recovered`.
6. Record median/p95 sync skew and measured FPS from the console and
   `single_line_report.json`.

Acceptance is **not** complete until these steps are executed on two physical
cameras and the results are reviewed.

## 9. Critical validation phase (second pass, 2026-12-03)

This section records the follow-up work requested after the first pass:
validation of the contact point, two-camera evidence enforcement, physically
derived sync, two-view line correspondence, automatic single-line calibration,
camera-failure handling and the development report.

### 9.1 Contact-point error (the 0.82 ft ON LINE miss)

**Problem.** On the recorded synthetic session the ON LINE contact (GT y=0.06)
was reported 0.82 ft *inside* the paint edge (y=0.88), and the OUT contact was
0.73 ft *inside* its GT line.

**Root cause (two independent contributions).**

1. The bounce detector reports the contact as the vertex of a parabola fitted
   to the ball centre plus the fitted apparent radius. The parabola vertex
   sits 11-15 px above the true silhouette bottom at ground contact because
   the drop is not symmetric within a 7-sample window and the radius/centre
   pairs near contact are blurred.
2. The tracker contact then maps that vertex+radius pixel through the
   camera-pose ray at height `r + radius` (0.4 ft above the floor). Evaluating
   a point 0.4 ft above the floor from a low, oblique camera moves the ground
   projection away from the camera by a further fraction of a foot.

Both biases push an impact *away from the camera* along the ground plane,
which on these shots means *inside* the court.

**Change.** New module `src/pickleball_ai/geometry/monocular_contact.py`:

* Contact **time** from a joint u/v hinge fit
  `p(t) = a + b t + c max(0, t - t0)`, minimising the combined pixel residual;
  the hinge exists only when the image path genuinely reverses vertically.
* Contact **point** from the ball-centre ray intersected with the plane at
  height z = ball radius (`_ray_height_point`), which removes the
  centre-at-radius double count.
* Refusals, not guesses: no pre/post samples, no vertical reversal
  (approaching/receding balls with strong depth motion), monotone
  silhouette-bottom path, poor residual, too far from the bounce hint.
* A ground-touch fallback (interior silhouette-bottom maximum through the
  ground homography) for near-vertical slow shots, with a larger bias term.
* Bias allowances (`HINGE_BIAS_FT = 0.10`, `TOUCH_BIAS_FT = 0.20`) enter the
  per-camera uncertainty in quadrature; the tracker uncertainty is kept as a
  floor (`max(tracker, ballistic)`).
* The binocular estimator (`geometry/stereo_contact.py`) now takes its contact
  instant from the per-view hinge fits when both views produce one, instead
  of the roots of the triangulated-height model, which are biased by the
  blurred contact frames. The height-root model remains the fallback.

**No threshold change.** `ON`, `IN`, `OUT` bands, the 2 in line width, the
bounce detector parameters and the ball radius are unchanged. The improvement
comes from the estimator, not from redefining the line.

**Before/after on the recorded session** (u = x, v = y in court feet):

| Event | GT | Tracker error (x, y) | Ballistic error (x, y) | Diagnostic label |
| --- | --- | --- | --- | --- |
| 1 cam1 | (6.50, 2.00) | (+0.17, +0.73) | (0.00, -0.05) | IN |
| 1 cam2 | (6.50, 2.00) | (-0.28, +0.73) | (+0.06, -0.08) | IN |
| 2 cam1 | (13.50, -1.00) | (+0.50, +0.73) | (0.00, -0.05) | OUT (0.96 ft outside) |
| 3 cam2 | (9.95, 0.06) | (-0.28, +0.82) | (+0.02, -0.01) | ON LINE |

Per-camera uncertainty on these events is 0.20-0.23 ft (pixel term,
calibration term, sync term and estimator bias). Event 3 is now correctly a
paint contact; the official result is UNDETERMINED only because event 3 has a
single camera (see 9.2).

**Controlled near-boundary tests added**
(`tests/ai/test_single_line_automation.py`):

* `test_monocular_ballistic_contact_recovers_known_contact` — parametrised
  contacts at 1.5 / 0.0 / -0.8 ft, physical rebound with gravity: contact
  time within 10 ms, |y error| < 0.15 ft, |x error| < 0.05 ft, RMS < 4 px.
* `test_monocular_contact_refuses_without_visible_reversal` — approaching and
  receding balls (vy = ±12) return `None`.
* `test_monocular_contact_requires_samples_on_both_sides` — early-only
  window, empty input and a homography-only calibration return `None`.
* Existing `test_stereo_contact_removes_monocular_bias`,
  `test_stereo_contact_decides_on_line_near_boundary` and
  `test_near_boundary_band_is_explicit` remain green.

### 9.2 Two-camera evidence

* `fuse_camera_rulings` returns official UNCERTAIN for a single camera, keeps
  the single-view label only as `diagnostic_label`, and now records the exact
  point the diagnostic came from (`contact_ft`) and the per-camera estimator
  (`estimate: tracker | monocular-ballistic`) in the audit JSON.
* The recorded-session test asserts the invariant directly: every official
  IN/OUT has two distinct cameras; every `single_camera` ruling is
  UNCERTAIN; single-view diagnostics use the ballistic estimate.
* `test_mid_session_camera_loss_suspends_official_rulings` truncates one
  recording at 70 frames, runs the full app and asserts that the lost camera
  is reported (`camera_health.camera2.lost`, limitation text), never
  contributes to an official label, and that all later single-camera events
  are UNDETERMINED.

### 9.3 Camera failure and recovery

* New `CameraHealth` (in `processing/dual_camera_processor.py`) tracks lost /
  recovered state, the loss time and the reason.
* File mode: a source that ends while the other still produces frames is
  marked lost (`source ended while the other camera ran`) — a truncated or
  crashed file is treated as a camera failure, not as a shorter court.
* Live mode: both the processor and the dual CLI poll `frames_read`; no new
  frame for 2 s marks the camera lost and prints a `[camera]` warning. The
  capture layer already retries/reopens the device; when frames resume the
  camera is marked `recovered`.
* The report now contains `camera_health` and a matching limitation entry;
  `runtime` carries per-camera capture status (frames read, EOF, reconnects).
* Rulings are never suspended globally and never forced: the remaining camera
  keeps processing, its observations are diagnostic, and official labels stay
  UNDETERMINED until both cameras contribute again.

### 9.4 Synchronization

* File mode uses the shared media timeline; the report states this and shows
  `ruling_tolerance_s` with its physical derivation.
* The ruling tolerance is derived from geometry, not vibes: half the line
  width (1.0 in = 0.0833 ft) at a design ball speed of 45 ft/s gives **1.9 ms**
  pairing tolerance for a contact-accurate call. The per-event sync gate
  recomputes the required tolerance from that event's own measured speed.
* Live mode uses `SyncMonitor` over timestamp pairs (median/p95/max skew);
  hardware sync is not claimed and cannot be measured without two physical
  cameras. Capture FPS is measured per camera and written to the report.

### 9.5 Target-line identification in both views

* `select_joint_target_lines` evaluates each camera's white-paint candidates,
  identifies the same physical line by court-frame name and calibrated paint
  offset, and rejects the pair when the two views point at different lines or
  the match is ambiguous.
* The report records the symmetry, paint offsets in pixels and the reason.
  On the recorded session both cameras select `baseline y=0` with paint
  offsets +0.34 / +0.32 px (identity symmetry), i.e. the calibrated line sits
  on the paint, not beside it.
* `fit_camera_correspondence` independently checks the per-camera contact
  frames (identity / mirror-x / mirror-y / 180°) and the ruling layer refuses
  to fuse when the line correspondence and the contact correspondence
  disagree.

### 9.6 Automatic single-line calibration

* Implemented in `automation/line_calibration.py`: pitch from the projected
  paint line, distance from its width and image scale given a surveyed mount
  height, homography plus pose, then a *measured* scale-uncertainty gate
  (depth · 0.5 / paint-width px ≤ 0.5 ft). Degenerate or ambiguous geometry is
  rejected with an explicit reason.
* Tests: `test_single_line_calibration_recovers_known_pitch` (6 ft height,
  6 ft stand-off), `test_detect_paint_line_on_projected_strip` (pitch ±2°,
  scale uncertainty < 0.5 ft, reprojection < 20 px), and
  `test_single_line_calibration_requires_surveyed_height`.
* Physical information still required and documented to the user: camera
  intrinsics per camera, a level mount, the surveyed mount height, the 2 in
  painted line, and either the full boundary or a paint strip at least
  ~11 px wide (equivalently scale uncertainty ≤ 0.5 ft). Without these the
  app refuses; it never fabricates a calibration.

### 9.7 One-action operation

* Normal operation is `python main.py`: both cameras are discovered, sync is
  measured, calibration and the target line are automatic, and rulings start
  without any operator input.
* `--cal1/--cal2` remain optional debug inputs; they are not required by the
  automatic path. No camera/line selection, no point clicking, no JSON edit
  and no manual sync is part of normal operation.
* The app is not claimed to be fully automatic on real hardware until the
  physical acceptance procedure above is executed: automatic calibration is
  implemented and unit-tested, but only synthetic and previous classical
  sessions exercise it on real imagery.


## 10. Automatic single-line target selection (third pass, 2026-12-03)

Scope: exactly one physical painted line per camera, selected from image
evidence, with no physical camera, no manual line drawing, no coordinate entry
and no calibration JSON. Full-court detection was not attempted.

### 10.1 Selection pipeline

The previous selector ranked projected boundaries by camera proximity and
image-centre proximity. It was replaced because proximity alone cannot tell
paint from a white distractor and it never said "uncertain". The current
pipeline in `automation/line_detection.py`:

1. **Paint candidates.** Adaptive threshold (Gaussian, 41 px block, -10
   offset) AND low HSV saturation AND brightness; Hough segments; clustering
   by angle/perpendicular distance; bidirectional tracing with a 1x5
   morphological close so antialiasing and 1-3 px holes count as continuity.
2. **Per-candidate measurements.** Coverage, longest gap ratio, straightness,
   painted width and edge contrast. Straightness is the RMS wander of the
   paint centroid across cross-sections (not the distance of all white pixels
   from a fitted line), so a thick but straight line is not called curved.
   Edge contrast is the strongest gradient within +/-2 px of the predicted
   paint edge, which tolerates quantised width/centroid estimates.
3. **Hard rejection.** Too short, coverage < 0.55, gap > 0.30, straightness
   > 1.5 px, width outside 0.8-25 px, or edge contrast < 5. Rejected
   candidates stay in the diagnostics with the reason.
4. **Association.** A candidate may only stand for one of the four outer
   boundaries projected from the calibration: perpendicular offset <= 6 px,
   angle <= 10 degrees, painted span >= 40% of the visible projected boundary,
   and the observed midpoint within 0.13 of the image diagonal from the view
   centre. A white object that is not a court boundary fails this step and is
   rejected, not selected.
5. **Selection.** Score = 0.50 * paint quality + 0.30 * aim + 0.20 *
   geometric consistency. Two *different* physical lines within 0.06
   (single view) or 0.04 (joint) produce `TARGET_LINE_UNCERTAIN`. Joint
   selection also requires a court symmetry (identity / mirror-x / mirror-y /
   180 degrees) to map one view's line onto the other's and checks that the
   calibrated line is within 3 px of the paint in both views.

Ground truth is not an input: the API receives frames and calibrations only.
`Scene.expected` is consumed exclusively by the evaluation harness.

### 10.2 Synthetic evaluation

Command:

```bash
python tools/evaluate_target_line_selection.py --out output/target_line_eval
```

The suite renders four target lines (both baselines, both sidelines) under
eight conditions (clean, shadow, occluded, broken paint, faded paint, low
light, white distractors, wider perspective rig), one scene per
target/condition, plus two scenes with the target paint fully erased. Each
scene uses two cameras on the same rig, exact rendering pose as calibration,
960x540, and is scored jointly. Diagnostics (`camera1/2_frame.png`,
`camera1/2_diagnostics.png`) show every candidate, its rejection reason, the
selected line and the selection score.

| Condition | Scenes | Correct | False selection | Uncertain | Missed |
| --- | --- | --- | --- | --- | --- |
| clean | 4 | 4 | 0 | 0 | 0 |
| shadow | 4 | 4 | 0 | 0 | 0 |
| occluded | 4 | 4 | 0 | 0 | 0 |
| broken paint | 4 | 4 | 0 | 0 | 0 |
| faded paint | 4 | 4 | 0 | 0 | 0 |
| low light (gain 0.60) | 4 | 4 | 0 | 0 | 0 |
| white distractors | 4 | 4 | 0 | 0 | 0 |
| perspective | 4 | 4 | 0 | 0 | 0 |
| **All target scenes** | **32** | **32** | **0** | **0** | **0** |
| target erased | 2 | 2 | 0 | 2 | n/a |

Mean joint selection score: 0.69 (clean 0.71, occluded 0.60, broken paint
0.61, faded 0.73, low light 0.74, shadow 0.70, distractors 0.72, perspective
0.72). Per target: baseline y=0 8/8, baseline y=max 8/8, sideline x=0 8/8,
sideline x=max 8/8. The two erased-paint scenes report
`TARGET_LINE_UNCERTAIN` in both views and select nothing; no substituted line
was produced.

Interpretation of the earlier near-misses that motivated tuning: fragmented
traces of the same line (e.g. a shadow splitting a line) were being scored as
separate boundaries, and contrast sampled from a traced centreline that sat
1-3 px off the paint could fall below the gate on faded/low-light scenes.
Those cases are now handled by the centroid-based straightness, the
centroid-relative edge probe, and the midpoint/span gates; the fix was
verified by re-running the failing scenes individually before the full suite.

### 10.3 Two-view compatibility

Every evaluation scene selects the same named physical line in both views
through the identity symmetry, with sub-pixel paint offsets. The joint
selector still refuses when the two views cannot be related by a court
symmetry or when the calibrated line and the paint disagree by more than 3 px.
This is synthetic two-view consistency, **not** real stereo calibration:
camera poses are the exact rendering poses and no physical-camera accuracy is
claimed.

### 10.4 Remaining limitations

1. All numbers above are synthetic. No real-camera target-line accuracy is
   claimed; physical validation remains pending (section 8).
2. Calibration is ideal (exact rendering pose). Real intrinsics/pose errors
   will shift the projected boundaries and can move a candidate across the
   6 px association or 3 px paint-offset gates.
3. The aim gate assumes both operators deliberately point the same line near
   the view centre. A line far off-centre is treated as not being the target,
   even if it is the nearest painted line. That is intentional, but it means
   the system cannot select a target the operators did not aim at.
4. The evaluation covers end-view and side-view rigs with two perspective
   variants; extreme grazing angles, heavy motion blur and strong glare are
   not represented.
5. The detector is classical (no learned line model). Under conditions where
   the paint mask itself disappears (deep shadow over most of the line,
   severe overexposure) it will report uncertain rather than invent a line;
   the synthetic shadow/low-light cases remain detectable, but that does not
   guarantee real-world robustness.
6. Only the target line is selected. Other court lines, kitchen lines and
   non-court white objects are used only as rejected candidates; they are not
   mapped or ruled on.

## 11. Automatic camera discovery and selection (fourth pass, 2026-12-03)

`python main.py` now selects its own cameras. `automation/camera_selection.py`
reads the Windows PnP inventory (`Get-PnpDevice` + `Get-PnpDeviceProperty`:
`LocationPaths`, `LocationInfo`, `BusReportedDeviceDesc`, `Service`), classifies
each device as `builtin` / `usb` / `unknown`, probes the OpenCV capture indexes
and applies the required rules:

| CASE | Connected cameras | Selection | Mode |
| --- | --- | --- | --- |
| 1 | no external USB camera | built-in webcam as camera1 | `SINGLE_CAMERA_DIAGNOSTIC` |
| 2 | one external USB camera | camera1 built-in, camera2 USB | dual-camera |
| 3 | two or more USB cameras | camera1/camera2 = two USB cameras, built-in excluded | dual-camera |

Identity is PnP metadata first: an ACPI location path marks the built-in webcam
(0.95 confidence), name hints and USB instance paths are fallbacks. OpenCV only
exposes integer indexes, so the PnP-device -> index mapping is learned when a
camera first answers and persisted in `output/camera_state.json`. In CASE 3 a
learned verified built-in index is skipped during probing, so the laptop webcam
is not opened even briefly. If the probe returns fewer devices than PnP
promised, selection waits and prints the blocker; it never relabels the
built-in webcam as a USB camera and never opens one physical camera twice.

Single-camera diagnostic mode reuses the existing `CameraPipeline` (detector,
tracker, bounce detection) with two-camera auto calibration disabled, shows a
`SINGLE-CAMERA DIAGNOSTIC MODE / OFFICIAL RULING: UNDETERMINED` HUD banner, and
writes `single_line_report.json` with `official_ruling = UNDETERMINED`. A PnP
inventory change during a session stops it, releases every capture handle and
exits with code 7; `main()` rediscovers and replans (up to 20 restarts).

Tests (`tests/ai/test_camera_selection.py`, 31 passed):

* Simulated (mocked PnP inventory + capture probe): CASE A single diagnostic,
  CASE B role assignment, CASE C built-in exclusion and distinct indexes, learned
  binding persistence, probe skipping of the verified built-in index, re-probe
  fallback when USB devices are missing, refusing when cameras are missing.
* Real hardware: one Windows PnP classification test (skip elsewhere) and one
  subprocess single-file diagnostic session that produced 81 frames,
  36 detections, 1 bounce; its decision event is `UNDETERMINED`.
* Live hardware check on this machine (one built-in webcam, no USB): CASE 1
  selected "HP TrueVision HD Camera" at index 0 and ran single-camera
  diagnostic mode, exit 0, report `official_ruling = UNDETERMINED`. CASE 2/3
  live were not available on this machine and remain simulated only.

Limitations of USB camera identification:

1. On Windows, OpenCV cannot open a capture device by PnP name, and the probe
   cannot prove which integer index is which USB camera on a fresh machine.
   CASE 2/3 then select by learned bindings and resolution and print a
   "verify names with --list-cameras" note; `--camera1/--camera2` force indexes.
2. Capability probing briefly opens each non-skipped index once before
   selection. A learned verified built-in index is skipped in CASE 3, but the
   very first CASE 3 run on a machine has no learned binding yet.
3. If a learned built-in index is stale (the same camera now enumerates at a
   different index), selection waits and asks for `--camera1/--camera2` or for
   `output/camera_state.json` to be deleted instead of guessing.

## 12. iPhone cameras through iVCam (fifth pass, 2026-12-04)

Two iPhones stream through the e2eSoft iVCam Windows app. Device names
containing `e2eSoft iVCam` are classified `ivcam` (0.85 confidence, PnP USB
metadata fallback 0.70). With two or more distinct iVCam devices they take
priority: the two feeds are chosen by learned binding, else by resolution with
a later-index tie-break (Windows enumerates the built-in first), and the
built-in webcam is excluded and not opened.

An iVCam instance without a connected phone still exposes an index that opens
but shows a black or flickering placeholder. `camera/feed_validation.py`
therefore takes more than `isOpened()`: 12 frames read, >= 6 with stable
dimensions >= 64x64, *black* only when the 99th-percentile brightness of every
sampled frame is <= 8/255 (a sparse-logo placeholder still counts as black, a
dark textured scene passes), *frozen* only when consecutive frames are
pixel-identical, and two planned feeds are rejected as one view when their
sampled gray images differ by <= 1.0 on 3 of the last 8 paired frames. The
same rules re-run after every (re)connect through a `StreamWatchdog` inside
`CameraStream`; a failed probe closes the capture and reconnects. A rejected
planned feed is excluded by PnP identity and index, selection re-runs and
probes the built-in index again; one remaining iVCam degrades to the built-in
webcam plus that iVCam (CASE 2). A forced `--camera1/--camera2` feed that fails
validation aborts instead of being substituted.

Tests (`tests/ai/test_feed_validation.py` + additions in
`tests/ai/test_camera_selection.py`, 50 tests in the two files):

* Mocked frames/sources: black, flickering black with a sparse logo, dark
  noisy accepted, frozen, too few/inconsistent frames; `validate_feed` on
  never-opens; `validate_pair` independent vs duplicate vs one black feed;
  watchdog black probe, runtime black streak, frozen probe; `CameraStream`
  reconnect after a black watchdog trip; `VideoSource` disconnect -> reconnect
  callback.
* Simulated selection: two iVCams choose {1,2} and exclude the built-in;
  one iVCam + built-in -> CASE 2; USB + iVCam -> CASE 3; rejected identity or
  index -> CASE 2 fallback (including the learnt-builtin + placeholder shape);
  a rejection disables built-in probe skipping.
* Real hardware on this machine (two phones connected): PnP showed three
  `e2eSoft iVCam` devices plus the built-in; OpenCV exposed 0 (1280x720,
  built-in, learned), 1 and 2 (1280x720, iVCam phones) and 3 (640x480, the
  flickering idle placeholder). Selection chose indexes 1 and 2, built-in
  excluded; the placeholder index was rejected by frame validation. A live
  run passed camera validation and synchronization (median 0 ms, p95 0 ms)
  and stopped only at calibration because no court boundary was in view.
  These are camera-integration observations, not ruling accuracy.

Launch (PowerShell), with both phone connections running in iVCam:

```powershell
Set-Location C:\Users\HP\Documents\Qoder\Pickleball-AI-GitHub
python main.py
# inspect what is detected, without starting the referee:
python main.py --list-cameras
```

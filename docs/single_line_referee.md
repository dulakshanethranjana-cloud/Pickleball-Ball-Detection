# Automatic two-camera single-line referee

`python main.py` is the only entry point. Connect the cameras, aim them at the
same painted line and launch; selection and calibration are automatic:

```
WAITING_FOR_CAMERAS -> CAMERA_DISCOVERY -> CAMERA_INITIALIZATION
-> CAMERA_VALIDATION -> SYNCHRONIZATION -> AUTOMATIC_CALIBRATION
-> LINE_DETECTION -> GEOMETRY_VALIDATION -> READY -> RUNNING
```

With only one camera the state machine inserts `SINGLE_CAMERA_DIAGNOSTIC`
between CAMERA_VALIDATION and RUNNING instead of the two-camera gates:

```
... -> CAMERA_VALIDATION -> SINGLE_CAMERA_DIAGNOSTIC -> RUNNING
```

A ruling is only produced after every gate passed. Any failure prints the
blocking reason and writes `single_line_report.json` in the session directory.

## Automatic camera selection

`automation/camera_selection.py` reads the Windows PnP camera inventory and the
OpenCV index probe and applies these rules on every start:

| CASE | Connected cameras | Selection | Mode |
| --- | --- | --- | --- |
| 1 | no external USB camera | built-in laptop webcam as camera1 | single-camera diagnostic |
| 2 | one external USB camera | camera1 = built-in webcam, camera2 = USB camera | dual-camera |
| 3 | two or more external USB cameras | camera1/camera2 = two USB cameras; built-in webcam is not selected or opened | dual-camera |

The built-in webcam is recognised from the ACPI location path in its PnP
properties (e.g. `ACPI(_SB_)#ACPI(PC00)#ACPI(XHCI)...`) with a name-hint
fallback ("integrated", "TrueVision", "front camera", ...). USB cameras are
recognised from USB PnP metadata and vendor name hints. Devices that cannot be
classified are reported as `unknown` instead of being guessed.

Because OpenCV only exposes integer capture indexes, the mapping from PnP
device to capture index is learned the first time a camera answers, and stored
in `output/camera_state.json`. Later runs reuse a verified binding: in CASE 3
the learned built-in index is skipped during probing, so the laptop webcam is
not opened even for a capability check. If a probe shows fewer devices than the
PnP inventory promised, selection waits and prints the blocker instead of
re-labelling the built-in webcam as a USB camera.

### iPhone cameras through iVCam

Windows camera devices whose name contains `e2eSoft iVCam` are classified as
`ivcam` (a virtual external camera). When two or more are present they take
priority: the two highest-resolution iVCam capture indexes are selected and the
built-in webcam is excluded (and not opened when its learned index is known).
With one iVCam device the built-in webcam plus that feed run in dual mode; a
mixed pair of one USB camera and one iVCam camera is also accepted as the two
external cameras. `--list-cameras` prints each device name, kind, confidence
and the resulting plan.

An iVCam instance without a connected phone still exposes a capture index that
opens but shows a black or frozen placeholder. That feed is rejected by frame
validation, the index and PnP device are excluded, and selection re-runs with
the remaining cameras. On the tested driver each phone exposed a 1280x720
endpoint while the idle placeholder opened at 640x480; resolution plus frame
validation separated them.

### Frame validation: opened is not enough

`camera/feed_validation.py` refuses a camera that opens but does not deliver a
usable image:

* at least 6 of 12 frames must arrive with stable dimensions >= 64x64;
* a feed is *black* only when the 99th-percentile brightness of every sampled
  frame is <= 8/255 (a black placeholder with a sparse bright logo is still
  caught, while a dark but textured scene passes);
* a feed is *frozen* only when consecutive frames are pixel-identical;
* a dual plan is rejected when the two feeds are near-identical (the same view
  delivered under two indexes).

The same rules run continuously: every live stream carries a watchdog that
re-probes the first 8 frames after each (re)connect and forces a reconnect when
a feed comes back black or frozen. A rejected planned feed is never silently
replaced by another camera; the plan is recomputed without it, probing the
built-in capture index again. If that leaves one iVCam or USB camera, selection
degrades to the built-in webcam plus that camera (CASE 2); if fewer than two
valid independent feeds remain, the session cannot issue official rulings
(single-camera diagnostic mode or an explicit camera-selection failure).

Identity limits (documented, not hidden):

* OpenCV cannot open a camera by PnP name on this stack, so a *fresh* machine
  cannot prove which capture index belongs to which USB camera. CASE 2/3 then
  select by learned bindings and resolution, and print
  `verify names with --list-cameras or pass --camera1/--camera2 if they are swapped`.
* `--list-cameras` prints the PnP inventory (name, kind, confidence, reason),
  the OpenCV devices and the resulting plan.
* `--camera1/--camera2` force capture indexes when names and indexes are known
  to be swapped. Indexes are always distinct; the same physical camera is never
  selected twice.
* Deleting `output/camera_state.json` forgets the learned bindings.

Single-camera diagnostic mode runs the existing `CameraPipeline`
(detector, tracker, bounce detection) on one feed with automatic two-camera
calibration disabled. The HUD shows a
`SINGLE-CAMERA DIAGNOSTIC MODE / OFFICIAL RULING: UNDETERMINED` banner, and
every decision is written with `official_ruling = UNDETERMINED`. A single
camera never issues an official ruling.

When the PnP inventory changes while a session is running (a camera is plugged
or unplugged, or its driver state changes), the session stops, releases every
capture handle and exits with code `7` (restart); `main()` rediscovers and
replans automatically (up to 20 restarts).

## What is automatic

| Stage | Implementation | Gate behavior |
| --- | --- | --- |
| Camera selection | `automation/camera_selection.py`: PnP kind + learned index bindings + resolution, CASE 1/2/3 rules above | waits with the detected/selected names and the blocker; never substitutes an unrelated camera |
| Camera discovery | `automation/cameras.py` probes indexes, keeps the highest resolution per index, never returns the same index twice | prints `WAITING FOR TWO CAMERAS` and keeps polling; optional `--wait-seconds` timeout |
| Camera validation | each source must deliver frames; live frames from both sources are correlated to reject two references to one physical view | `CAMERA VALIDATION FAILED` |
| Software sync | `automation/sync.py` pairs capture timestamps, reports median/p95 skew in ms | pairs above `decision.max_sync_gap_s` (300 ms) are rejected, p95 must stay under tolerance |
| Target line | `automation/line_detection.py` measures paint coverage, gap, straightness, width and edge contrast, associates candidates with the four projected outer boundaries, then scores quality + aim + consistency; two different lines close in score are uncertain | ambiguous or unpainted line -> `TARGET_LINE_UNCERTAIN`; a candidate that is not a court boundary is rejected, not selected |
| Calibration | `automation/court_reference.py` (full boundary) or `automation/line_calibration.py` (the single painted line with a surveyed mount height); `--cal1/--cal2` accept known files | degenerate quads, missing surveyed height, or paint narrower than the scale gate rejected |
| Cross-camera correspondence | `automation/correspondence.py` fits a rectangle symmetry over paired contacts; the target line itself is matched by court name and paint offset | no fit -> mirrored/inconsistent coordinates, fusion rejected |
| Ruling | `automation/ruling.py` classifies the ground-contact point against the 2 in painted band with a combined uncertainty; per-camera contacts are refined with the ballistic ground-contact estimator | near-line calls inside the uncertainty band are `UNCERTAIN`; a single camera is diagnostic only |
| Camera health | `CameraHealth` marks a camera lost when no frame arrives for 2 s (live) or its source ends early (files); capture keeps retrying | while a camera is lost, official rulings are `UNDETERMINED`; `camera_health` and a limitation are written to the report |
| Evidence / replay | unchanged `EvidenceWriter` and history; ~3 s slow-motion replays per bounce | one replay per camera per bounce |

ON LINE is always reported as official IN. A normal ruling needs ground contact
in both cameras; a single-camera observation is shown as a diagnostic label
and never becomes official.

## Exact commands

```bash
# real two-camera session (the only user actions are connecting cameras)
python main.py

# two iPhones streaming through the iVCam Windows app: start both phone
# connections first, then launch; iVCam feeds are detected and preferred
python main.py

# debug: what does the machine see?
python main.py --list-cameras

# recorded/synthetic validation (no cameras attached)
python main.py \
  --video1 data/synthetic/single_line/camera1.mp4 \
  --video2 data/synthetic/single_line/camera2.mp4 \
  --cal1   data/synthetic/single_line/calibration_camera1.json \
  --cal2   data/synthetic/single_line/calibration_camera2.json \
  --headless

# tests
python -m pytest
```

Exit codes: `0` ok, `2` config, `3` calibration, `4` target line, `5` cameras,
`6` synchronization, `7` camera configuration changed (restart), `1` runtime
error.

## Physical camera setup

1. Mount both cameras on the same side of the court, one near each end of the
   target line, aimed at it (the line should cross the lower-middle of both
   views). Mount them level; the single-line calibration assumes a level
   mount and a surveyed height.
2. The full outer court boundary must be visible in both views during startup
   for four-corner automatic calibration. If only the target line is visible,
   set the surveyed `mount_height_ft` for each camera in `config/settings.yaml`
   so the single-line self-calibration can run; it needs the paint to be at
   least ~11 px wide (scale uncertainty <= 0.5 ft).
3. If automatic calibration reports a failure, reposition so the four corners
   are visible, or pass `--cal1/--cal2` from `tools/calibrate_court.py`.
4. Unplugging a camera after startup is handled by the existing capture
   recovery. The camera is marked lost in `camera_health`, reconnection is
   retried, and official rulings are `UNDETERMINED` until both cameras
   contribute again; there is no crash and no forced call.

Software sync is measured, never claimed as hardware sync. Keep both cameras on
the same USB controller and pause motion during the sync measurement for the
tightest numbers.

## Known limitation

Automatic target-line selection assumes the operators aim both cameras at the
same line, and that the line passes near each view centre (within about 13% of
the image diagonal). A line far off-centre is treated as not being the target;
if the two views highlight different lines, the geometry gate rejects the
target and no ruling is produced - that is intentional. Selection is validated
on synthetic scenes only: 32/32 target scenes across shadows, occlusion,
broken/faded paint, low light, distractors and perspective, and both
erased-paint scenes correctly report `TARGET_LINE_UNCERTAIN`. These are
synthetic selection numbers with ideal pose calibration, not real-camera
accuracy.

A bounce that only one camera's bounce detector accepts is reported with a
diagnostic label and an `UNDETERMINED` official ruling, even when the
diagnostic label looks decisive; the system never turns a single viewpoint
into an official call.

See `SINGLE_LINE_AI_DEVELOPMENT_REPORT.md` for measured results and blockers.

# Final system status

Audit date: 2026-12-02. Scope: the existing monocular/dual-camera pipeline in
this repository measured against the final referee objective — detect, track,
find the court, find the **first** ground contact, estimate the landing point,
call IN / OUT / ON / UNCERTAIN and present evidence.

Legend used below:

- **Verified** — exercised by a command or test in this repository; exact
  result is quoted.
- **Synthetic** — only proven on generated fixtures, not real footage.
- **Unverified** — code exists but has no evidence for the stated behaviour.
- **Manual labels / real camera required** — cannot be closed with the current
  public clips; needs human annotation or a physical rig.

No real-world accuracy figure is claimed anywhere. The three public clips
(`data/public/good_pickleball/videos/`) have no ground-truth labels.

## 1. Already implemented

| Capability | Where | Status / evidence |
| --- | --- | --- |
| Ball detection, deployment weights | `src/pickleball_ai/detection/ball_detector.py`, `models/pickleball_yolov8n.pt` | Verified to load and run on all clips. Synthetic fixture tests. Real-footage recall **unmeasured** (no labels). |
| Continuous tracking and weak-detection recovery | `src/pickleball_ai/detection/ball_detector.py`, `tracking/ball_tracker.py` | Kalman coasting covers undetected frames. **Added this pass**: two-tier confidence; weak boxes in [`recovery_conf`, `conf`) can only extend an already confirmed track inside `recovery_gate_px`, and an unmatched weak box never starts a track. Unit tests `tests/ai/test_tracker_recovery.py`. On the three public clips: 175 strong + 386 recovery detections over 789 frames. |
| Bounce candidate detection (multi-frame parabola fit, not a single-frame drop) | `src/pickleball_ai/tracking/bounce_detector.py` | **Rewritten this pass**: fitted apex over the last 40 samples, falling/rising branch, speed and energy gates, fit residual, vertex-in-window, duplicate suppression (0.30 s), and constrained gap bridging (<= 0.25 s, apex inside the largest gap and not above any sample). Synthetic tests and per-run candidate/rejection stats. |
| Phase classification (first contact / subsequent / rolling / stopped) | `src/pickleball_ai/tracking/bounce_phases.py`, `geometry/contact_point_estimator.py` | Unit tests (`test_bounce_phases.py`). Only first-contact candidates are scored downstream. |
| Court boundary auto-detection | `src/pickleball_ai/detection/court_boundary_detector.py` | **Rewritten this pass**: white-line mask → merged line families → quadrilateral enumeration → centre-line homography validation. 15/15 real diagnostic frames detected, score 0.885–0.911, centre-line alignment 0.93–1.00, 129–255 ms/frame on CPU. `tests/ai/test_court_boundary_detector.py` (5 tests) passes. |
| Stable auto-calibration | `calibration/auto_calibration.py`, `processing/dual_camera_processor.py` | Adopted on all three public clips (`source: auto-boundary`), corners stable and geometrically consistent. Rejects half-court and clutter (tests). |
| Physical court model / geometry | `geometry/court_geometry.py`, `calibration/court_calibration.py` | 20 × 44 ft court, 2 in lines, kitchen, centre line; homography and optional pose path. |
| Landing/contact estimation | `geometry/contact_point_estimator.py`, `calibration/court_calibration.py` | Homography path maps the lowest ball pixel to the ground plane. Monocular uncertainty ≈ 0.97 ft on `demo2`; **not** a measured error. Binocular ballistic path exists for paired cameras. |
| IN / OUT / ON / UNCERTAIN decision engine | `decision/landing_decision.py` | Synthetic 3/3 technical and official cases. ON is officially IN. Public clips (model output, no ground truth): 5 confirmed bounces -> 3 OUT, 2 UNCERTAIN. |
| Annotated live overlay | `live_cli.py` (`_compose`, `_draw_panel`) | Boundary polygon, detection boxes + confidence, track circle + velocity arrow + recent trajectory trail (last 30 samples), contact cross, decision/score/uncertainty panel. Frame number and timestamp added to the panel this pass. |
| Dual-camera live window with one unified decision | `live_dual_cli.py`, `run_live_dual.py`, `docs/live_dual_line_caller.md` | **Added this pass.** Both feeds are processed simultaneously and fused into one IN / OUT / ON / UNCERTAIN panel; per-camera final calls are never shown. Shows court boundary, detections, tracks, contact cross, sync delta, per-camera FPS/confidence/skipped frames, CPU/RAM when available, and opens the latest slow-motion replay with pause/frame-step. Verified by `tests/ai/test_live_dual_line_caller.py` on the synthetic dual fixture: 3/3 bounces, both cameras in every decision, official IN / IN / OUT, both stills and both replays present. Synthetic only. |
| Evidence per decision | `evidence/bounce_replay.py`, `evidence/frame_recorder.py` | Per bounce: **original** contact still, **annotated** still (boundary, ball bbox + centre, trajectory trail, ground-contact cross, landing coordinates, frame + timestamp), 3 s slow-motion replay (1.5 s each side, 3×), `event.json`. |
| Structured decision records | `evidence/decision_history.py`, `live_cli.py` | `bounce_decisions.json` + `session_summary.json`. This pass fixed stale metadata: the JSON now records the calibration actually used (`"calibration": {..."source": "auto-boundary"...}`) even when it is adopted mid-session. |
| Manual annotation + evaluation workflow | `tools/annotate_video.py`, `tools/evaluate_annotations.py`, `annotation/`, `evaluation/` | Implemented in a previous pass; unit tests pass. No reviewed labels exist yet. |
| Synthetic end-to-end and dual-camera fixtures | `tools/run_synthetic_e2e.py`, `tests/ai/test_synthetic_e2e.py`, `test_stereo_contact.py` | Pass in the suite. Synthetic only. |

Deployment weights were not modified: `models/pickleball_yolov8n.pt` remains the
6,218,986-byte model used by `config/settings.yaml`. Candidate models
(`pickleball_yolov8n_ft2.pt`, `_broadcast.pt`, the pre-restore backup) are
unused by the pipeline.

## 2. Incomplete features

| Feature | What is missing |
| --- | --- |
| Court-line segmentation calibration | Code path exists (`segmentation/court_line_segmenter.py`, `court_line_geometry.py`, `calibration/segmentation_calibration.py`) but `models/court_lines_best.pt` is not present and `court_segmentation.enabled: false`. The classical detector is the active fallback. |
| Stereo landing refinement on real footage | `geometry/stereo_contact.py` is tested only on the synthetic dual fixture. No synchronized real two-camera session has been captured. |
| Pose-based contact | Supported when intrinsics + rotation/translation exist (`CourtCalibration.has_pose`); real cameras are not calibrated for extrinsics yet. |
| Trajectory rendering across the whole flight | Live overlay draws the last 30 track samples and stills draw the bounce-window samples; there is no full-flight trail or interpolation across occlusions. |
| Rolling/stopped validation | Phase classifier and tests exist; no labelled real rolling sequences. |
| Automatic regression on public clips | `tools/validate_bounces.py` runs all clips headless and writes `output/validation/bounce_validation_report.{json,md}` plus per-session evidence. There is still no frame-accurate expected-output snapshot (no manual labels). |

## 3. Broken or unverified

| Item | Assessment |
| --- | --- |
| Ball detector accuracy on real footage | **Unverified.** Only smoke/detection counts exist (e.g. 102 detections / 163 frames on `demo2`). No precision/recall. |
| Bounce detection on real footage | **Unverified (no labels).** Current pipeline finds 9 candidate apexes on the three public clips, confirms 5 (3 OUT, 2 UNCERTAIN) and rejects 4 with logged reasons. `demo` now yields 2 first contacts, `demo1` 1, `demo2` 2; previously `demo`/`demo1` yielded 0. These are detections, not measured recall: 4 rejected apexes are listed as possible missed intervals for review in `output/validation/bounce_validation_report.md`. |
| Court detector generalisation | Verified only on 15 frames from three clips, one elevated end-view each. Shadows, opposite-end views, half courts, mobile/handheld cameras, and non-blue surfaces are untested. Corner RMS is ~0 because corners are free parameters of the line fit; it is not an independent accuracy measure. |
| ON-line calls | Synthetic only. Depends on the 2 in line width and the monocular uncertainty (~0.97 ft), so borderline calls on real footage are expected to fall into UNCERTAIN. |
| Real-time performance | On Windows CPU (1144×720, YOLO, conf 0.15) the loop runs ≈ 11 fps over 163 frames. A 30 fps camera will drop frames in `read_latest`; decisions remain timestamp-based but real-time operation is not guaranteed. |
| Evidence completeness on old artefacts | Resolved in this pass: `output/public_predictions` was regenerated with `camera1_contact_original.jpg`, calibration metadata and the current annotation. Old folders are replaced, not appended. |

Previously broken and fixed in this pass:

- Auto-calibration failed on all three real clips (border-anchored quads,
  score < 0.45). The line-family + centre-line detector now detects every
  diagnostic frame with score 0.885–0.911, and the pipeline adopts the result.
- `bounce_decisions.json` reported `"calibration": null` although a calibration
  was in use. Root cause: `DecisionHistory` was built before the pipeline
  auto-calibrated. Fixed with `DecisionHistory.set_calibration(...)`, called on
  each emit and at shutdown; verified by re-running `demo2`.
- Evidence records lacked the original still and calibration details; both are
  now written (`event.json → evidence.cameras.<id>`).

## 4. Missing components

1. **Reviewed ground-truth labels** for ball positions, first-contact frames,
   phases and landing points on the three clips. The annotation workflow exists;
   the labels do not.
2. **Real camera validation**: two synchronized cameras, measured court
   corners and tape-measured landing points, to quantify stereo error and the
   ON threshold behaviour.
3. **Trained court-line segmentation weights** (`models/court_lines_best.pt`) if
   the segmentation path is to be enabled; the dataset tooling and training
   docs exist in `docs/court_line_*.md`.
4. **A real-footage ball-detection evaluation set**, to decide whether the
   deployment weights need fine-tuning (candidates exist; they are not deployed).
5. **Performance budget** for live 30 fps on CPU (frame skipping policy,
   lower `imgsz`, or GPU), and a documented "decisions are timestamp-based,
   not frame-locked" behaviour.
6. **Automated acceptance run** that replays the public clips and diffs the JSON
   (counts, timestamps, calibration source) so regressions are visible.

## 5. Exact dependencies between components

```
live_cli / main.py
  ├─ config.SystemConfig ── court spec, decision params, evidence params
  ├─ pickleball_live.camera.FrameGrabber
  ├─ CameraPipeline (processing/dual_camera_processor.py)
  │    ├─ BallDetector (YOLO deployment weights)
  │    ├─ BallTracker
  │    ├─ BounceDetector ── BouncePhaseAnalyzer
  │    ├─ ContactPointEstimator ── CourtCalibration
  │    ├─ FrameRecorder
  │    └─ AutoCourtCalibrator
  │         ├─ CourtBoundaryDetector (white-line mask, line families,
  │         │    quad enumeration, centre-line homography validation)
  │         └─ TemporalBoundaryTracker (stability gate)
  │         (optional) CourtLineSegmenter ── CourtLineGeometryEstimator
  ├─ LandingDecisionEngine ── court_geometry.CourtSpec + decision params
  ├─ EvidenceWriter ── FrameRecorder + CourtCalibration + BounceDecision
  └─ DecisionHistory ── BounceDecision (+ calibration metadata)
```

Hard dependencies worth knowing:

- A decision only becomes IN/OUT/ON when a `CourtCalibration` exists. Without
  it the technical label is UNCERTAIN (the `demo2` baseline before the court
  fix).
- Bounce candidates come from track samples; without a stable track there is no
  candidate, by design ("no bounce without sufficient evidence").
- Evidence stills need a `FrameRecorder` buffer covering ±1.5 s; replays are
  derived from the same buffer.
- `DecisionHistory` is shared by `live_cli` and `DualCameraProcessor`; both now
  push the adopted calibration into it.
- Annotation/evaluation tools depend only on `annotation.schema` and
  `evaluation.annotation_evaluation`; they never import the detector.

## 6. Prioritized implementation roadmap

### P0 — Close the verification gap on existing footage (no new hardware)

1. Annotate the three clips with the existing tool
   (`tools/annotate_video.py`) for ball positions, first-contact frames, phases
   and landing points.
2. Run `tools/evaluate_annotations.py` and record separate metrics for manual
   ground truth, model output and synthetic fixtures.
3. Acceptance: a report showing first-contact timing error, phase confusion and
   landing-point error; explicitly no claim until labels are reviewed.

### P1 — Keep the shipped outputs consistent with the fixed code (done in this pass)

- Regenerated `output/public_predictions/{demo,demo1,demo2}` with the current
  pipeline (auto-calibration + two-tier ball confidence + new bounce model):
  `demo` 2 bounces (UNCERTAIN), `demo1` 1 (OUT), `demo2` 2 (OUT).
- `tools/validate_bounces.py` added; its report is the current cross-clip
  reference (`output/validation/bounce_validation_report.{json,md}`).
- Acceptance: every `bounce_decisions.json` records
  `cameras.camera1.calibration.source == "auto-boundary"`, every bounce folder
  contains `camera1_contact.jpg`, `camera1_contact_original.jpg`,
  `camera1_replay.mp4`, `event.json`.

### P2 — Court robustness on varied viewpoints

- Extend the detector tests with opposite-end views, half-court views, shadowed
  lines and non-blue surfaces. Gate any change on not regressing the 15
  verified frames.
- Add an explicit "calibration unavailable" banner in the live panel and keep
  decisions UNCERTAIN in that state.
- Acceptance: documented detection rate per viewpoint class on real footage.

### P3 — Ball detection on real frames

- Use annotated frames to measure recall/precision of the deployment weights;
  only fine-tune if the measured gap justifies it. Never replace
  `models/pickleball_yolov8n.pt` without explicit approval.
- Acceptance: measured recall/precision before and after, same decision-engine
  behaviour on the synthetic fixture.

### P4 — Stereo and physical rig validation

- Capture a synchronized two-camera session, calibrate intrinsics/extrinsics,
  compare stereo landing points with tape measurements. This is the only path
  that turns the current ~1 ft monocular estimate into a validated number.
- Acceptance: per-bounce error distribution and ON/OUT consistency near lines.

### P5 — Live performance and packaging

- Profile the CPU loop; choose a frame policy (process every N-th frame with
  timestamp carry-over), expose `imgsz`, and document dropped-frame behaviour.
- Acceptance: stable decisions on a 30 fps source on the target Windows CPU
  without unbounded latency.

## Verification performed in this pass

| Check | Command | Result |
| --- | --- | --- |
| Court detector on real frames | `.venv/Scripts/python.exe tmp/run_new_detector.py` | 15/15 frames found; scores 0.885–0.911; 129–255 ms/frame |
| Court detector unit tests | `pytest tests/ai/test_court_boundary_detector.py -q` | 5 passed |
| History/evidence tests | `pytest tests/ai/test_history_evidence.py -q` | 3 passed |
| Full suite | `python -m pytest -q` | **116 passed in 75.05s** |
| Dual live window (headless) | `pytest tests/ai/test_live_dual_line_caller.py -q` | 2 passed: 3/3 bounces, both cameras in every decision, official IN / IN / OUT, stills and replays for both cameras, composed 1600 px view |
| Two-tier tracker tests | `pytest tests/ai/test_tracker_recovery.py -q` | 4 passed (weak box extends confirmed track; cannot start or confirm a track; gate respected) |
| Bounce detector tests | `pytest tests/ai/test_bounce_detector.py -q` | 10 passed (short dropout bridged, long gap not bridged, occlusion recovers the known contact, duplicates suppressed, flush idempotent) |
| `demo2` end-to-end | `live_cli --source …/demo2.mp4 --headless` | 163 frames, calibration `auto-boundary`, contacts 2.230 s and 5.034 s, both OUT CONFIRMED, evidence stills/replay/event.json written |
| Public prediction refresh | `live_cli --source …/$v.mp4 --session-id $v --output-dir output/public_predictions` for `demo`, `demo1`, `demo2` | 2 / 1 / 2 confirmed bounces (demo: 2 × UNCERTAIN; demo1: OUT; demo2: 2 × OUT); all `auto-boundary`; each bounce has original + annotated still and replay |
| Batch validation | `tools/validate_bounces.py` | 789 frames, 175 strong + 386 recovery detections, 9 candidates, 5 confirmed, 4 rejected, 5 decisions (3 OUT, 2 UNCERTAIN), 4 possible-missed intervals; report in `output/validation/` |
| Annotated still inspection | manual view of `bounce_001/camera1_contact.jpg` | Boundary, ball bbox + centre, trail, contact cross, frame/timestamp, landing coordinates and decision are visible |

Remaining work that cannot be completed from the current environment: reviewed
labels and a real two-camera capture. Everything else above is implemented and
either verified or explicitly marked unverified.

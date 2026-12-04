# Court-model survey — verified results (2026-12-03)

All numbers below come from JSON written by the scripts in this directory and are
reproducible on CPU. Latencies are single-threaded CPU on this machine and are
indicative only.

## Candidates and provenance

| Candidate | Source | License | Weights (sha256) |
|---|---|---|---|
| classical OpenCV (`CourtBoundaryDetector`) | this repo | in-repo | n/a |
| Pickleball 8-keypoint YOLOv8-pose | mehmetertac/pickleball-court-detection | Apache-2.0 repo | `B4D7408E…811F3` |
| Pickleball 12-keypoint YOLO11m-pose | Pranav-B-0071/PickleBall_Linecaller_Final | **no LICENSE file upstream → evaluation-only, not redistributed** | `DABB16C6…53FFA` |
| Tennis court detector (BallTrackerNet) | public research code | no LICENSE | `09AA8C43…64D04` |
| Tennis ResNet50 keypoints | public research code | research-only | `16EBB7E4…B7F3` |

## Photo-domain benchmark (57 Wikimedia pickleball-court images)

Scripts: `run_classical_baseline.py`, `run_pickleball_yolopose.py`,
`run_pickleball_12kp.py`, `run_tennis_baselines.py`, `score_line_evidence.py`.
JSON: `results/classical_benchmark.json`, `results/pickleball_yolopose_benchmark.json`,
`results/pickleball_12kp_benchmark.json`, `results/tennis_baselines_benchmark.json`,
`results/line_evidence.json`.

| Model | detected | geometry | strict reliable | line-evidence supported | mean latency |
|---|---|---|---|---|---|
| classical | 8/57 | 8 | 8 | — | 1179 ms |
| pickleball 8kp pose | 40/57 (any) / 23 (conf≥0.25) | 32 | 0 | 7 | 121 ms |
| pickleball 12kp pose | 5/57 | 5 | 1 | — | 1614 ms |
| tennis BallTrackerNet | 0/57 | 1 | 0 | — | 2134 ms |
| tennis ResNet50 | 57/57 | 57 | 3 | — | 2134 ms |

"strict reliable" = homography consistent (leave-one-out ≤ 15 px), plausible
convex outer quad, and white-line support within tolerance. It is deliberately
conservative.

Observed failure modes on the 57 images:

- 8kp: far-half keypoints biased; 27/57 fail the leave-one-out gate; the two
  strongest photo detections (e.g. Hunter's Point 06) sit on concrete aprons,
  i.e. the keypoints are self-consistent but describe the wrong region.
- 12kp: near-perfect on one clean photo (Hunter's Point 06: line hit-rate 0.993,
  support 0 px) but only 5 detections overall — it is tuned to the uploader's own
  photo framing.
- tennis ResNet50: often finds *a* consistent quadrilateral (43 "geometry-only
  reliable") but lacks pickleball line evidence, so it cannot be trusted to be
  the right 20×44 ft rectangle.
- classical: no neural weights, so it never hallucinates a court, but Hough line
  families fail on busy backgrounds (49/57 "no valid court").

## Broadcast-domain benchmark (53 frames, 0.5 s stride, `data/court_lines/pseudo_demo/images`)

| Model | detected | homography-gate reliable | white-line-snapped acceptance |
|---|---|---|---|
| pickleball 8kp pose | 53/53 (conf≥0.25) | 0 | 48/53 (`pseudo_manifest.json`) |
| pickleball 12kp pose | 0/53 | 0 | not attempted (no detections) |

The two gates measure different things and must not be conflated:

- the survey "reliable" gate requires a keypoint homography that is internally
  consistent (leave-one-out ≤ 15 px) — broadcast far-half keypoints fail it;
- the pseudo-label builder instead snaps each projected line to the painted white
  line and accepts only lines with ≥50 % of samples within 2 px; the surviving
  far baseline / far kitchen failures are *absent paint*, verified in the white
  mask, not a teacher error.

Broadcast evidence: bare far baselines and far kitchen lines are frequently
erased by court branding or occluded by players in these clips.

## Decision

1. No off-the-shelf model is deployable for pickleball court calibration:
   the 8kp/12kp models are reliable only in narrow photo framings, and neither
   tennis model understands pickleball line layout.
2. Train a 5-class line *segmentation* model on supervision that exists:
   exact synthetic renders (`data/court_lines/synth_20261203`, all five classes)
   plus broadcast pseudo-labels (`data/court_lines/pseudo_demo`, provenance
   `pose8 teacher + white-line snap`). Human-labelled `data/court_lines/raw` is
   reserved for evaluation only and never mixed into training.
3. Keep the classical detector as fallback and keep
   `court_segmentation.enabled: false` in `config/settings.yaml` until a
   checkpoint beats the classical quad on real evidence.

# Public pickleball resources and public-footage checks

Verified on 2026-12-02 against the repository metadata, README/tree contents and
the Roboflow Universe dataset pages. Only resources whose license permits
redistribution were downloaded.

## Verified resources

| Resource | License | What is actually available | Annotations / temporal data | Use in this project |
| --- | --- | --- | --- | --- |
| [sontc01/Pickleball_Bounce_Detection](https://github.com/sontc01/Pickleball_Bounce_Detection) | none declared | Label CSVs (961 frames, status 0 Flying / 1 Hitting / 2 Bouncing, from two private videos), two CatBoost `.cbm` models, one `yolopickerball.pt`; no images or videos | Frame-level status labels; source media not distributed | Reference for the status-label idea only. Nothing downloaded: no license covers the data or code. |
| [yo-WASSUP/Good-Pickleball](https://github.com/yo-WASSUP/Good-Pickleball) | Apache-2.0 | `videos/demo.mp4`, `demo1.mp4`, `demo2.mp4`; court auto-mapping and rule-based `pickleball_analysis/analysis/bounce.py`; no trained weights | 30 fps video; no ground-truth ball, contact or phase labels | Demo videos downloaded and used for runtime smoke tests. Treated as unlabelled footage. |
| [AndrewDettor/TrackNet-Pickleball](https://github.com/AndrewDettor/TrackNet-Pickleball) | none declared | TrackNet v2 notebooks and pipeline steps; no dataset files | None | Not used. |
| [Roboflow `chetan-rajagiri-9abfm/pickleball-court-v2`](https://universe.roboflow.com/chetan-rajagiri-9abfm/pickleball-court-v2) | CC BY 4.0 | 35 images (25 train / 7 valid / 3 test), one class `court`, 15 named court keypoints (baselines, kitchens, net), 640x640 export formats | Keypoints; no temporal data | Not downloaded: Roboflow API key required and 35 images are too few for a robust court model. |
| [Roboflow `pickleball-ball-detection/pickleball-court-keypoints-syncz`](https://universe.roboflow.com/pickleball-ball-detection/pickleball-court-keypoints-syncz) | CC BY 4.0 | 41 images (29/8/4), 12 unnamed keypoints; the published model reports test mAP50 0.332 | Keypoints; no temporal data | Not used: unnamed points and very small split. |
| Roboflow ball datasets seen in search cards (`Ball Detector`, `ppb_v1`, `ai-pickleball-referee`, `Moving Pickleball`) | not individually verified | Image counts displayed only (843 / 3994 / 1789 / 860) | Unknown | Not downloaded. A per-dataset license check and API key are required first. |

No public resource found in this pass provides labelled **first-contact points,
bounce timestamps or rolling phases** together with usable video. Bounce and
rolling behaviour therefore still has to be validated on labelled footage.

## Downloaded files

`data/public/good_pickleball/videos/` (unmodified, from commit
`952fb4797d5c8f5e710d5f6c9807b760e84bbb80`):

| File | Size | Resolution | FPS | Frames | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `demo.mp4` | 1,495,316 B | 1280x720 | 30 | 387 | `6a1e9b368aac14a9681cf53838ee9a7d04757c08a8aff97795f2b3952ef9a79f` |
| `demo1.mp4` | 961,545 B | 1280x720 | 30 | 239 | `220bf6c470c91dc46023b6d5194fe58a9d16f833b94a38cc85b9c83412962942` |
| `demo2.mp4` | 665,386 B | 1144x720 | 30 | 163 | `d11cdb0b40d36da17504c5e51b37f626ba00fd97530858d24d3637e459aa6b8a` |

Provenance, license statement and intended use are recorded in
[`data/public/good_pickleball/README.md`](../data/public/good_pickleball/README.md).

Reproduce the download:

```bash
mkdir -p data/public/good_pickleball/videos
for v in demo demo1 demo2; do
  curl -sSL --fail \
    "https://raw.githubusercontent.com/yo-WASSUP/Good-Pickleball/main/videos/$v.mp4" \
    -o "data/public/good_pickleball/videos/$v.mp4"
done
```

## Runtime smoke tests on public footage

The clips have no labels. These runs only prove that detection, tracking and the
bounce/phase pipeline execute on real 30 fps footage without crashing; they are
**not** accuracy measurements.

```bash
PYTHONPATH=src .venv/Scripts/python -m pickleball_ai.live_cli \
  --video data/public/good_pickleball/videos/demo1.mp4 \
  --headless --output-dir tmp/public_smoke \
  --detector yolo --device cpu --quiet
```

Full-clip diagnostic with the current pipeline (deployment weights, default
`conf=0.35`, court auto-calibration enabled, CPU):

| Clip | Frames | Strong detections | Recovery detections | Auto-calibration | Confirmed bounces |
| --- | --- | --- | --- | --- | --- |
| `demo.mp4` | 387 | 71 | 155 | `auto-boundary` | 2 (UNCERTAIN) |
| `demo1.mp4` | 239 | 52 | 156 | `auto-boundary` | 1 (OUT) |
| `demo2.mp4` | 163 | 52 | 75 | `auto-boundary` | 2 (OUT) |

Recovery detections are weak YOLO boxes (0.10-0.35) that may only extend an
already confirmed track; they are not independent detections. Every confirmed
bounce above has a still, a 3 s replay and an `event.json`. The detection counts
depend on the confidence threshold, so they are not a precision/recall
statement. The clips have no ground-truth labels: a zero count could not be read
as a false-negative rate either, and the OUT/UNCERTAIN calls have no ground
truth. `tools/validate_bounces.py` records every rejected apex as a
possible-missed interval for manual review.

Court auto-calibration previously failed on all three clips. The rewritten
`CourtBoundaryDetector` (white-line families plus centre-line homography
validation) now returns a stable quadrilateral on every diagnostic frame
(score 0.885–0.911, 129–255 ms/frame on CPU).

## Physics experiments tested during this phase

All numbers below are from the deterministic synthetic dual-camera fixture, not
from real footage. They were used to decide what to ship.

- The existing monocular pose fallback (centre ray intersecting `z = radius` at
  the image apex) produced landing errors of 0.26, 1.23 and 1.48 ft.
- A monocular 3-D ballistic fit to the pixel rays was implemented and tested. At
  long range the ball is only a few pixels wide, so the ray system is
  ill-conditioned and can converge to the mirrored (behind-camera) branch:
  errors were 0.17 ft, failure, and 2.37 ft. It was removed rather than shipped.
- Widening the stereo window from 7 frames to ±0.2 s / ±0.35 s degraded the
  synthetic landing error (for the first bounce 0.37 ft -> 0.68 ft -> 1.54 ft).
  The validated 7-frame window was kept.
- Fitting horizontal stereo motion separately before and after the bounce
  improved the synthetic landing error to 0.16 / 0.11 / 0.08 ft, but moved the
  ON-LINE ground-truth case into the uncertainty band and broke the required
  `["IN", "ON", "OUT"]` classification. It was reverted to preserve the
  validated decision behavior.

The reliable physical landing path remains binocular triangulation with the
ballistic height/time fit. Monocular landings remain an estimate whose accuracy
is limited by the image-space apex timing and single-view depth ambiguity.

## Status and next validation step

| Capability | Synthetic ground truth | Public footage | Real camera |
| --- | --- | --- | --- |
| Ball detection | yes (fixture detector) | smoke only | pending |
| Tracking | yes | smoke only | pending |
| Court detection / auto-calibration | yes (rendered court, decoys, half court rejected) | 3/3 clips calibrated (`auto-boundary`), unlabelled | pending |
| Bounce detection / phases | yes | no labelled bounces | pending |
| First contact / landing | stereo < 0.5 ft per bounce | not measurable | pending |
| Rolling / stopped | phase tests only | not measurable | pending |
| IN / OUT / ON | 3/3 technical and official | 3 OUT + 2 UNCERTAIN, unlabelled | pending |
| Evidence stills / replays | files verified by E2E test | files produced, not evaluated | pending |

The next useful validation step is to label first-contact frames and phases on
these clips (or on own footage) and to calibrate a court with two synchronized
cameras, then compare landing points against tape-measured positions. Until
then, no real-world accuracy is claimed. The manual review tool, annotation
format and bounce/phase evaluator are documented in
[`annotation_and_evaluation.md`](annotation_and_evaluation.md).

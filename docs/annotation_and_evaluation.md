# Manual annotations and bounce evaluation

This document describes the human-review workflow for ball movement, bounce
events and rolling phases, and the evaluator that compares those labels with
model predictions.

**Nothing in this workflow manufactures ground truth.** The three clips open
without any annotations; a frame counts as labelled only after a human marks
it in the tool. Model predictions are stored separately and are never treated
as labels. No accuracy figure is claimed until annotations are marked
reviewed and the evaluator has run.

## 1. Footage

| video_id | file | resolution | frames | fps |
| --- | --- | --- | --- | --- |
| `demo` | `data/public/good_pickleball/videos/demo.mp4` | 1280×720 | 387 | 30 |
| `demo1` | `data/public/good_pickleball/videos/demo1.mp4` | 1280×720 | 239 | 30 |
| `demo2` | `data/public/good_pickleball/videos/demo2.mp4` | 1144×720 | 163 | 30 |

Source and licence details are in
[`data/public/good_pickleball/README.md`](../data/public/good_pickleball/README.md).

## 2. Annotate a clip

```bash
.venv/Scripts/python.exe tools/annotate_video.py \
  --video data/public/good_pickleball/videos/demo.mp4 \
  --video-id demo
```

The default output is `data/annotations/demo.json`; use `--annotations` to put
it elsewhere. Existing files are resumed, and metadata is checked against the
video (fps and frame count must match).

### Keys

| Key | Action |
| --- | --- |
| `space` / `k` | play or pause |
| `j` / `l` | step one frame back / forward |
| `,` / `.` | step ten frames |
| `-` / `=` | slower / faster (0.1×, 0.25×, 0.5×, 1×, 2×, 4×) |
| left click | mark the ball centre on the current frame |
| `v` | toggle ball visibility (hiding clears the coordinates) |
| `1` | phase `flying` |
| `2` | phase `first_contact` (sets `is_first_ground_contact`) |
| `3` | phase `bouncing` (subsequent bounce) |
| `4` | phase `rolling` |
| `5` | phase `stopped` |
| `0` | phase `unknown` |
| `[` / `]` | jump to the previous / next annotated frame |
| `g` | go to a frame number |
| `n` | add a note (terminal prompt) |
| `d` | delete the current frame's annotation |
| `m` | mark the file as reviewed (asks for confirmation) |
| `s` | save now (edits auto-save anyway) |
| `h` | toggle the help overlay |
| `q` / `Esc` | save and quit |

Video is displayed unscaled so a click maps 1:1 to image pixels.

### Annotation protocol

1. Play at reduced speed around the event, then step frame by frame. Mark the
   first frame in which the ball touches the ground as `first_contact`.
2. Mark later ground contacts as `bouncing`. Do **not** mark a rolling ball as
   a bounce.
3. Mark rolling frames, including the first and last frame of the spell. Marks
   closer together than `--rolling-gap-s` (default 5 s) form one interval; for
   a very long roll, add intermediate marks so it stays a single interval.
4. Mark the frame where the ball comes to rest as `stopped`.
5. Mark ball centres only when you can see the ball. If an event is unclear,
   leave the frame unannotated or use phase `unknown`; the format and the tool
   never force a label.
6. When the whole clip has been reviewed, press `m`. The evaluator refuses
   unreviewed files unless explicitly overridden.

## 3. Annotation format

One JSON file per video. `annotations` is a list of frame records; at most one
record per frame.

```json
{
  "format": "pickleball-annotations",
  "version": 1,
  "video_id": "demo",
  "source": "data/public/good_pickleball/videos/demo.mp4",
  "fps": 30.0,
  "frame_count": 387,
  "width": 1280,
  "height": 720,
  "reviewed": false,
  "reviewed_at": null,
  "created": "<timestamp>",
  "updated": "<timestamp>",
  "annotations": [
    {
      "frame_number": 0,
      "timestamp": 0.0,
      "ball_visible": true,
      "ball_center_x": 0.0,
      "ball_center_y": 0.0,
      "phase": "flying",
      "is_first_ground_contact": false,
      "notes": ""
    }
  ]
}
```

The placeholder record above only shows the field names; it is not an
annotation of any clip. Validation rules: unique non-negative frames, a
positive fps, timestamp consistent with `frame_number / fps`, coordinates
required when `ball_visible` is true, `is_first_ground_contact` only with
`phase == "first_contact"`, and a phase from `flying`, `first_contact`,
`bouncing`, `rolling`, `stopped`, `unknown`.

Validate without opening a window:

```bash
.venv/Scripts/python.exe tools/annotate_video.py \
  --video data/public/good_pickleball/videos/demo.mp4 \
  --annotations data/annotations/demo.json --validate
```

## 4. Model predictions

Predictions come from the existing pipeline; they are model output, not
labels. The sessions in `output/public_predictions` were regenerated on
2026-12-02. They now use the rewritten court detector, so every session records
`"calibration": {"source": "auto-boundary", ...}` in `bounce_decisions.json`
and writes original + annotated stills, a 3 s slow-motion replay and
`event.json` per bounce:

```bash
for v in demo demo1 demo2; do
  PYTHONPATH=src .venv/Scripts/python.exe -m pickleball_ai.live_cli \
    --source data/public/good_pickleball/videos/$v.mp4 \
    --detector yolo --device cpu --headless \
    --session-id $v --output-dir output/public_predictions --quiet
done
```

Each session contains `bounce_decisions.json`; the evaluator reads the first
observation of each bounce for its phase, frame, ball centre and contact
pixel. The latest run at the default confidence detected 2 bounces in `demo`
(2 x UNCERTAIN: 00:00:00.342 and 00:00:09.844), 1 in `demo1` (OUT,
00:00:00.765) and 2 in `demo2` (OUT, 00:00:02.230 and 00:00:05.034). Those are
**detection counts, not accuracy**: without labels there is nothing yet to
score them against, and calibration does not make an unlabelled IN/OUT call
correct. The cross-clip candidates and rejected apexes are listed in
`output/validation/bounce_validation_report.md`.

## 5. Evaluate

```bash
.venv/Scripts/python.exe tools/evaluate_annotations.py \
  --annotations-dir data/annotations \
  --predictions-dir output/public_predictions \
  --reports-dir reports/annotation_eval
```

The locator pairs `data/annotations/<video_id>.json` with
`output/public_predictions/<video_id>/bounce_decisions.json`. Use `--video-id`
(repeatable) to restrict, `--allow-unreviewed` for a preliminary run, and
`--synthetic` when the inputs are synthetic fixtures.

Outputs: `<video_id>.json`/`.md` per video and `combined.json`/`.md`.
Reports always separate manual ground truth, model predictions and the
synthetic flag. Without reviewed labels the command exits with code 2.

### Metrics

| Metric | Definition |
| --- | --- |
| matched / missed / false positives / duplicates | one-to-one nearest-time matching of predictions to labelled first contacts; tolerance default 0.35 s. An extra prediction inside tolerance of an already matched event is a duplicate |
| precision / recall | matched ÷ predictions, matched ÷ labelled first contacts (counts, not an accuracy claim) |
| time error | absolute timestamp difference of matched events |
| frame error | predicted contact frame minus labelled frame |
| ball-centre error (px) | model ball centre vs manually marked ball centre on the matched event; default tolerance 15 px |
| phase agreement | mapped model phase vs labelled event phase (first contact in the primary match) |
| predictions during rolling / stopped | predictions timed inside a labelled rolling or stopped interval (the "rolling scored as a landing" check) |
| predictions near subsequent bounces | diagnostic; the pipeline intentionally scores only first contacts |

Phase mapping: `airborne→flying`, `first_contact→first_contact`,
`bouncing_up`/`subsequent_contact→bouncing`, `rolling→rolling`,
`stopped→stopped`, `unknown→unknown`.

### What the reports do not measure

- Court-feet landing accuracy: annotations are pixel-only, so localization is
  reported in pixels.
- Real-world correctness on footage that has not been manually annotated.
- Anything about the clips until the annotation file is marked reviewed.
- Sessions whose timestamp origin differs from the video start; predictions
  and annotations must refer to the same untrimmed source timeline.

## 6. Keeping the three sources separate

| Source | Where | Status |
| --- | --- | --- |
| Manual ground truth | `data/annotations/*.json`, `reviewed: true` | Human labels; none exist yet |
| Model predictions | `output/public_predictions/<video>/bounce_decisions.json` | Existing deployment weights; not labels |
| Synthetic tests | `tests/ai/test_video_annotations.py` fixtures | Hand-written JSON and generated video; verifies the workflow only |

The synthetic tests prove the format, tool state machine, matching logic and
report generation. They say nothing about real-court performance.

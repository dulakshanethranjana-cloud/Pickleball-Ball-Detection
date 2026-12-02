# Court-line segmentation evaluation

## Status: not run

No court-line model exists in this repository and no frames were annotated, so
there are **no measured segmentation results**. Anything in this file marked
"pending" is a required measurement, not a result. Do not report these as
accuracy numbers.

## What the notebook measures

After training on your reviewed split, the Colab notebook reports on the held-out
test split:

* mask precision, recall, mAP@50 and mAP@50-95;
* box precision, recall, mAP@50 and mAP@50-95;
* per-class metrics for all five classes;
* confusion matrix and per-image prediction visualisations;
* geometry acceptance rate through `CourtLineGeometryEstimator` (how many test
  frames produce `reliable=True`).

The notebook writes a JSON report so numbers are traceable to a specific
weights file and dataset revision.

## Measurements still required beyond the notebook

Validation on one split is not a real-world accuracy claim. Fill this table only
with measurements from recorded, annotated footage:

| Condition | Frames | Mask mAP50 | Mask mAP50-95 | Missed outer lines | False lines | Reliable geometry |
|---|---|---|---|---|---|---|
| Venue A, blue court, end view | pending | pending | pending | pending | pending | pending |
| Venue A, blue court, side view | pending | pending | pending | pending | pending | pending |
| Venue B, green court | pending | pending | pending | pending | pending | pending |
| Low light / shadowed lines | pending | pending | pending | pending | pending | pending |
| Partially occluded lines (players/net) | pending | pending | pending | pending | pending | pending |
| Worn or low-contrast paint | pending | pending | pending | pending | pending | pending |

Minimum protocol:

1. Record clips per venue, colour and camera angle; extract frames with
   `tools/extract_frames.py`.
2. Annotate with the five-class rules in
   [`court_line_dataset.md`](court_line_dataset.md); verify, do not accept
   assisted suggestions blindly.
3. Keep each condition's frames in the test split only (no training leakage).
4. Run Ultralytics `val`/`test` per condition, for example:

   ```bash
   yolo segment val model=court_lines_best.pt \
     data=condition_dataset.yaml split=test imgsz=640
   ```

5. Report missed lines and false lines by inspecting predictions, not only
   aggregate mAP.
6. Run `tools/benchmark_court_segmentation.py` on the same machine that will
   run the cameras and record latency separately from accuracy.

## Honest-scope rules

* Training or validation metrics do not prove real-world accuracy.
* A high mask mAP does not guarantee correct corners: geometry reliability is a
  separate check and must be reported.
* Results from one court colour, angle or lighting condition do not transfer
  automatically to another.
* Enable `court_segmentation.enabled: true` only after the per-condition table
  above has been filled in and reviewed.

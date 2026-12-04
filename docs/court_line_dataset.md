# Pickleball court-line dataset: research, acquisition and annotation

> Start with the end-to-end guide: [`court_line_pipeline.md`](court_line_pipeline.md).

Status: **no annotated five-class court-line dataset exists in this repository**.
The tooling below is ready; training must not start until real annotations exist
and validation passes (see [Validation](#validation)).

Current inventory (2026-12-03): **57 unique free-licensed Wikimedia Commons
photographs** ingested into `data/court_lines/raw/`, all **unlabelled and
unreviewed**. 22 exact duplicates were rejected, 79 files were downloaded, the
classical assistant produced proposals for 8 of the 57 images, and the classical
court-presence check detects a court in the same 8 (49 unverified, not
automatically unusable). Zero images have human-accepted five-class labels, so
the usable annotated count is **0**.

## Classes

| id | name | what to draw |
|----|------|--------------|
| 0 | `baseline` | The two short boundary lines (20 ft) at each end of the court. |
| 1 | `sideline` | The two long boundary lines (44 ft). |
| 2 | `kitchen_line` | The two non-volley-zone lines parallel to the baselines, 7 ft from the net. |
| 3 | `centerline` | The line dividing each service side, from the kitchen line to the baseline (two separate segments; does **not** cross the kitchen). |
| 4 | `other_court_line` | Any other visible painted court line: adjacent-court markings, service/fault lines from other sports, threshold markings. |

The class ids are fixed in code (`COURT_LINE_CLASSES`) and in
`config/dataset_court_lines.example.yaml`. Do not reorder them.

### Annotation rules

* Draw a tight polygon around the **visible painted band**, following perspective.
  Do not draw an idealised straight rectangle over a curved/occluded view.
* Outer boundary lines (0 and 1) are the painted lines whose outer edge defines
  the 20 x 44 ft rectangle. Do not include the apron or the surface beyond them.
* Do not label: the net, net posts, shadows, cracks, painted text/logos, player
  feet, or unpainted seams.
* Occlusion: label only visible paint. If a player, ball, or the net hides a
  short piece of an otherwise obvious straight line, bridging the gap is allowed
  but must be consistent. Never invent an entire hidden line.
* If a line is too ambiguous to classify (or is a line from a neighbouring
  sport), use `other_court_line` (4); if it cannot be drawn reliably, skip it.
* Exclude badly motion-blurred or unusable frames instead of guessing.
* Keep the same venue/camera framing out of a single split (handled below).

## What public data actually exists

Researched on 2026-12-02. All three datasets below were verified as **single-class
region segmentation**, not the five line classes required here:

| Source | Images | Task / classes | Licence | Splits |
|--------|--------|----------------|---------|--------|
| Roboflow `testworkspace-i8nb1/pickleball-court-line-dvjn8` | 4,114 | Instance segmentation, **one class `Court`** (whole court region) | CC BY 4.0 | 3276 / 517 / 321 |
| Roboflow `osler/pickleball-court-line-wwxiy` | 4,114 | Instance segmentation, **one class `Court`** | not stated on the page seen | 3276 / 517 / 321 |
| Roboflow `gideons/pickleball-court` | 120 | Instance segmentation, **one class `court`** | CC BY 4.0 | 84 / 24 / 12 |

Other public pickleball sets found in the same search were court **keypoint**
datasets (four corners), or object-detection sets for courts/corners/balls/paddles.
None provides per-line polygon labels, and an object-detection box is not valid
segmentation supervision.

Practical consequence:

* These images can be a starting point **only if their licence and attribution
  requirements are respected** (CC BY 4.0 requires attribution; check the page
  yourself before downloading and before redistributing).
* A whole-court mask cannot be converted into five line classes automatically;
  every image still needs line-level annotation (or at least careful review).
* Base-image sets are therefore **not** counted as "annotated usable images" in
  this project. Without a human annotation pass the usable count is zero.

## Automated acquisition (implemented 2026-12-03)

The acquisition phase is scripted and records provenance for every file:

```bash
# 1. Catalogue public sources and their per-source licences.
python tools/discover_court_line_datasets.py --out data/court_lines/catalog

# 2. Download only free-licensed sources. Wikimedia files are checked one by
#    one against their own Commons licence metadata; restricted/unknown sources
#    still require ROBOFLOW_API_KEY / HF_TOKEN plus explicit permission.
python tools/download_court_line_sources.py \
    --source wikimedia-Category_Pickleball_courts \
    --source wikimedia-Search_pickleball_court \
    --max-images 40 --out data/court_lines/downloads

# 3. Verify decodability/sharpness, quarantine bad files, remove exact and
#    near duplicates, and write dataset_manifest.json + quality_report.md.
python tools/ingest_court_line_images.py \
    --downloads data/court_lines/downloads \
    --raw data/court_lines/raw \
    --quarantine data/court_lines/quarantine \
    --min-side 320 --min-sharpness 8 --max-hash-distance 6
```

The ingest step never fabricates labels. Outputs:

* `data/court_lines/catalog/dataset_sources.{json,md}` — every source, licence
  status, task and verification note.
* `data/court_lines/downloads/<source>/images/*` plus per-file `.json` sidecars
  (author, licence, licence URL, source URL, SHA-256).
* `data/court_lines/raw/images/*`, `dataset_manifest.json` (usable images only),
  `rejected` entries (duplicates/quarantine), `quality_report.{json,md}` and
  `attribution.csv`.
* `data/court_lines/quarantine/` — copies, never deletions.

Roboflow and gated Hugging Face downloads are implemented but blocked until
`ROBOFLOW_API_KEY` / `HF_TOKEN` are set; unknown or restricted licences are
catalogued, not downloaded.

## Acquisition workflow

For the beginner-friendly Camera 1/2 workflow, including paired extraction,
guided review, class-4 handling, leakage checks and Drive upload, see
[`real_camera_dataset_workflow.md`](real_camera_dataset_workflow.md). The
summary below remains the reference for the underlying rules.

1. Collect court footage you have the right to use: your own recordings, or
   licensed/public-domain video. Prefer diversity: blue, green, red and grey
   courts; indoor and outdoor; behind-baseline and side views; phone and action
   cameras; different heights and lens distortions; daytime/night/artificial
   light; some frames with players/net occlusions.
2. Extract candidate frames (sharp frames only, near-duplicates removed). Use
   `tools/extract_camera_pair.py` for synchronized Camera 1/2 clips so paired
   frames are grouped for the split; `tools/extract_frames.py` remains the
   single-camera extractor:

   ```bash
   python tools/extract_frames.py \
       --video clips/court_a.mp4 --video clips/court_b.mp4 \
       --out data/court_lines/raw --every-seconds 1.0
   ```

   Output: `data/court_lines/raw/images/*.jpg` (flat layout) plus
   `extract_report*.json` and `extract_manifest*.json` with written/skipped
   counts and per-frame status.

3. Optional assisted proposals. The classical boundary detector projects an
   idealised court model onto each image. This is **only a suggestion**:

   ```bash
   python tools/assisted_court_line_labels.py \
       --images data/court_lines/raw/images \
       --out data/court_lines/raw \
       --orientation auto --min-score 0.45
   ```

   It writes `labels_assisted/*.txt` and `previews/*.jpg`; every proposal is
   marked `needs_review` in `assisted_manifest.json`. Review with the local web
   UI (accept / reject / skip / mark negative / change class / delete polygon),
   or use the OpenCV reviewer:

   ```bash
   python tools/court_line_review_web.py build --root data/court_lines/raw
   python tools/court_line_review_web.py serve --root data/court_lines/raw --port 8765
   # open http://127.0.0.1:8765/
   python tools/court_line_review_web.py report --root data/court_lines/raw
   ```

   The web UI writes accepted labels to `labels/`, records every decision in
   `review_status_web.json` and `review_events.jsonl`, and keeps the flat
   `review_status.json` format the OpenCV reviewer uses. Accepting with zero
   remaining polygons records the image as a negative, not a positive label.
   Proposals are never ground truth: correct orientation, occlusions, missing
   and extra lines before accepting. It proposes classes 0–3 only.
   `other_court_line` has no safe geometric model and must be added manually
   (see the real-camera workflow and `tools/labelme_to_yolo_seg.py`).

4. Annotate the rest manually in a polygon tool that can export YOLO-seg:
   Labelme (polygon + class names), CVAT, or Roboflow's polygon editor. One
   `.txt` per image, one row per instance:

   ```
   <class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
   ```

   Coordinates are normalised to `[0, 1]` relative to image width/height.

5. Keep the flat layout while annotating:

   ```
   data/court_lines/raw/
     images/*.jpg
     labels/*.txt
   ```

   Empty `.txt` files are valid negative images (no court lines visible) but are
   reported separately.

## Validation

Two layers are available:

```bash
# Structural YOLO-seg validation (per-line parsing, class ids, coordinates).
python tools/prepare_court_line_dataset.py validate \
    --root data/court_lines/raw --report data/court_lines/validation.json

# Training-quality gates: reviewed counts, per-class sufficiency, manifest
# diversity, missing labels, and (with --split) leakage.
python tools/validate_court_line_dataset.py \
    --root data/court_lines/raw \
    --split data/court_lines/split \
    --min-images 300 --min-reviewed 300 --min-class-instances 25 \
    --min-courts 3 --strict-courts
```

The gate writes `validation_gates.json` and `validation_gates.md` and exits
non-zero while any essential gate fails. **Do not start training** when:

* the gate reports fewer than the configured reviewed images or per-class
  polygons,
* any class has zero polygons (the five-class head cannot learn it),
* there are unresolved label errors or missing labels,
* court IDs are unknown (unless you deliberately accept the warning),
* split leakage is detected, or the held-out test split is empty.

## Leakage-safe split

Consecutive video frames are near-duplicates. Splitting them randomly inflates
validation and test scores. The splitter groups images by dHash before splitting
and keeps each group in a single split. It also auto-loads
`frame_groups.json` from the paired-camera extractor, so Camera 1 and Camera 2
frames of the same instant stay together:

```bash
python tools/prepare_court_line_dataset.py split \
    --root data/court_lines/raw \
    --output data/court_lines/split \
    --train 0.70 --val 0.20 --test 0.10 --seed 42
```

It writes `dataset.yaml` and `split_report.json` (including
`duplicates_merged` and `frame_groups_applied`). Hard-linking is available with
`--link` to save disk space. Verify the result independently:

```bash
python tools/check_split_leakage.py \
    --raw data/court_lines/raw --split data/court_lines/split
```

The command exits non-zero when a frame group or near-duplicate appears in more
than one split.

## How many images are usable?

Report the numbers from `validation_gates.json`, `quality_report.json` and
`split_report.json`, and state the date. As of 2026-12-03 this repository has
**57 ingested free-licensed images and 0 human-reviewed five-class labels**;
therefore no five-class model was trained here. A practical starting target is
several hundred reviewed images per broad condition set (venue + colour + view),
with 1k–2k preferred, but the honest rule is: train only on what has actually
been annotated and validated.

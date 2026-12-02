# Real-camera court-line dataset workflow

This guide takes you from recorded Camera 1 / Camera 2 videos to a
Google-Drive-ready dataset for the existing Colab notebook. It does not train
anything and does not modify the ball weights.

If a step fails, stop. Do not train on empty, invalid, or unreviewed labels.

---

## 0. What you will produce

```
recordings/s01/cam1/s01_cam1.mp4          raw recordings (you provide)
recordings/s01/cam2/s01_cam2.mp4

data/court_lines/raw/
  images/                                extracted frames
  labels/                                human-accepted labels
  labels_assisted/                       suggestions only (never train on these)
  previews/                              visual suggestions
  frame_groups.json                      Camera 1/2 pairs for leakage-safe split
  extract_pair_report_s01.json
  assisted_manifest.json
  review_status.json

data/court_lines/split/
  images/train/  images/val/  images/test/
  labels/train/  labels/val/  labels/test/
  dataset.yaml
  split_report.json
  leakage_report.json
```

---

## 1. Record usable sessions

1. Mount both cameras rigidly. Do not move them during a session.
2. Record both cameras at the same time where possible. Clap once in view of
   both cameras; this lets you measure `--camera2-offset-s`.
3. Keep clips short (1–3 minutes) and record several sessions:
   * different court colours (blue, green, grey, red),
   * end view and side view,
   * different lighting (day, evening, artificial),
   * if possible, a court with **other painted markings** (adjacent court,
     temporary lines, painted net anchors) so class 4 can be learned.
4. Name sessions `s01`, `s02`, ... and keep this layout:

```
recordings/
  s01/
    cam1/s01_cam1.mp4
    cam2/s01_cam2.mp4
  s02/
    cam1/...
    cam2/...
```

Create the dataset folders and activate the project environment:

```bash
mkdir -p data/court_lines/raw
source .venv/Scripts/activate
python --version
```

PowerShell/CMD users: `.venv\Scripts\activate` instead of `source ...`.

---

## 2. Extract frames

### Preferred: synchronized pair extraction

Use this when Camera 1 and Camera 2 recorded the same session. It samples both
videos on one timeline, drops blurred/near-duplicate frames, and writes
`frame_groups.json`.

```bash
python tools/extract_camera_pair.py --camera1 recordings/s01/cam1/s01_cam1.mp4 --camera2 recordings/s01/cam2/s01_cam2.mp4 --session s01 --out data/court_lines/raw --every-seconds 1.5 --max-pairs 250 --min-sharpness 40 --max-hash-distance 5
```

If Camera 2 started later, measure the delay from the clap and add:

```bash
python tools/extract_camera_pair.py --camera1 recordings/s01/cam1/s01_cam1.mp4 --camera2 recordings/s01/cam2/s01_cam2.mp4 --session s01 --camera2-offset-s 1.2 --out data/court_lines/raw --every-seconds 1.5 --max-pairs 250
```

Rules of thumb:

| Setting | Default | Change it when |
|---|---|---|
| `--every-seconds` | 1.5 | Use 1.0 for fast action, 2.0 for almost-static scenes. Never below 0.5. |
| `--max-pairs` | 250 | 150–300 per session is usually enough; more only if the scene changes a lot. |
| `--max-hash-distance` | 5 | Raise to 6–7 if too many near-duplicates remain; lower to 4 to keep more frames. |
| `--min-sharpness` | 40 | Lower to 30 for dim footage; raise to 60 for crisp 1080p. |
| `--camera2-offset-s` | 0 | Positive if cam2 started later, negative if earlier. |

Repeat for every session, always with the same `--out` so `frame_groups.json`
merges:

```bash
python tools/extract_camera_pair.py --camera1 recordings/s02/cam1/s02_cam1.mp4 --camera2 recordings/s02/cam2/s02_cam2.mp4 --session s02 --out data/court_lines/raw --every-seconds 1.5 --max-pairs 250
```

### If the cameras were not synchronized

Extract each camera separately. Paired-instant grouping is then unavailable;
near-duplicate grouping inside each camera still applies.

```bash
python tools/extract_frames.py --session s03 --camera 1 --video recordings/s03/cam1/s03_cam1.mp4 --out data/court_lines/raw --every-seconds 1.5
python tools/extract_frames.py --session s03 --camera 2 --video recordings/s03/cam2/s03_cam2.mp4 --out data/court_lines/raw --every-seconds 1.5
```

Filenames include session/camera, so `s03_cam1_...jpg` and `s03_cam2_...jpg`
cannot collide. Duplicate filtering is shared across all clips of the same
camera in one run.

### Check extraction

```bash
python -c "from pathlib import Path; print('images:', len(list(Path('data/court_lines/raw/images').glob('*.jpg'))))"
```

Open `data/court_lines/raw/extract_pair_report_s01.json` (paired mode) or
`extract_report_s03_cam1.json` (separate-camera mode):

* `images_written` / `frames_written` > 0,
* `skipped_duplicate` is expected to be high for static scenes,
* `skipped_blurry` should not be most frames; lower `--min-sharpness` if it is.

Too few images? Lower `--every-seconds` to 1.0, lower `--max-hash-distance` to 4,
lower `--min-sharpness` to 30. Too many near-identical frames? Raise
`--every-seconds` to 2.0 and `--max-hash-distance` to 6–7.

**Do not** manually delete frames from `images/` after annotating; fix the
extraction settings and rerun into a clean directory instead.

---

## 3. Generate assisted labels

The classical detector projects an ideal court model onto the detected
boundary. This is a **suggestion only**.

```bash
python tools/assisted_court_line_labels.py --images data/court_lines/raw/images --out data/court_lines/raw --orientation auto --min-score 0.45
```

Outputs:

* `labels_assisted/*.txt` — proposed YOLO-seg labels,
* `previews/*.jpg` — colour-coded overlay,
* `assisted_manifest.json` — status, score, orientation, `classes_proposed`,
  `manual_required`, and `needs_review: true`.

Important facts:

* It proposes **baseline, sideline, kitchen_line, centerline** only.
* `other_court_line` is **not** auto-proposed. There is no safe geometric model
  for arbitrary other markings; inventing them would corrupt the dataset. Add
  real class-4 polygons manually (section 6).
* If `orientation` is wrong, every line is wrong. Re-run with
  `--orientation end` or `--orientation side` and `--overwrite`:

```bash
python tools/assisted_court_line_labels.py --images data/court_lines/raw/images --out data/court_lines/raw --orientation end --overwrite
```

If the detector finds no court (`status: no-detection`), annotate that image
manually.

---

## 4. Review every suggestion

Launch the reviewer. It renders labels from `labels_assisted/` and copies a
label into `labels/` **only when you press A**.

```bash
python tools/review_court_line_labels.py --root data/court_lines/raw
```

Keys:

| Key | Action |
|---|---|
| `A` | Accept: copy to `labels/`. Refuses invalid labels and warns if a different manual label exists. |
| `W` | Overwrite the existing different label and accept. |
| `R` | Reject: keep the suggestion out of `labels/`. |
| `S` | Skip for now; it appears again next run. |
| `Q` | Quit. Progress is saved in `review_status.json`. |

Review `previews/` first if the window is small. The tool needs a desktop
display; on a headless machine use the previews and copy manually only after
inspection:

```bash
cp data/court_lines/raw/labels_assisted/IMAGE_STEM.txt data/court_lines/raw/labels/IMAGE_STEM.txt
```

### Per-class verification checklist

| Class | Correct | Wrong |
|---|---|---|
| `baseline` | The two short end lines, painted inside the 20 × 44 ft rectangle. | The net, kitchen line, service-area lines, colour boundary. |
| `sideline` | The two long side lines, painted inside the rectangle. | Court edge/curb, adjacent court sideline, shadow. |
| `kitchen_line` | The two lines 7 ft from the net, parallel to the baselines. | The net tape, net shadow, service box lines from another sport. |
| `centerline` | The short line from kitchen line to baseline on **each half**; it does not cross the kitchen. | A line drawn through the kitchen, net post, hoop or logo. |
| `other_court_line` | Adjacent-court lines, temporary tape, painted net anchors or other painted markings that are not the four lines above. | The net, net tape, players, shadows, cracks, unpainted edges, the ball. |

Check occlusion:

* Bridge a line under a player/ball only when the line is clearly the same
  painted line on both sides.
* Do not invent the hidden part. If more than roughly one third of a line is
  hidden and its path is uncertain, reject the suggestion and annotate manually.
* A polygon must follow the visible painted band, not the idealised centre line
  and not the outer colour boundary.

---

## 5. Correct a bad suggestion

1. Press `R` in the reviewer for that image (or just do not accept it).
2. Re-run the assistant with the correct orientation, or annotate manually.
3. Load it again in the reviewer until the overlay is correct.

---

## 6. Add `other_court_line` (class 4) with Labelme

Class 4 is manual-only. Use Labelme; the converter validates class names and
normalises coordinates for you.

Install and open the extracted images:

```bash
pip install labelme
labelme data/court_lines/raw/images
```

In Labelme:

1. Open an image that shows other painted markings.
2. Use **Create Polygons** (or a rectangle) around the **painted band**.
3. Use the exact label `other_court_line` (the converter also accepts the other
   four class names).
4. Save. Labelme writes `IMAGE.json` next to the image by default.
5. If a court has no other markings, leave class 4 out of that image. Never
   draw a fake polygon just to fill the class.

If you accepted the assisted 0–3 labels first, append only the new class-4 rows:

```bash
python tools/labelme_to_yolo_seg.py --images data/court_lines/raw/images --jsons data/court_lines/raw/images --out data/court_lines/raw/labels --append
```

If you annotated **all five classes** manually in Labelme, replace the label
instead:

```bash
python tools/labelme_to_yolo_seg.py --images data/court_lines/raw/images --jsons data/court_lines/raw/images --out data/court_lines/raw/labels --overwrite
```

Then visually verify the final labels:

```bash
python tools/review_court_line_labels.py --root data/court_lines/raw --labels labels --all
```

The converter writes `data/court_lines/labelme_conversion_report.json`. Unknown
labels, points outside the image, and non-polygon shapes are errors and no
label is written for that image.

**Class-4 reality check:** if your footage contains no other painted markings,
class 4 will legitimately have zero polygons. The five-class model cannot learn
it, and the validation gate will block training. Record a court with adjacent
lines/anchors or reconsider whether a five-class schema is appropriate for your
venue.

---

## 7. Validate the dataset

```bash
python tools/prepare_court_line_dataset.py validate --root data/court_lines/raw --report data/court_lines/validation.json
```

This command exits non-zero if there is a real error. Then inspect:

```bash
python -c "import json; r=json.load(open('data/court_lines/validation.json')); print(r['images'], r['instances_per_class'], r['missing_classes'], r['errors'])"
```

Requirements before splitting:

* `images` > 0, `errors` = 0,
* every one of the five classes has at least one polygon,
* no missing image/label pairs,
* you have more than one venue/colour/view for diversity.

Empty `.txt` files are acceptable negative images, but they are counted
separately.

---

## 8. Build a leakage-safe split

```bash
python tools/prepare_court_line_dataset.py split --root data/court_lines/raw --output data/court_lines/split --train 0.70 --val 0.20 --test 0.10 --seed 42 --overwrite
```

The splitter automatically reads `data/court_lines/raw/frame_groups.json` and
keeps each Camera 1/2 pair in one split. It also groups near-duplicates by
dHash. Check `split_report.json`:

* `frame_groups_applied` > 0 when paired extraction was used,
* `duplicates_merged` shows how many near-duplicates were kept together,
* train/val/test are all non-zero.

Verify leakage independently:

```bash
python tools/check_split_leakage.py --raw data/court_lines/raw --split data/court_lines/split
```

Requirement: exit code 0 and `"ok": true` in `split_report.json`'s sibling
`leakage_report.json`. If it reports a leak, do not continue; fix the manifest
or rerun the split.

Do **not** move images between `images/train`, `images/val`, `images/test`
manually afterwards.

Expected folder:

```
data/court_lines/split/
  dataset.yaml
  split_report.json
  leakage_report.json
  images/train/*.jpg
  images/val/*.jpg
  images/test/*.jpg
  labels/train/*.txt
  labels/val/*.txt
  labels/test/*.txt
```

---

## 9. Upload to Google Drive and start Colab

Zip the already-split dataset (contents at the zip root):

```bash
python -c "import shutil; shutil.make_archive('data/court_lines/court_lines_split','zip','data/court_lines/split')"
```

Upload `data/court_lines/court_lines_split.zip` with the Drive web UI to:

```
MyDrive/pickleball/court_lines/court_lines_split.zip
```

In Colab:

1. Upload the project zip as the notebook requests
   (`pickleball-detector.zip`), or clone/copy the project to
   `/content/pickleball-detector`.
2. Before running the dataset cell, unzip **into local Colab storage** (faster
   than reading images from Drive):

```python
!cp "/content/drive/MyDrive/pickleball/court_lines/court_lines_split.zip" /content/
!unzip -q -o /content/court_lines_split.zip -d /content/court_lines_split
```

3. In the notebook setup cell, set:

```python
DATASET_ROOT = "/content/court_lines_split"
```

4. Run the cells in order. The notebook detects the existing split and
   validates it; it does not re-split. It refuses to train when images are
   missing, labels are invalid, or any class has zero polygons.
5. Training is the point of the notebook, but do not start it until the
   validation and leakage checks above pass and every review is complete.

The notebook copies the best checkpoint to `court_lines_best.pt` and saves an
evaluation report. Those numbers are measured on your split only; they are not
a real-world accuracy guarantee.

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `cannot open video` | Check the path and that OpenCV can decode the codec; try re-encoding to H.264 MP4. |
| Very few frames | Lower `--every-seconds`, lower `--max-hash-distance`, lower `--min-sharpness`. |
| Too many near-identical frames | Raise `--every-seconds` and `--max-hash-distance`; use paired extraction. |
| Filenames overwrite each other | Always pass a unique `--session`; the camera prefix is added automatically. |
| `no-detection` in assisted labels | Annotate manually; try a lower `--min-score` only as a suggestion source. |
| Wrong orientation | Rerun assistant with `--orientation end` or `side` and `--overwrite`. |
| Review window does not open | Use `previews/`; the reviewer needs a desktop display. |
| `missing_classes` includes `other_court_line` | Add real class-4 polygons or record footage that contains other markings. |
| `frame_groups_applied` is 0 | Paired extraction was not used or `frame_groups.json` is missing. |
| Leakage report not ok | Rerun the split; never move split files by hand. |
| Colab cannot find the dataset | `DATASET_ROOT` must be the folder that directly contains `images/`. |

---

## 11. Final gate

Do not train until all of these are true:

* `validation.json`: `ok: true`, `errors: 0`, all five classes > 0.
* `review_status.json`: no pending suggestions you still intend to fix.
* `split_report.json`: train/val/test all non-zero.
* `leakage_report.json`: `ok: true`.
* You inspected a random sample of images from each split with class-colour
  overlays and confirmed the per-class checklist above.

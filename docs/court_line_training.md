# Training the court-line segmentation model

> Start with the end-to-end guide: [`court_line_pipeline.md`](court_line_pipeline.md).

Two notebooks exist:

* `notebooks/court_line_segmentation_colab.ipynb` — original YOLOv8n workflow.
* `notebooks/court_line_segmentation_yolo11m_colab.ipynb` — **current
  recommended path** (YOLO11-seg, generated from
  `tools/build_colab_notebook.py`, configuration in
  `config/court_lines_training.yaml`). It trains `yolo11s-seg.pt` as a quick
  baseline and `yolo11m-seg.pt` as the production *candidate*.

Both are Google Colab GPU notebooks. They are self-contained and refuse to train
when the dataset is empty, invalid, or missing a class.

This project does **not** ship a trained court-line model. Everything below
becomes applicable only after real annotations exist (see
[`court_line_dataset.md`](court_line_dataset.md)).

## Preconditions

1. `python tools/prepare_court_line_dataset.py validate --root <raw>` passes with
   zero errors and all five classes present.
2. The split was produced with `... split ...` (or an equivalent manual split)
   so near-duplicate frames are not spread across train/val/test.
3. You accept that validation scores are split-specific, not a real-world
   accuracy guarantee.

## Colab flow

| Notebook section | What it does |
|---|---|
| 1–2 | GPU check, dependency install, Drive mount, project upload |
| 3–5 | Dataset upload/discovery, annotation validation, 70/20/10 split, class-name check |
| 6 | Draws labels so you can spot wrong classes and occlusions |
| 7 | Initialises `yolov8n-seg.pt` and chooses batch/imgsz from VRAM |
| 8 | Transfer-learning run (`AdamW`, cosine LR, early stopping, `amp`) |
| 9–10 | `val` and `test` metrics, test-image visualisations |
| 11 | Optional geometry check through `CourtLineGeometryEstimator` |
| 12–13 | Evaluation JSON, `court_lines_best.pt`, optional ONNX, Drive download |

Parameter choice implemented in the notebook:

| VRAM | batch | imgsz |
|---|---|---|
| ≥ 24 GiB | 32 | 960 |
| ≥ 14 GiB | 16 | 768 |
| ≥ 7 GiB | 8 | 640 |
| CPU / small GPU | 4 | 512 |

The notebook uses 100 epochs with `patience=30`, `mosaic=0.5`, no vertical flip
and no mixup. With fewer than ~100 reviewed images, reduce epochs and rely on
early stopping; do not expect a production model.

### Current YOLO11 notebook (recommended)

`notebooks/court_line_segmentation_yolo11m_colab.ipynb` uses the fixed
hyperparameters from `config/court_lines_training.yaml`:

`imgsz=960`, `epochs=120`, `patience=30`, `optimizer=AdamW`, `lr0=0.001`,
`cos_lr=true`, `mosaic=0.2`, `close_mosaic=15`, `mask_ratio=2`,
`overlap_mask=true`, `fliplr=0.5`, `flipud=0.0`, `mixup=0.0`,
`copy_paste=0.0`, `seed=42`.

It also chooses the batch size from measured GPU memory, runs a real short
one-epoch smoke test (catches CUDA/AMP/mask errors and measures step time and
peak memory) before full training, resumes from `weights/last.pt` if a run was
interrupted, writes validation previews for every test image, and copies the
checkpoint plus `training_provenance.json` to Drive. Cross-variant weights are
not transferable: `yolo11m-seg.pt` trains from its own COCO checkpoint, not from
the `yolo11s` run.

Do not claim training or metrics unless the notebook actually completed on real
reviewed annotations.

## Local training (alternative)

If you prefer a local GPU, Ultralytics accepts the same arguments. Use the
generated `dataset.yaml` and keep the ball model untouched:

```bash
yolo segment train data=data/court_lines/split/dataset.yaml \
  model=yolov8n-seg.pt imgsz=640 batch=8 epochs=100 \
  project=training/runs name=court_lines
```

The notebook remains the reference because it also performs validation gates,
geometry checks, report generation and export.

## Common failures

| Symptom | Cause / fix |
|---|---|
| `class ... has zero polygons` | Annotate every class; do not train a 5-class head with 4 classes. |
| mAP high on val, poor on a new venue | Leakage or too little diversity; group duplicates, add venues/colours. |
| CUDA OOM | Lower `batch` first, then `imgsz`; disable `cache`. |
| Drive I/O stalls | Copy the split to `/content` and update `data.yaml`'s `path`. |
| All masks collapse to thin lines | `mask_ratio` too high / polygons too thin; check annotation width and `imgsz`. |
| `seg` metrics missing | Ensure the dataset task is segmentation (polygon labels), not detection. |

## Export

The notebook saves `court_lines_best.pt` (Ultralytics format). Optional ONNX is
written next to it; ONNX is only useful if your deployment stack supports it.
Keep the PyTorch weights as the reference for the Python pipeline.

## What is *not* done here

* No synthetic labels were used to fake training data.
* No public single-class "court region" dataset was treated as five-class line
  supervision.
* No accuracy number is claimed until you run the notebook on your own
  annotated data.

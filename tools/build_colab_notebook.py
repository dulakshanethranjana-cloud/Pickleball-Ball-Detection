"""Generate the YOLO11 court-line Colab training/evaluation notebook.

Keeping the notebook generated from a small script makes cell contents easy to
review and diff.  The notebook trains an experiment candidate only; it does not
modify production configuration.

Usage::

    python tools/build_colab_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks" / "court_line_segmentation_yolo11m_colab.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


CELLS = [
    md(
        """
# Pickleball court-line segmentation — YOLO11-seg on Google Colab

Five classes: `0 baseline`, `1 sideline`, `2 kitchen_line`, `3 centerline`,
`4 other_court_line`.

This notebook **trains an experiment candidate only**. It does not edit
`config/settings.yaml`, the ball detector, `CourtSpec.classify` or the
IN/OUT/ON decision logic. A model is not production-ready until the dataset
gate, model evaluation and geometry benchmark all pass and a separate approval
is recorded.

Recommended order:

1. Build and review the dataset locally with
   `tools/ingest_court_line_images.py`, `tools/court_line_review_web.py`,
   `tools/validate_court_line_dataset.py` and
   `tools/prepare_court_line_dataset.py split`.
2. Upload the split folder (images/labels/dataset.yaml) to Drive.
3. Run this notebook top to bottom.
4. Run `tools/evaluate_court_line_model.py` and
   `tools/benchmark_court_geometry_pipeline.py` (or the cells below) on the
   resulting checkpoint, then use `tools/promote_court_line_model.py`.

`yolo11s-seg.pt` is the quick baseline. `yolo11m-seg.pt` is the candidate.
Cross-variant weights are not transferable, so each trains from its own COCO
checkpoint — never call this "fine-tuning s into m".
"""
    ),
    code(
        """
import json, os, platform, shutil, sys, time
from pathlib import Path

import torch

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info()
    print("GPU:", props.name)
    print(f"VRAM total: {total_b / 2**30:.1f} GiB | free: {free_b / 2**30:.1f} GiB")
print("Disk free (GB):", round(shutil.disk_usage("/content").free / 2**30, 1))
"""
    ),
    md("## 1. Install dependencies"),
    code(
        """
# Ultralytics YOLO11 support. Re-run after a Colab runtime reset.
!pip -q install "ultralytics>=8.3.0" pyyaml
import ultralytics
print("ultralytics:", ultralytics.__version__)
"""
    ),
    md("## 2. Mount Drive and define paths"),
    code(
        """
from google.colab import drive
drive.mount("/content/drive")

PROJECT_DIR = Path("/content/pickleball-detector")      # optional local clone
DRIVE_ROOT = Path("/content/drive/MyDrive/pickleball/court_lines")
SPLIT_DIR = DRIVE_ROOT / "split"
RUNS_DIR = DRIVE_ROOT / "runs"
EXPORT_DIR = DRIVE_ROOT / "exports"
TMP_RUNS = Path("/content/runs")

for folder in (RUNS_DIR, EXPORT_DIR, TMP_RUNS):
    folder.mkdir(parents=True, exist_ok=True)

# "yolo11s-seg.pt" = quick baseline, "yolo11m-seg.pt" = production candidate.
# Both are COCO-pretrained; cross-variant weights are NOT transferable.
BASELINE_VARIANT = "yolo11s-seg.pt"
CANDIDATE_VARIANT = "yolo11m-seg.pt"
# Stage 1: set MODEL_VARIANT = BASELINE_VARIANT for a fast end-to-end check.
# Stage 2: set MODEL_VARIANT = CANDIDATE_VARIANT for the production candidate.
MODEL_VARIANT = CANDIDATE_VARIANT
RUN_NAME = f"court_lines_{MODEL_VARIANT.removesuffix('.pt').replace('-', '_')}_v1"

DATASET_YAML = SPLIT_DIR / "dataset.colab.yaml"
print("Split:", SPLIT_DIR)
print("Model:", MODEL_VARIANT)
print("Run name:", RUN_NAME)
print("Other checkpoint:", BASELINE_VARIANT if MODEL_VARIANT != BASELINE_VARIANT else CANDIDATE_VARIANT)
"""
    ),
    md(
        """
## 3. Locate and verify the dataset

Expected layout:

```
split/
  images/train, images/val, images/test
  labels/train, labels/val, labels/test
  dataset.yaml
```

The cell fails early rather than training on a broken or empty dataset. It also
runs the repository dataset gate when the repository is available in Colab.
"""
    ),
    code(
        """
import yaml
from collections import Counter

CLASS_NAMES = ["baseline", "sideline", "kitchen_line", "centerline", "other_court_line"]
if not SPLIT_DIR.is_dir():
    raise FileNotFoundError(
        f"Dataset not found: {SPLIT_DIR}. Upload the reviewed split to Drive first."
    )

counts = Counter()
split_counts = {}
errors = []
for split in ("train", "val", "test"):
    image_dir = SPLIT_DIR / "images" / split
    label_dir = SPLIT_DIR / "labels" / split
    images = [p for p in image_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    labels = list(label_dir.glob("*.txt"))
    split_counts[split] = {"images": len(images), "labels": len(labels)}
    if not images:
        errors.append(f"{split}: no images")
    for label in labels:
        for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            try:
                class_id = int(float(parts[0]))
            except Exception:
                errors.append(f"{label}: non-numeric class")
                continue
            if class_id < 0 or class_id >= 5:
                errors.append(f"{label}: class id {class_id}")
                continue
            if len(parts) < 7 or (len(parts) - 1) % 2:
                errors.append(f"{label}: malformed polygon")
                continue
            counts[CLASS_NAMES[class_id]] += 1

print("Split counts:", json.dumps(split_counts, indent=2))
print("Instances per class:", dict(counts))
if errors:
    raise ValueError(f"Dataset gate failed with {len(errors)} error(s): {errors[:10]}")
if split_counts.get("test", {}).get("images", 0) == 0:
    raise ValueError("Test split is empty; do not train/evaluate without a held-out set.")
missing = [name for name in CLASS_NAMES if counts.get(name, 0) == 0]
if missing:
    raise ValueError(f"Classes with zero instances: {missing}")
small = {name: counts[name] for name in CLASS_NAMES if 0 < counts[name] < 25}
if small:
    print("WARNING: classes below 25 instances:", small)
print("Dataset structure looks usable.")

# Write a Colab-local YAML with an absolute path.
config = yaml.safe_load((SPLIT_DIR / "dataset.yaml").read_text(encoding="utf-8"))
config["path"] = str(SPLIT_DIR)
config["train"] = "images/train"
config["val"] = "images/val"
config["test"] = "images/test"
config["nc"] = 5
config["names"] = {i: name for i, name in enumerate(CLASS_NAMES)}
DATASET_YAML.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
print("Wrote", DATASET_YAML)

# Run the full repository gate if the repo is present.
gate_script = PROJECT_DIR / "tools" / "validate_court_line_dataset.py"
if gate_script.exists():
    import subprocess
    result = subprocess.run(
        [sys.executable, str(gate_script), "--root", str(SPLIT_DIR),
         "--split", str(SPLIT_DIR), "--assume-reviewed",
         "--min-images", "300", "--min-class-instances", "25"],
        capture_output=True, text=True,
    )
    print(result.stdout[-4000:])
    if result.returncode != 0:
        raise RuntimeError("Repository dataset gate failed.\\n" + result.stderr[-4000:])
else:
    print("Repository tools not found in Colab; using the inline structural gate above.")
"""
    ),
    md(
        """
## 4. Download the checkpoint and run a short GPU/memory smoke test

The smoke test uses a fraction of one epoch to catch CUDA/AMP/mask errors and
to measure step time and peak memory. The chosen batch size is then reused for
full training. This is a real measurement, not a guess.
"""
    ),
    code(
        """
from ultralytics.utils.downloads import attempt_download_asset
import ultralytics
from ultralytics import YOLO

attempt_download_asset(MODEL_VARIANT)
print("checkpoint ready:", MODEL_VARIANT)

def choose_batch():
    if not torch.cuda.is_available():
        return 4
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    if total_gb < 8:
        return 4
    if total_gb < 12:
        return 6
    if total_gb < 16:
        return 8
    if total_gb < 24:
        return 12
    if total_gb < 40:
        return 16
    return 24

BATCH = choose_batch()
print("Initial batch candidate:", BATCH)

smoke_model = YOLO(MODEL_VARIANT)
smoke_started = time.time()
smoke = smoke_model.train(
    data=str(DATASET_YAML),
    epochs=1,
    fraction=0.05,
    imgsz=960,
    batch=BATCH,
    optimizer="AdamW",
    lr0=0.001,
    cos_lr=True,
    mosaic=0.2,
    close_mosaic=15,
    mask_ratio=2,
    overlap_mask=True,
    fliplr=0.5,
    flipud=0.0,
    mixup=0.0,
    copy_paste=0.0,
    seed=42,
    amp=True,
    workers=2,
    plots=False,
    val=False,
    project=str(TMP_RUNS),
    name="smoke",
    exist_ok=True,
    verbose=True,
)
smoke_seconds = time.time() - smoke_started
peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
print(f"Smoke test finished in {smoke_seconds/60:.2f} min; peak allocated {peak_gb:.2f} GiB")
print("If this step OOMs, lower BATCH and re-run this cell.")
"""
    ),
    md(
        """
## 5. Full training

Exact required hyperparameters: `imgsz=960`, `epochs=120`, `patience=30`,
`optimizer=AdamW`, `lr0=0.001`, `cos_lr=True`, `mosaic=0.2`,
`close_mosaic=15`, `mask_ratio=2`, `overlap_mask=True`, `fliplr=0.5`,
`flipud=0.0`, `mixup=0.0`, `copy_paste=0.0`, `seed=42`.

Training is resumable: if the Drive run folder has a `last.pt`, re-running this
cell resumes instead of starting over. Checkpoints and the run directory are
written to Drive so a Colab disconnect does not lose everything.
"""
    ),
    code(
        """
RUN_DIR = RUNS_DIR / RUN_NAME
last_checkpoint = RUN_DIR / "weights" / "last.pt"

if last_checkpoint.exists():
    print("Resuming from", last_checkpoint)
    model = YOLO(str(last_checkpoint))
    results = model.train(resume=True)
else:
    print("Starting fresh training from", MODEL_VARIANT)
    model = YOLO(MODEL_VARIANT)
    results = model.train(
        data=str(DATASET_YAML),
        imgsz=960,
        epochs=120,
        patience=30,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        mosaic=0.2,
        close_mosaic=15,
        mask_ratio=2,
        overlap_mask=True,
        fliplr=0.5,
        flipud=0.0,
        mixup=0.0,
        copy_paste=0.0,
        seed=42,
        deterministic=True,
        batch=BATCH,
        amp=True,
        workers=4,
        cache=False,
        pretrained=True,
        val=True,
        plots=True,
        save_period=10,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
    )
print("run directory:", RUN_DIR)
print("best:", RUN_DIR / "weights" / "best.pt")
print("last:", RUN_DIR / "weights" / "last.pt")
"""
    ),
    md("## 6. Validate on the held-out test split"),
    code(
        """
best_path = RUN_DIR / "weights" / "best.pt"
if not best_path.exists():
    raise FileNotFoundError("best.pt missing; training did not finish successfully")

best_model = YOLO(str(best_path))
metrics = best_model.val(
    data=str(DATASET_YAML),
    split="test",
    imgsz=960,
    conf=0.25,
    iou=0.7,
    plots=True,
    save_json=True,
    project=str(RUNS_DIR),
    name=f"{RUN_NAME}_test_val",
    exist_ok=True,
    verbose=True,
)
print("results_dict:")
for key, value in (getattr(metrics, "results_dict", {}) or {}).items():
    print(f"  {key}: {value}")
print("speed:", getattr(metrics, "speed", None))
TEST_VAL_DIR = RUNS_DIR / f"{RUN_NAME}_test_val"
print("test artifacts:", TEST_VAL_DIR)
"""
    ),
    md(
        """
## 7. Save visual overlays for every test image

Overlays are written next to the run in Drive. Inspect them before making any
accuracy claim: mask mAP alone does not capture thin-line or geometry failures.
"""
    ),
    code(
        """
import cv2
import numpy as np

PREVIEW_DIR = RUNS_DIR / f"{RUN_NAME}_previews"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
test_images = sorted(
    p for p in (SPLIT_DIR / "images" / "test").glob("*")
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)
failures = []
for image_path in test_images:
    frame = cv2.imread(str(image_path))
    result = best_model.predict(source=frame, imgsz=960, conf=0.25, iou=0.7, verbose=False)[0]
    overlay = result.plot()
    cv2.imwrite(str(PREVIEW_DIR / f"{image_path.stem}.jpg"), overlay)
    if result.masks is None or len(result.masks) == 0:
        failures.append(image_path.name)
print(f"overlays: {len(test_images)} -> {PREVIEW_DIR}")
print(f"images with no predicted masks: {len(failures)}", failures[:20])
"""
    ),
    md(
        """
## 8. Export the best checkpoint and write provenance

This copies `best.pt`, the run configuration and metrics to Drive and records
checksums. It does **not** enable the model in production. After this, run the
geometry benchmark and the promotion gate locally or in the evaluation cell.
"""
    ),
    code(
        """
import hashlib

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

EXPORT_RUN = EXPORT_DIR / RUN_NAME
EXPORT_RUN.mkdir(parents=True, exist_ok=True)
for source, name in (
    (best_path, "best.pt"),
    (RUN_DIR / "weights" / "last.pt", "last.pt"),
    (RUN_DIR / "args.yaml", "args.yaml"),
    (RUN_DIR / "results.csv", "results.csv"),
):
    if source.exists():
        shutil.copy2(source, EXPORT_RUN / name)
if TEST_VAL_DIR.exists():
    shutil.copytree(TEST_VAL_DIR, EXPORT_RUN / "test_val", dirs_exist_ok=True)
if PREVIEW_DIR.exists():
    shutil.copytree(PREVIEW_DIR, EXPORT_RUN / "previews", dirs_exist_ok=True)

provenance = {
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "model_variant": MODEL_VARIANT,
    "run_name": RUN_NAME,
    "dataset_yaml": str(DATASET_YAML),
    "dataset_yaml_sha256": sha256(DATASET_YAML),
    "split_counts": split_counts,
    "instances_per_class": dict(counts),
    "checkpoint_sha256": sha256(best_path),
    "training_config": str(RUN_DIR / "args.yaml"),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "batch": BATCH,
    "smoke_test_seconds": smoke_seconds,
    "test_results_dict": {
        str(k): float(v)
        for k, v in (getattr(metrics, "results_dict", {}) or {}).items()
        if isinstance(v, (int, float))
    },
    "environment": {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
    },
    "production_enabled": False,
    "note": "Candidate only. Requires dataset gate, geometry benchmark and separate approval.",
}
(EXPORT_RUN / "training_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
print(json.dumps(provenance, indent=2))
print("exported to", EXPORT_RUN)
"""
    ),
    md(
        """
## 9. Resume after a disconnect

1. Re-run cells 1–4 (mount Drive, verify dataset, smoke test).
2. Run the training cell again. It detects `runs/<RUN_NAME>/weights/last.pt`
   on Drive and calls `model.train(resume=True)`.
3. Re-run validation, previews and export.

Do not claim training/evaluation results unless these cells actually completed.
Record the run name, checkpoint checksum, dataset manifest checksum and report
paths in the project documentation.
"""
    ),
]


def main() -> int:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "court_line_segmentation_yolo11m_colab.ipynb",
                "provenance": [],
                "toc_visible": True,
            },
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"wrote {TARGET} ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

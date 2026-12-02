"""Build a single-class Pickleball detection dataset from images.

Images from the Pickleball-class folders of public ball datasets are labelled
with two pretrained "teacher" models (both trained on Pickleball data). Boxes
from both teachers are merged with NMS. Images the teachers cannot label are
skipped unless they are explicitly listed as hard negatives.

Usage examples:
    python tools/label_dataset.py \
        --pickleball-dir data/raw/balls12k/Pickleball \
        --pickleball-dir data/raw/web \
        --frames-dir data/raw/samples \
        --negative-dir data/raw/balls12k/Tennis_Ball --max-negatives 120 \
        --out data/dataset

    python tools/label_dataset.py --frames-dir data/raw/samples --out data/dataset
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_TEACHERS = (
    # (weights, pickleball class ids)
    ("models/teachers/pickleball-person-yolov8n.pt", [1]),
    ("models/teachers/pickleball-12s.pt", [0]),
)


def iter_images(root: Path) -> list[Path]:
    if root.is_file() and root.suffix.lower() in IMAGE_SUFFIXES:
        return [root]
    if not root.exists():
        return []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def load_teachers(specs: list[str]):
    from ultralytics import YOLO

    teachers = []
    for spec in specs:
        path, _, id_text = spec.partition(":")
        ids = [int(v) for v in id_text.split(",") if v.strip()]
        model = YOLO(path)
        if not ids:
            ids = [i for i, n in model.names.items() if "ball" in str(n).lower()]
        teachers.append((path, model, ids))
        print(f"[teacher] {path} classes={model.names} using ids={ids}")
    return teachers


def merge_boxes(boxes: list[tuple[float, float, float, float, float]]) -> list[tuple[float, float, float, float, float]]:
    """boxes: (x, y, w, h, score) in pixels -> NMS-merged boxes."""
    if not boxes:
        return []
    xywh = np.array([[b[0], b[1], b[2], b[3]] for b in boxes], dtype=np.float32)
    scores = np.array([b[4] for b in boxes], dtype=np.float32)
    indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), score_threshold=0.01, nms_threshold=0.55)
    merged = []
    for i in np.array(indices).flatten():
        x, y, w, h = xywh[i]
        merged.append((float(x), float(y), float(w), float(h), float(scores[i])))
    return merged


def label_image(
    frame: np.ndarray,
    teachers,
    conf: float,
    imgsz: int,
    min_box_px: int,
) -> list[tuple[float, float, float, float, float]]:
    height, width = frame.shape[:2]
    boxes: list[tuple[float, float, float, float, float]] = []
    for _path, model, class_ids in teachers:
        results = model.predict(
            source=frame,
            imgsz=imgsz,
            conf=conf,
            classes=class_ids,
            device="cpu",
            verbose=False,
        )
        if not results:
            continue
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue
        xyxy = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), score in zip(xyxy, scores):
            x1 = float(np.clip(x1, 0, width - 1))
            y1 = float(np.clip(y1, 0, height - 1))
            x2 = float(np.clip(x2, 0, width - 1))
            y2 = float(np.clip(y2, 0, height - 1))
            w = x2 - x1
            h = y2 - y1
            if w < min_box_px or h < min_box_px:
                continue
            boxes.append((x1, y1, w, h, float(score)))
    return merge_boxes(boxes)


def write_yolo_label(path: Path, boxes, width: int, height: int) -> None:
    lines = []
    for x, y, w, h, _score in boxes:
        cx = (x + w / 2.0) / width
        cy = (y + h / 2.0) / height
        lines.append(f"0 {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def resize_if_needed(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame
    scale = max_side / longest
    return cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pickleball-dir", action="append", default=[], help="images known to contain a Pickleball (auto-labelled)")
    parser.add_argument("--frames-dir", action="append", default=[], help="video frames to auto-label (e.g. broadcast stills)")
    parser.add_argument("--negative-dir", action="append", default=[], help="hard-negative images (written with empty labels)")
    parser.add_argument("--out", type=Path, default=Path("data/dataset"))
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--min-box-px", type=int, default=10)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--max-per-source", type=int, default=0, help="cap images per source dir (0 = all)")
    parser.add_argument("--max-negatives", type=int, default=150)
    parser.add_argument(
        "--teacher",
        action="append",
        default=[],
        help="teacher spec path[:class_ids], repeatable (default: both bundled teachers)",
    )
    parser.add_argument("--clean", action="store_true", help="delete existing images/labels first")
    args = parser.parse_args(argv)

    out: Path = args.out
    images_train = out / "images" / "train"
    images_val = out / "images" / "val"
    labels_train = out / "labels" / "train"
    labels_val = out / "labels" / "val"
    if args.clean and out.exists():
        shutil.rmtree(out)
    for folder in (images_train, images_val, labels_train, labels_val):
        folder.mkdir(parents=True, exist_ok=True)

    teacher_specs = args.teacher or [f"{p}:{','.join(map(str, ids))}" for p, ids in DEFAULT_TEACHERS]
    teachers = load_teachers(teacher_specs)

    rng = random.Random(args.seed)
    tasks: list[tuple[Path, bool]] = []  # (path, is_negative)
    for directory in args.pickleball_dir + args.frames_dir:
        files = iter_images(Path(directory))
        if args.max_per_source:
            files = files[: args.max_per_source]
        tasks.extend((p, False) for p in files)
        print(f"[source] {directory}: {len(files)} images")
    negatives: list[Path] = []
    for directory in args.negative_dir:
        negatives.extend(iter_images(Path(directory)))
    rng.shuffle(negatives)
    tasks.extend((p, True) for p in negatives[: args.max_negatives])
    print(f"[source] negatives: {min(len(negatives), args.max_negatives)} images")

    rng.shuffle(tasks)
    started = time.time()
    kept = 0
    boxes_total = 0
    skipped = 0
    negative_kept = 0
    for index, (path, is_negative) in enumerate(tasks, start=1):
        frame = cv2.imread(str(path))
        if frame is None:
            skipped += 1
            continue
        frame = resize_if_needed(frame, args.max_side)
        height, width = frame.shape[:2]
        boxes = [] if is_negative else label_image(frame, teachers, args.conf, args.imgsz, args.min_box_px)
        if not boxes and not is_negative:
            skipped += 1
            continue
        is_val = rng.random() < args.val_fraction
        split_images = images_val if is_val else images_train
        split_labels = labels_val if is_val else labels_train
        target_image = split_images / f"{kept:05d}_{path.stem[:40]}.jpg"
        if target_image.exists():
            target_image = split_images / f"{kept:05d}_{path.stem[:30]}_{index}.jpg"
        cv2.imwrite(str(target_image), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        write_yolo_label(split_labels / (target_image.stem + ".txt"), boxes, width, height)
        kept += 1
        if is_negative:
            negative_kept += 1
        boxes_total += len(boxes)
        if index % 50 == 0 or index == len(tasks):
            print(
                f"[label] {index}/{len(tasks)} kept={kept} boxes={boxes_total} "
                f"skipped={skipped} elapsed={time.time() - started:.0f}s"
            )

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {out.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: pickleball",
                "",
            ]
        ),
        encoding="utf-8",
    )
    n_train = len(list(images_train.glob('*.jpg')))
    n_val = len(list(images_val.glob('*.jpg')))
    print(
        f"[done] images={kept} (train={n_train}, val={n_val}, negatives={negative_kept}) "
        f"boxes={boxes_total} skipped_unlabelled={skipped}"
    )
    print(f"[done] dataset yaml: {data_yaml}")
    if kept < 50:
        print("[warn] very few labelled images - collect more Pickleball images", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

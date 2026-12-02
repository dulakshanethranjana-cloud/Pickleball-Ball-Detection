"""Compare ball detectors on one labelled YOLO split.

This is a measurement harness, not a training script.  Every model is run on
the same images with the same image size and confidence floor, then matched to
ground-truth boxes with IoU >= 0.5.

Example::

    python tools/benchmark_ball_models.py --data data/dataset --limit 300

Caveat printed with the report: the validation split is match-disjoint from
training but was also used for model selection of the project weights.  Treat
the numbers as a relative comparison, not an independent real-world accuracy
claim.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = [
    "models/pickleball_yolov8n.pt",
    "models/pickleball_yolov8n_ft2.pt",
    "models/teachers/pickleball-12s.pt",
    "models/teachers/pickleball-person-yolov8n.pt",
    "models/pretrained/yolov8n.pt",
]


def read_boxes(path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cx, cy, bw, bh = (float(v) for v in parts[1:])
        except ValueError:
            continue
        boxes.append(
            (
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            )
        )
    return boxes


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def match_image(
    predictions: list[tuple[tuple[float, float, float, float], float]],
    truths: list[tuple[float, float, float, float]],
    threshold: float,
) -> tuple[list[tuple[float, bool]], list[float], int, int]:
    """Return confidence/tp pairs, matched IoUs and FP/FN for one image."""

    predictions = sorted(predictions, key=lambda item: item[1], reverse=True)
    used: set[int] = set()
    pairs: list[tuple[float, bool]] = []
    matched_ious: list[float] = []
    false_positives = 0
    for box, confidence in predictions:
        best_index, best_iou = -1, 0.0
        for index, truth in enumerate(truths):
            if index in used:
                continue
            value = iou(box, truth)
            if value > best_iou:
                best_index, best_iou = index, value
        if best_index >= 0 and best_iou >= threshold:
            used.add(best_index)
            pairs.append((confidence, True))
            matched_ious.append(best_iou)
        else:
            pairs.append((confidence, False))
            false_positives += 1
    return pairs, matched_ious, false_positives, len(truths) - len(used)


def average_precision(pairs: list[tuple[float, bool]], total_truths: int) -> float:
    if total_truths == 0 or not pairs:
        return 0.0
    pairs.sort(key=lambda item: item[0], reverse=True)
    tp = fp = 0
    recalls, precisions = [0.0], [1.0]
    for _, is_tp in pairs:
        if is_tp:
            tp += 1
        else:
            fp += 1
        recalls.append(tp / total_truths)
        precisions.append(tp / max(1, tp + fp))
    ap = 0.0
    for index in range(1, len(recalls)):
        ap += (recalls[index] - recalls[index - 1]) * precisions[index]
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/dataset")
    parser.add_argument("--split", default="val")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--operating-conf", type=float, default=0.25)
    parser.add_argument("--eval-conf", type=float, default=0.05)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    images_dir = args.data / "images" / args.split
    labels_dir = args.data / "labels" / args.split
    images = sorted(
        path for path in images_dir.iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"no images under {images_dir}")

    truths: list[list[tuple[float, float, float, float]]] = []
    sizes: list[tuple[int, int]] = []
    for image in images:
        frame = cv2.imread(str(image))
        if frame is None:
            raise SystemExit(f"could not read {image}")
        height, width = frame.shape[:2]
        sizes.append((width, height))
        truths.append(read_boxes(labels_dir / f"{image.stem}.txt", width, height))
    total_truths = sum(len(boxes) for boxes in truths)
    empty_images = sum(1 for boxes in truths if not boxes)
    print(
        f"dataset={args.data} split={args.split} images={len(images)} "
        f"boxes={total_truths} empty={empty_images} imgsz={args.imgsz}"
    )

    report: dict = {
        "dataset": str(args.data.resolve()),
        "split": args.split,
        "images": len(images),
        "ground_truth_boxes": total_truths,
        "empty_images": empty_images,
        "imgsz": args.imgsz,
        "operating_conf": args.operating_conf,
        "eval_conf": args.eval_conf,
        "match_iou": args.match_iou,
        "caveat": (
            "Validation is match-disjoint from training but guided model selection "
            "for the project weights; this is a relative benchmark, not independent "
            "real-world accuracy."
        ),
        "models": {},
    }

    for model_path in args.models:
        path = Path(model_path)
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        model = YOLO(str(path))
        class_ids = [
            index
            for index, name in model.names.items()
            if "pickle" in str(name).lower() or "ball" in str(name).lower()
        ] or sorted(model.names)
        started = time.perf_counter()
        results = model.predict(
            source=[str(image) for image in images],
            imgsz=args.imgsz,
            conf=args.eval_conf,
            classes=class_ids,
            device=args.device,
            stream=True,
            verbose=False,
        )
        per_image = []
        for result in results:
            boxes = []
            if result.boxes is not None and len(result.boxes) > 0:
                xyxy = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                boxes = [
                    (tuple(float(v) for v in box), float(score))
                    for box, score in zip(xyxy, confs)
                ]
            per_image.append(boxes)
        elapsed = time.perf_counter() - started

        pairs: list[tuple[float, bool]] = []
        ious: list[float] = []
        for predictions, truth in zip(per_image, truths):
            image_pairs, image_ious, _, _ = match_image(predictions, truth, args.match_iou)
            pairs.extend(image_pairs)
            ious.extend(image_ious)

        op_tp = sum(1 for conf, is_tp in pairs if conf >= args.operating_conf and is_tp)
        op_fp = sum(1 for conf, is_tp in pairs if conf >= args.operating_conf and not is_tp)
        op_fn = total_truths - op_tp
        precision = op_tp / max(1, op_tp + op_fp)
        recall = op_tp / max(1, total_truths)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        ap50 = average_precision(pairs, total_truths)
        entry = {
            "path": str(path),
            "classes": {str(i): str(model.names[i]) for i in class_ids},
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "map50": round(ap50, 4),
            "tp": op_tp,
            "fp": op_fp,
            "fn": op_fn,
            "mean_matched_iou": round(float(statistics.fmean(ious)), 4) if ious else None,
            "elapsed_s": round(elapsed, 2),
            "ms_per_image": round(1000.0 * elapsed / max(1, len(images)), 1),
        }
        report["models"][path.name] = entry
        print(
            f"[{path.name}] P={precision:.3f} R={recall:.3f} F1={f1:.3f} "
            f"mAP50={ap50:.3f} TP={op_tp} FP={op_fp} FN={op_fn} "
            f"{entry['ms_per_image']} ms/img"
        )

    out = args.out or (PROJECT_ROOT / "runs" / "ball_model_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

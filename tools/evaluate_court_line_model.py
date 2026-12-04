"""Evaluate a trained court-line segmentation model on the held-out test split.

Reports per-class mask precision/recall/mAP50/mAP50-95, inference time, GPU
memory, failed images, thin-line recall by line-width bucket, and writes a
visual overlay for every test image.  Metrics come from an actual Ultralytics
validation run; nothing is estimated or fabricated.

Example
-------
    python tools/evaluate_court_line_model.py \
        --model models/court_lines_best.pt \
        --data data/court_lines/split/dataset.yaml \
        --out output/court_lines_eval
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from court_line_dataset import COURT_LINE_CLASSES, IMAGE_SUFFIXES, parse_seg_line  # noqa: E402
from court_line_sources import sha256_file, write_json  # noqa: E402
from pickleball_ai.segmentation import CourtLineSegmenter, draw_segmentation  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_split(data_yaml: Path, split: str) -> tuple[Path, Path, Path]:
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    root = Path(str(payload.get("path") or data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    entry = payload.get(split) or f"images/{split}"
    image_dir = Path(str(entry))
    if not image_dir.is_absolute():
        image_dir = (root / image_dir).resolve()
    label_dir = root / "labels" / split
    return root, image_dir, label_dir


def read_gt_instances(label_path: Path, width: int, height: int) -> list[dict]:
    instances: list[dict] = []
    if not label_path.exists():
        return instances
    for line_no, line in enumerate(label_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        class_id, polygon, _ = parse_seg_line(line, line_no)
        if class_id is None or polygon is None:
            continue
        pixels = np.column_stack([polygon[:, 0] * width, polygon[:, 1] * height]).astype(np.float32)
        rect = cv2.minAreaRect(pixels)
        (_, _), (rect_w, rect_h), _ = rect
        instances.append(
            {
                "class_id": int(class_id),
                "class_name": COURT_LINE_CLASSES[int(class_id)],
                "polygon_px": pixels,
                "width_px": float(min(rect_w, rect_h)),
                "area_px": float(cv2.contourArea(pixels.astype(np.int32))),
            }
        )
    return instances


def rasterize(polygon_px: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(polygon_px).astype(np.int32)], 1)
    return mask


def width_bucket(width_px: float) -> str:
    if width_px < 4:
        return "lt_4px"
    if width_px < 8:
        return "4_8px"
    if width_px < 16:
        return "8_16px"
    return "gte_16px"


def _metric_arrays(metrics: Any) -> dict:
    target = getattr(metrics, "seg", None) or metrics
    result: dict[str, Any] = {}
    for key in ("p", "r", "f1", "ap50", "ap"):
        values = getattr(target, key, None)
        if values is not None:
            try:
                result[key] = [round(float(value), 5) for value in values]
            except TypeError:
                result[key] = None
    return result


def _confusion_matrix(metrics: Any, out_dir: Path) -> Optional[str]:
    matrix = getattr(metrics, "confusion_matrix", None)
    if matrix is None:
        return None
    data = getattr(matrix, "matrix", None)
    if data is None:
        return None
    try:
        array = np.asarray(data)
        target = out_dir / "confusion_matrix.npy"
        np.save(target, array)
        # Also save a small CSV for tools that do not read .npy.
        np.savetxt(out_dir / "confusion_matrix.csv", array, delimiter=",", fmt="%d")
        return str(target)
    except Exception:  # noqa: BLE001
        return None


def evaluate(args: argparse.Namespace) -> dict:
    from ultralytics import YOLO
    import torch

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"dataset yaml not found: {data_yaml}")
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"model not found: {model_path}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays = out_dir / "overlays"
    overlays.mkdir(parents=True, exist_ok=True)

    root, image_dir, label_dir = resolve_split(data_yaml, args.split)
    images = sorted(path for path in image_dir.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise RuntimeError(f"no test images in {image_dir}")

    report: dict[str, Any] = {
        "generated_at": _now(),
        "model": str(model_path.resolve()),
        "model_sha256": sha256_file(model_path),
        "data": str(data_yaml.resolve()),
        "data_sha256": sha256_file(data_yaml),
        "split": args.split,
        "images": len(images),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "device": args.device,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "ultralytics": getattr(__import__("ultralytics"), "__version__", "unknown"),
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }

    # --- actual held-out validation -------------------------------------
    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = YOLO(str(model_path))
        val_metrics = model.val(
            data=str(data_yaml),
            split=args.split,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            plots=True,
            save_json=True,
            project=str(out_dir),
            name="val",
            exist_ok=True,
            verbose=False,
        )
        names = getattr(val_metrics, "names", None) or getattr(model, "names", {}) or {}
        arrays = _metric_arrays(val_metrics)
        per_class = {}
        class_ids = sorted(int(key) for key in names)
        for position, class_id in enumerate(class_ids):
            name = str(names[class_id])
            per_class[name] = {
                key: (values[position] if values and position < len(values) else None)
                for key, values in arrays.items()
            }
        report["metrics"] = {
            "results_dict": {
                str(key): float(value)
                for key, value in (getattr(val_metrics, "results_dict", {}) or {}).items()
                if isinstance(value, (int, float, np.floating))
            },
            "per_class": per_class,
            "speed_ms": {
                str(key): round(float(value), 3)
                for key, value in (getattr(val_metrics, "speed", {}) or {}).items()
            },
            "confusion_matrix": _confusion_matrix(val_metrics, val_dir),
        }
    except Exception as exc:  # noqa: BLE001
        report["validation_error"] = f"{type(exc).__name__}: {exc}"
        report["metrics"] = None

    # --- per-image inference, overlays, failure and thin-line analysis ---
    segmenter = CourtLineSegmenter(
        model_path,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    latencies: list[float] = []
    per_image: list[dict] = []
    failed: list[dict] = []
    thin = {
        bucket: {"gt": 0, "matched": 0, "iou_sum": 0.0}
        for bucket in ("lt_4px", "4_8px", "8_16px", "gte_16px")
    }
    thin_by_class: dict[str, dict[str, dict]] = defaultdict(
        lambda: {
            bucket: {"gt": 0, "matched": 0, "iou_sum": 0.0}
            for bucket in ("lt_4px", "4_8px", "8_16px", "gte_16px")
        }
    )
    class_predictions: Counter = Counter()
    class_gt: Counter = Counter()
    started_all = time.perf_counter()
    for index, image_path in enumerate(images):
        buffer = np.fromfile(str(image_path), dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None:
            failed.append({"image": image_path.name, "reason": "decode_failed"})
            continue
        height, width = frame.shape[:2]
        gt = read_gt_instances(label_dir / f"{image_path.stem}.txt", width, height)
        for instance in gt:
            class_gt[instance["class_name"]] += 1
        segmentation = segmenter.predict(frame)
        latencies.append(float(segmentation.inference_ms))
        predicted_names = {line.class_name for line in segmentation.lines}
        for line in segmentation.lines:
            class_predictions[line.class_name] += 1
        missing = sorted({instance["class_name"] for instance in gt} - predicted_names)
        entry = {
            "image": image_path.name,
            "gt_instances": len(gt),
            "predicted_instances": len(segmentation.lines),
            "missing_classes": missing,
            "inference_ms": round(float(segmentation.inference_ms), 3),
            "counts": segmentation.counts(),
            "mean_confidence": round(
                float(np.mean([line.confidence for line in segmentation.lines])), 4
            )
            if segmentation.lines
            else 0.0,
            "failed": bool(segmentation.empty),
        }
        per_image.append(entry)
        if segmentation.empty:
            failed.append(
                {
                    "image": image_path.name,
                    "reason": "no_lines_predicted",
                    "gt_instances": len(gt),
                }
            )
        elif missing:
            failed.append(
                {
                    "image": image_path.name,
                    "reason": "missing_gt_classes",
                    "missing": missing,
                    "gt_instances": len(gt),
                }
            )
        overlay = draw_segmentation(frame, segmentation, alpha=0.4)
        cv2.putText(
            overlay,
            f"{image_path.name} | {segmentation.inference_ms:.1f} ms",
            (10, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(overlays / f"{image_path.stem}.jpg"), overlay)

        # Thin-line recall: match each GT polygon to the predicted mask of its class.
        shape = (height, width)
        for instance in gt:
            gt_mask = rasterize(instance["polygon_px"], shape)
            predicted_mask = segmentation.class_masks.get(instance["class_id"])
            if predicted_mask is None:
                iou = 0.0
            else:
                predicted_binary = (predicted_mask > 0).astype(np.uint8)
                intersection = int(np.count_nonzero(gt_mask & predicted_binary))
                union = int(np.count_nonzero(gt_mask | predicted_binary))
                iou = intersection / union if union else 0.0
            bucket = width_bucket(instance["width_px"])
            thin[bucket]["gt"] += 1
            thin_by_class[instance["class_name"]][bucket]["gt"] += 1
            if iou >= 0.25:
                thin[bucket]["matched"] += 1
                thin[bucket]["iou_sum"] += iou
                thin_by_class[instance["class_name"]][bucket]["matched"] += 1
                thin_by_class[instance["class_name"]][bucket]["iou_sum"] += iou

    def finish(block: dict) -> dict:
        for values in block.values():
            gt_count = values["gt"]
            matched = values["matched"]
            values["recall_iou25"] = round(matched / gt_count, 4) if gt_count else None
            values["mean_iou_matched"] = (
                round(values["iou_sum"] / matched, 4) if matched else None
            )
            values.pop("iou_sum", None)
        return block

    elapsed = time.perf_counter() - started_all
    report["inference"] = {
        "count": len(latencies),
        "mean_ms": round(statistics.mean(latencies), 3) if latencies else None,
        "p50_ms": round(statistics.median(latencies), 3) if latencies else None,
        "p95_ms": round(
            sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))], 3
        )
        if latencies
        else None,
        "max_ms": round(max(latencies), 3) if latencies else None,
        "wall_seconds": round(elapsed, 2),
        "gpu_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if torch.cuda.is_available()
        else None,
        "gpu_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1)
        if torch.cuda.is_available()
        else None,
    }
    report["predictions"] = {
        "per_class": dict(class_predictions),
        "ground_truth_per_class": dict(class_gt),
        "per_image": per_image,
        "failed_count": len(failed),
        "failed": failed,
    }
    report["thin_lines"] = {
        "definition": "GT band width from cv2.minAreaRect; match requires IoU >= 0.25 with same-class prediction",
        "buckets": finish(thin),
        "by_class": {name: finish(block) for name, block in thin_by_class.items()},
    }
    report["overlays"] = str(overlays.resolve())
    report["overlay_count"] = len(per_image)
    report["ok"] = bool(report.get("metrics")) and len(per_image) > 0

    write_json(out_dir / "model_eval_report.json", report)
    write_markdown(out_dir / "model_eval_report.md", report)
    return report


def write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# Court-line model evaluation",
        "",
        f"Generated: {report['generated_at']}",
        f"Model: `{report['model']}` (sha256 `{report['model_sha256'][:16]}...`)",
        f"Dataset: `{report['data']}` split `{report['split']}`",
        f"Images: {report['images']} · imgsz {report['imgsz']} · conf {report['conf']}",
        f"Environment: {report['environment']}",
        "",
    ]
    metrics = report.get("metrics")
    if not metrics:
        lines.extend(["## Validation failed", "", f"`{report.get('validation_error')}`", ""])
    else:
        results = metrics.get("results_dict", {})
        lines.extend(["## Mask metrics", "", "| metric | value |", "|--------|-------|"])
        for key, value in sorted(results.items()):
            lines.append(f"| {key} | {value:.4f} |")
        lines.extend(
            [
                "",
                "## Per class",
                "",
                "| class | precision | recall | mAP50 | mAP50-95 |",
                "|-------|-----------|--------|-------|----------|",
            ]
        )
        for name, values in metrics.get("per_class", {}).items():
            lines.append(
                "| {name} | {p} | {r} | {ap50} | {ap} |".format(
                    name=name,
                    p=_fmt(values.get("p")),
                    r=_fmt(values.get("r")),
                    ap50=_fmt(values.get("ap50")),
                    ap=_fmt(values.get("ap")),
                )
            )
        lines.extend(
            [
                "",
                f"Confusion matrix: {metrics.get('confusion_matrix') or 'not available'}",
                f"Validation speed (ms): {metrics.get('speed_ms')}",
            ]
        )
    inference = report["inference"]
    lines.extend(
        [
            "",
            "## Inference",
            "",
            f"* Mean / p50 / p95: {inference['mean_ms']} / {inference['p50_ms']} / {inference['p95_ms']} ms",
            f"* GPU peak allocated: {inference['gpu_peak_allocated_mb']} MB",
            f"* GPU peak reserved: {inference['gpu_peak_reserved_mb']} MB",
            f"* Failed images: {report['predictions']['failed_count']} / {report['images']}",
            f"* Overlays: {report['overlays']}",
            "",
            "## Thin-line recall (IoU >= 0.25)",
            "",
            "| bucket | GT | matched | recall | mean IoU |",
            "|--------|----|---------|--------|----------|",
        ]
    )
    for bucket, values in report["thin_lines"]["buckets"].items():
        lines.append(
            f"| {bucket} | {values['gt']} | {values['matched']} | "
            f"{values['recall_iou25']} | {values['mean_iou_matched']} |"
        )
    lines.extend(
        [
            "",
            "Accuracy numbers above come from the executed validation run. Any "
            "production decision still requires the geometry benchmark and the "
            "promotion gates.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, help="dataset.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default="output/court_lines_eval")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    try:
        report = evaluate(args)
    except Exception as exc:  # noqa: BLE001
        print(f"evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: report[key] for key in ("ok", "images", "overlays")}, indent=2))
    print(f"report: {Path(args.out) / 'model_eval_report.json'}")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

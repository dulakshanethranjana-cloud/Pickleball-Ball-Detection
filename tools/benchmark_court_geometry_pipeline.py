"""Compare segmentation-driven court geometry with the classical fallback.

For every held-out test image this runs:

1. reference geometry from the human five-class labels (GT polygons -> the
   existing :class:`CourtLineGeometryEstimator`),
2. the trained segmentation model -> the same estimator,
3. the classical OpenCV/Hough :class:`CourtBoundaryDetector` fallback,

then measures corner localization error, corner jitter (when frame groups are
available), line-to-paint alignment, kitchen/centre consistency in feet, failure
rate and latency.  Model selection must use this report, not mask mAP alone.

Example
-------
    python tools/benchmark_court_geometry_pipeline.py \
        --model models/court_lines_best.pt \
        --data data/court_lines/split/dataset.yaml \
        --raw data/court_lines/raw \
        --out output/court_lines_geometry_benchmark
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from court_line_dataset import (  # noqa: E402
    COURT_LINE_CLASSES,
    IMAGE_SUFFIXES,
    load_frame_groups,
    parse_seg_line,
)
from court_line_sources import sha256_file, write_json  # noqa: E402
from pickleball_ai.detection.court_boundary_detector import CourtBoundaryDetector  # noqa: E402
from pickleball_ai.geometry.court_geometry import CourtSpec  # noqa: E402
from pickleball_ai.geometry.perspective_transform import (  # noqa: E402
    apply_homography,
    homography_from_points,
    order_quad,
)
from pickleball_ai.segmentation import (  # noqa: E402
    CourtLineGeometryEstimator,
    CourtLineSegmentation,
    CourtLineSegmenter,
    LinePrediction,
    draw_geometry,
)

KITCHEN_FROM_NET_FT = 7.0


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
    return root, image_dir, root / "labels" / split


def gt_segmentation(label_path: Path, width: int, height: int) -> CourtLineSegmentation:
    segmentation = CourtLineSegmentation(image_shape=(height, width))
    if not label_path.exists():
        return segmentation
    for line_no, line in enumerate(label_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        class_id, polygon, _ = parse_seg_line(line, line_no)
        if class_id is None or polygon is None:
            continue
        pixels = np.column_stack([polygon[:, 0] * width, polygon[:, 1] * height])
        bbox = (
            float(pixels[:, 0].min()),
            float(pixels[:, 1].min()),
            float(pixels[:, 0].max()),
            float(pixels[:, 1].max()),
        )
        segmentation.lines.append(
            LinePrediction(
                class_id=int(class_id),
                class_name=COURT_LINE_CLASSES[int(class_id)],
                confidence=1.0,
                polygon=pixels,
                area_px=float(cv2.contourArea(pixels.astype(np.int32))),
                bbox=bbox,
            )
        )
    return segmentation


def classical_geometry(
    detector: CourtBoundaryDetector, frame: np.ndarray, court: CourtSpec, min_score: float
) -> tuple[Any, float]:
    started = time.perf_counter()
    detection = detector.detect(frame)
    elapsed = (time.perf_counter() - started) * 1000.0
    from pickleball_ai.segmentation.court_line_geometry import CourtLineGeometry

    geometry = CourtLineGeometry(image_shape=frame.shape[:2])
    geometry.used_fallback = True
    if detection.found and detection.corners_px is not None and detection.score >= min_score:
        ordered = order_quad(detection.corners_px)
        try:
            court_to_img = homography_from_points(np.asarray(court.corners, float), ordered)
            geometry = CourtLineGeometry(
                corners_px=ordered,
                homography_court_to_img=court_to_img,
                homography_img_to_court=np.linalg.inv(court_to_img),
                reliable=True,
                confidence=float(detection.score),
                used_fallback=True,
                image_shape=frame.shape[:2],
                reasons=[],
            )
        except (ValueError, np.linalg.LinAlgError):
            geometry.reasons.append("degenerate classical homography")
    else:
        geometry.reasons.append(
            "classical detector did not find a supported quadrilateral"
            if not detection.found
            else f"classical score {detection.score:.3f} < {min_score}"
        )
    geometry.confidence = float(detection.score)
    return geometry, elapsed


def ideal_segments(court: CourtSpec) -> dict[int, list[tuple[tuple[float, float], tuple[float, float]]]]:
    width, length = court.width_ft, court.length_ft
    kitchen_a = length / 2 - KITCHEN_FROM_NET_FT
    kitchen_b = length / 2 + KITCHEN_FROM_NET_FT
    return {
        0: [((0.0, 0.0), (width, 0.0)), ((0.0, length), (width, length))],
        1: [((0.0, 0.0), (0.0, length)), ((width, 0.0), (width, length))],
        2: [((0.0, kitchen_a), (width, kitchen_a)), ((0.0, kitchen_b), (width, kitchen_b))],
        3: [
            ((width / 2, 0.0), (width / 2, kitchen_a)),
            ((width / 2, kitchen_b), (width / 2, length)),
        ],
    }


def _sample_segment(
    start: tuple[float, float], end: tuple[float, float], count: int = 40
) -> np.ndarray:
    return np.asarray(
        [
            (start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1]))
            for t in np.linspace(0.02, 0.98, count)
        ],
        dtype=np.float64,
    )


def line_support(
    geometry: Any, frame: np.ndarray, court: CourtSpec, white_mask: np.ndarray, max_px: float = 7.0
) -> dict:
    if geometry.homography_court_to_img is None:
        return {
            "mean_px": None,
            "p90_px": None,
            "support_fraction": 0.0,
            "by_class": {},
        }
    diagonal = float(math.hypot(frame.shape[1], frame.shape[0]))
    distance = cv2.distanceTransform(
        cv2.dilate(white_mask, np.ones((3, 3), np.uint8)), cv2.DIST_L2, 5
    )
    all_errors: list[float] = []
    by_class: dict[str, dict] = {}
    for class_id, segments in ideal_segments(court).items():
        errors: list[float] = []
        for start, end in segments:
            points = apply_homography(geometry.homography_court_to_img, _sample_segment(start, end))
            for x, y in points:
                xi = int(np.clip(round(x), 0, frame.shape[1] - 1))
                yi = int(np.clip(round(y), 0, frame.shape[0] - 1))
                errors.append(float(distance[yi, xi]))
        all_errors.extend(errors)
        by_class[COURT_LINE_CLASSES[class_id]] = {
            "mean_px": round(statistics.mean(errors), 2) if errors else None,
            "p90_px": round(sorted(errors)[int(0.9 * (len(errors) - 1))], 2) if errors else None,
            "support_fraction": round(
                sum(1 for value in errors if value <= max_px) / len(errors), 4
            )
            if errors
            else 0.0,
        }
    return {
        "mean_px": round(statistics.mean(all_errors), 2) if all_errors else None,
        "p90_px": round(sorted(all_errors)[int(0.9 * (len(all_errors) - 1))], 2)
        if all_errors
        else None,
        "support_fraction": round(
            sum(1 for value in all_errors if value <= max_px) / len(all_errors), 4
        )
        if all_errors
        else 0.0,
        "threshold_px": max_px,
        "diagonal_px": round(diagonal, 1),
        "by_class": by_class,
    }


def internal_consistency_ft(
    geometry: Any, court: CourtSpec, white_mask: np.ndarray, max_search_px: float = 30.0
) -> dict:
    """Project ideal kitchen/centre lines and measure their fit to white paint."""

    empty = {
        "kitchen_error_ft": None,
        "center_error_ft": None,
        "kitchen_samples": 0,
        "center_samples": 0,
    }
    if geometry.homography_court_to_img is None or geometry.homography_img_to_court is None:
        return empty
    try:
        from scipy.spatial import cKDTree
    except ImportError:  # pragma: no cover - scipy is optional
        return empty
    pixels = cv2.findNonZero(white_mask)
    if pixels is None:
        return empty
    tree = cKDTree(pixels.reshape(-1, 2))
    width, length = court.width_ft, court.length_ft
    kitchen_a = length / 2 - KITCHEN_FROM_NET_FT
    kitchen_b = length / 2 + KITCHEN_FROM_NET_FT
    kitchen_points = np.vstack(
        [
            _sample_segment((0.0, kitchen_a), (width, kitchen_a)),
            _sample_segment((0.0, kitchen_b), (width, kitchen_b)),
        ]
    )
    center_points = np.vstack(
        [
            _sample_segment((width / 2, 0.0), (width / 2, kitchen_a)),
            _sample_segment((width / 2, kitchen_b), (width / 2, length)),
        ]
    )

    def errors_for(points: np.ndarray, axis: str) -> tuple[list[float], int]:
        projected = apply_homography(geometry.homography_court_to_img, points)
        distances, indices = tree.query(projected, k=1, distance_upper_bound=max_search_px)
        valid = np.isfinite(distances)
        if not np.any(valid):
            return [], 0
        nearest = pixels.reshape(-1, 2)[indices[valid]].astype(np.float64)
        snapped = apply_homography(geometry.homography_img_to_court, nearest)
        if axis == "y":
            ideal = points[valid][:, 1]
            error = np.abs(snapped[:, 1] - ideal)
        else:
            ideal = points[valid][:, 0]
            error = np.abs(snapped[:, 0] - ideal)
        return [float(value) for value in error], int(np.count_nonzero(valid))

    kitchen_errors, kitchen_samples = errors_for(kitchen_points, "y")
    center_errors, center_samples = errors_for(center_points, "x")
    return {
        "kitchen_error_ft": round(statistics.median(kitchen_errors), 3)
        if kitchen_errors
        else None,
        "center_error_ft": round(statistics.median(center_errors), 3)
        if center_errors
        else None,
        "kitchen_samples": kitchen_samples,
        "center_samples": center_samples,
    }


def corner_metrics(reference: Any, predicted: Any) -> dict:
    if reference.corners_px is None or predicted.corners_px is None:
        return {"mean_px": None, "rmse_px": None, "mean_fraction": None, "per_corner_px": None}
    ref = order_quad(reference.corners_px)
    pred = order_quad(predicted.corners_px)
    distances = np.linalg.norm(ref - pred, axis=1)
    diagonal = float(math.hypot(*(ref.max(axis=0) - ref.min(axis=0))))
    return {
        "mean_px": round(float(distances.mean()), 2),
        "rmse_px": round(float(np.sqrt(np.mean(distances**2))), 2),
        "mean_fraction": round(float(distances.mean() / diagonal), 5) if diagonal else None,
        "per_corner_px": [round(float(value), 2) for value in distances],
        "reference_diagonal_px": round(diagonal, 1),
    }


def _draw_model(canvas: np.ndarray, geometry: Any, court: CourtSpec, colour: tuple[int, int, int]) -> None:
    if geometry.homography_court_to_img is None:
        return
    for segments in ideal_segments(court).values():
        for start, end in segments:
            points = apply_homography(geometry.homography_court_to_img, [start, end]).astype(int)
            cv2.line(canvas, tuple(points[0]), tuple(points[1]), colour, 2, cv2.LINE_AA)
    if geometry.corners_px is not None:
        for x, y in geometry.corners_px:
            cv2.circle(canvas, (int(x), int(y)), 5, colour, -1, cv2.LINE_AA)


def draw_comparison(
    frame: np.ndarray,
    reference: Any,
    predicted: Any,
    classical: Any,
    target: Path,
) -> None:
    canvas = frame.copy()
    court = CourtSpec()
    _draw_model(canvas, reference, court, (0, 255, 0))
    _draw_model(canvas, predicted, court, (255, 128, 0))
    _draw_model(canvas, classical, court, (0, 255, 255))
    y = 24
    for label, colour in (
        ("GT reference", (0, 255, 0)),
        ("segmentation", (255, 128, 0)),
        ("classical", (0, 255, 255)),
    ):
        cv2.putText(canvas, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
        y += 22
    cv2.imwrite(str(target), canvas)


def percentile(values: list[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    values = sorted(values)
    index = min(len(values) - 1, max(0, int(round(fraction * (len(values) - 1)))))
    return round(values[index], 3)


def summarise(rows: list[dict], latencies: dict[str, list[float]], jitter: Optional[list[float]]) -> dict:
    def collect(path: tuple[str, ...]) -> list[float]:
        values = []
        for row in rows:
            value: Any = row
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                values.append(float(value))
        return values

    reference_rows = [row for row in rows if row["reference_reliable"]]
    seg_reliable = sum(1 for row in reference_rows if row["segmentation"]["reliable"])
    cls_reliable = sum(1 for row in reference_rows if row["classical"]["reliable"])
    return {
        "images": len(rows),
        "images_with_reference": len(reference_rows),
        "segmentation_reliability": round(seg_reliable / len(reference_rows), 4)
        if reference_rows
        else None,
        "classical_reliability": round(cls_reliable / len(reference_rows), 4)
        if reference_rows
        else None,
        "segmentation_failure_rate": round(1 - seg_reliable / len(reference_rows), 4)
        if reference_rows
        else None,
        "classical_failure_rate": round(1 - cls_reliable / len(reference_rows), 4)
        if reference_rows
        else None,
        "corner_error_px_mean": round(statistics.mean(collect(("segmentation", "corner", "mean_px"))), 2)
        if collect(("segmentation", "corner", "mean_px"))
        else None,
        "corner_error_px_median": percentile(collect(("segmentation", "corner", "mean_px")), 0.5),
        "corner_error_px_p95": percentile(collect(("segmentation", "corner", "mean_px")), 0.95),
        "classical_corner_error_px_mean": round(
            statistics.mean(collect(("classical", "corner", "mean_px"))), 2
        )
        if collect(("classical", "corner", "mean_px"))
        else None,
        "corner_error_fraction_mean": round(
            statistics.mean(collect(("segmentation", "corner", "mean_fraction"))), 5
        )
        if collect(("segmentation", "corner", "mean_fraction"))
        else None,
        "classical_corner_error_fraction_mean": round(
            statistics.mean(collect(("classical", "corner", "mean_fraction"))), 5
        )
        if collect(("classical", "corner", "mean_fraction"))
        else None,
        "line_alignment_px_mean": round(
            statistics.mean(collect(("segmentation", "line_support", "mean_px"))), 2
        )
        if collect(("segmentation", "line_support", "mean_px"))
        else None,
        "classical_line_alignment_px_mean": round(
            statistics.mean(collect(("classical", "line_support", "mean_px"))), 2
        )
        if collect(("classical", "line_support", "mean_px"))
        else None,
        "kitchen_error_ft_median": percentile(
            collect(("segmentation", "internal", "kitchen_error_ft")), 0.5
        ),
        "classical_kitchen_error_ft_median": percentile(
            collect(("classical", "internal", "kitchen_error_ft")), 0.5
        ),
        "center_error_ft_median": percentile(
            collect(("segmentation", "internal", "center_error_ft")), 0.5
        ),
        "classical_center_error_ft_median": percentile(
            collect(("classical", "internal", "center_error_ft")), 0.5
        ),
        "internal_line_error_ft_median": percentile(
            collect(("segmentation", "internal_line_error_ft")), 0.5
        ),
        "corner_jitter_px_mean": round(statistics.mean(jitter), 2) if jitter else None,
        "corner_jitter_groups": len(jitter) if jitter is not None else 0,
        "latency_ms": {
            name: {
                "mean": round(statistics.mean(values), 2) if values else None,
                "p95": percentile(values, 0.95),
            }
            for name, values in latencies.items()
        },
        "gate_note": (
            "Selection must consider reliability, corner error, jitter and "
            "kitchen/centre consistency together with mask metrics."
        ),
    }


def run(args: argparse.Namespace) -> dict:
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(data_yaml)
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = out_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    _, image_dir, label_dir = resolve_split(data_yaml, args.split)
    images = sorted(path for path in image_dir.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise RuntimeError(f"no test images in {image_dir}")

    segmenter = CourtLineSegmenter(
        model_path, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device
    )
    estimator = CourtLineGeometryEstimator(min_confidence=args.min_confidence, require_internal=False)
    classical = CourtBoundaryDetector()
    court = CourtSpec()
    groups: dict[str, str] = {}
    if args.raw:
        groups, _ = load_frame_groups(args.raw, args.groups or None)
    elif args.groups:
        groups, _ = load_frame_groups(args.groups, args.groups)

    rows: list[dict] = []
    latencies: dict[str, list[float]] = defaultdict(list)
    group_corners: dict[str, list[np.ndarray]] = defaultdict(list)
    for image_path in images:
        buffer = np.fromfile(str(image_path), dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None:
            rows.append({"image": image_path.name, "error": "decode_failed"})
            continue
        height, width = frame.shape[:2]
        reference = estimator.estimate(
            gt_segmentation(label_dir / f"{image_path.stem}.txt", width, height),
            court,
            frame_shape=(height, width),
        )
        predicted_started = time.perf_counter()
        segmentation = segmenter.predict(frame)
        predicted_geometry = estimator.estimate(segmentation, court, frame_shape=(height, width))
        segmentation_ms = (time.perf_counter() - predicted_started) * 1000.0
        classical_geom, classical_ms = classical_geometry(
            classical, frame, court, args.classical_min_score
        )
        white_mask = classical.white_line_mask(frame)
        threshold = max(4.0, 0.008 * math.hypot(width, height))
        seg_support = line_support(predicted_geometry, frame, court, white_mask, threshold)
        cls_support = line_support(classical_geom, frame, court, white_mask, threshold)
        seg_internal = internal_consistency_ft(predicted_geometry, court, white_mask)
        cls_internal = internal_consistency_ft(classical_geom, court, white_mask)
        row = {
            "image": image_path.name,
            "reference_reliable": bool(reference.reliable),
            "reference_reasons": list(reference.reasons),
            "segmentation": {
                "reliable": bool(predicted_geometry.reliable),
                "reasons": list(predicted_geometry.reasons),
                "confidence": round(float(predicted_geometry.confidence), 4),
                "corner": corner_metrics(reference, predicted_geometry),
                "line_support": seg_support,
                "internal": seg_internal,
                "internal_line_error_ft": round(float(predicted_geometry.internal_line_error_ft), 3)
                if math.isfinite(float(predicted_geometry.internal_line_error_ft))
                else None,
                "estimator_alignment_px": round(float(predicted_geometry.line_alignment_px), 2)
                if math.isfinite(float(predicted_geometry.line_alignment_px))
                else None,
                "inference_and_estimate_ms": round(segmentation_ms, 2),
            },
            "classical": {
                "reliable": bool(classical_geom.reliable),
                "reasons": list(classical_geom.reasons),
                "confidence": round(float(classical_geom.confidence), 4),
                "corner": corner_metrics(reference, classical_geom),
                "line_support": cls_support,
                "internal": cls_internal,
                "detect_ms": round(classical_ms, 2),
            },
        }
        rows.append(row)
        latencies["segmentation"].append(segmentation_ms)
        latencies["classical"].append(classical_ms)
        if (
            groups.get(image_path.name)
            and reference.reliable
            and predicted_geometry.corners_px is not None
        ):
            group_corners[groups[image_path.name]].append(order_quad(predicted_geometry.corners_px))
        draw_comparison(
            frame,
            reference,
            predicted_geometry,
            classical_geometry,
            overlay_dir / f"{image_path.stem}.jpg",
        )

    jitter_values: list[float] = []
    for corners in group_corners.values():
        if len(corners) < 2:
            continue
        stack = np.asarray(corners)
        jitter_values.append(float(np.mean(np.std(stack, axis=0))))
    summary = summarise(rows, latencies, jitter_values)
    report = {
        "generated_at": _now(),
        "model": str(model_path.resolve()),
        "model_sha256": sha256_file(model_path),
        "data": str(data_yaml.resolve()),
        "split": args.split,
        "images": len(images),
        "parameters": {
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "classical_min_score": args.classical_min_score,
            "min_confidence": args.min_confidence,
        },
        "environment": {
            "python": sys.version.split()[0],
            "actual_segmentation_used": True,
            "actual_classical_fallback_used": True,
        },
        "summary": summary,
        "per_image": rows,
        "overlays": str(overlay_dir.resolve()),
        "ok": len(rows) > 0 and summary["images_with_reference"] > 0,
        "note": (
            "Reference geometry is derived from human labels, not from a camera "
            "calibration file. Classical and segmentation rows use the same "
            "images and the same estimator-based corner comparison."
        ),
    }
    write_json(out_dir / "geometry_benchmark.json", report)
    with (out_dir / "geometry_benchmark.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "image",
                "reference_reliable",
                "seg_reliable",
                "seg_corner_px",
                "seg_corner_fraction",
                "seg_line_support_px",
                "seg_kitchen_error_ft",
                "seg_center_error_ft",
                "cls_reliable",
                "cls_corner_px",
                "cls_corner_fraction",
                "cls_line_support_px",
                "cls_kitchen_error_ft",
                "cls_center_error_ft",
                "seg_ms",
                "cls_ms",
            ]
        )
        for row in rows:
            if row.get("error"):
                continue
            writer.writerow(
                [
                    row["image"],
                    row["reference_reliable"],
                    row["segmentation"]["reliable"],
                    row["segmentation"]["corner"]["mean_px"],
                    row["segmentation"]["corner"]["mean_fraction"],
                    row["segmentation"]["line_support"]["mean_px"],
                    row["segmentation"]["internal"]["kitchen_error_ft"],
                    row["segmentation"]["internal"]["center_error_ft"],
                    row["classical"]["reliable"],
                    row["classical"]["corner"]["mean_px"],
                    row["classical"]["corner"]["mean_fraction"],
                    row["classical"]["line_support"]["mean_px"],
                    row["classical"]["internal"]["kitchen_error_ft"],
                    row["classical"]["internal"]["center_error_ft"],
                    row["segmentation"]["inference_and_estimate_ms"],
                    row["classical"]["detect_ms"],
                ]
            )
    write_markdown(out_dir / "geometry_benchmark.md", report)
    return report


def write_markdown(path: Path, report: dict) -> None:
    summary = report["summary"]
    lines = [
        "# Court geometry benchmark: segmentation vs classical fallback",
        "",
        f"Generated: {report['generated_at']}",
        f"Model: `{report['model']}` (sha256 `{report['model_sha256'][:16]}...`)",
        f"Test images: {report['images']} · reference geometry available: {summary['images_with_reference']}",
        "",
        "| metric | segmentation | classical |",
        "|--------|--------------|-----------|",
        f"| reliability | {summary['segmentation_reliability']} | {summary['classical_reliability']} |",
        f"| failure rate | {summary['segmentation_failure_rate']} | {summary['classical_failure_rate']} |",
        f"| corner error mean (px) | {summary['corner_error_px_mean']} | {summary['classical_corner_error_px_mean']} |",
        f"| corner error mean (% diagonal) | {summary['corner_error_fraction_mean']} | {summary['classical_corner_error_fraction_mean']} |",
        f"| line-to-paint mean (px) | {summary['line_alignment_px_mean']} | {summary['classical_line_alignment_px_mean']} |",
        f"| kitchen error median (ft) | {summary['kitchen_error_ft_median']} | {summary['classical_kitchen_error_ft_median']} |",
        f"| centre error median (ft) | {summary['center_error_ft_median']} | {summary['classical_center_error_ft_median']} |",
        "",
        f"* Segmentation corner error p50/p95: {summary.get('corner_error_px_median')} / {summary.get('corner_error_px_p95')} px",
        f"* Segmentation internal line error median: {summary['internal_line_error_ft_median']} ft",
        f"* Corner jitter mean: {summary['corner_jitter_px_mean']} px over {summary['corner_jitter_groups']} frame groups",
        f"* Latency: {summary['latency_ms']}",
        "",
        summary["gate_note"],
        "",
        "Overlays are in `overlays/`: green = GT reference, orange = segmentation, yellow = classical.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--raw", default="", help="raw root with frame_groups.json")
    parser.add_argument("--groups", default="", help="explicit frame_groups.json")
    parser.add_argument("--out", default="output/court_lines_geometry_benchmark")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--classical-min-score", type=float, default=0.45)
    args = parser.parse_args(argv)
    try:
        report = run(args)
    except Exception as exc:  # noqa: BLE001
        print(f"benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report["summary"], indent=2))
    print(f"report: {Path(args.out) / 'geometry_benchmark.json'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

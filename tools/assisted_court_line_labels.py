"""Propose court-line segmentation labels from a classical boundary detection.

This is an *assistant*, not an annotator.  It projects an idealised court model
onto a detected quadrilateral and writes candidate polygons to
``labels_assisted/`` plus a preview image.  Every proposal must be reviewed by a
human before it is copied into ``labels/``: occlusion, wrong orientation and a
badly detected quad all produce wrong labels.

Usage::

    python tools/assisted_court_line_labels.py \
        --images data/court_lines/raw/images --out data/court_lines/raw \
        --orientation auto
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from court_line_dataset import (  # noqa: E402
    COURT_LINE_CLASSES,
    IMAGE_SUFFIXES,
    parse_seg_line,
)
from pickleball_ai.detection.court_boundary_detector import CourtBoundaryDetector  # noqa: E402
from pickleball_ai.geometry.court_geometry import CourtSpec  # noqa: E402
from pickleball_ai.geometry.perspective_transform import (  # noqa: E402
    apply_homography,
    homography_from_points,
)

COURT_WIDTH_FT = 20.0
COURT_LENGTH_FT = 44.0
KITCHEN_FROM_NET_FT = 7.0
LINE_WIDTH_FT = 2.0 / 12.0
HALF_LINE_FT = LINE_WIDTH_FT / 2.0

COLORS = {
    0: (0, 0, 255),
    1: (0, 200, 0),
    2: (255, 128, 0),
    3: (0, 255, 255),
    4: (255, 0, 255),
}


def _band(x1: float, y1: float, x2: float, y2: float) -> list[tuple[float, float]]:
    """Rectangle of half-width ``HALF_LINE_FT`` around a court segment."""
    dx, dy = x2 - x1, y2 - y1
    length = float(np.hypot(dx, dy))
    if length < 1e-9:
        return []
    nx, ny = -dy / length * HALF_LINE_FT, dx / length * HALF_LINE_FT
    return [
        (x1 + nx, y1 + ny),
        (x2 + nx, y2 + ny),
        (x2 - nx, y2 - ny),
        (x1 - nx, y1 - ny),
    ]


def _inner_edge_band(a: tuple[float, float], b: tuple[float, float], axis: int, sign: int) -> list[tuple[float, float]]:
    """Band for a boundary line painted *inside* the court rectangle.

    ``axis`` is 0 for a baseline (constant y) and 1 for a sideline (constant x);
    ``sign`` picks which side the paint extends to.
    """
    (x1, y1), (x2, y2) = a, b
    if axis == 0:
        y_inner = y1 + sign * LINE_WIDTH_FT
        return [(x1, y1), (x2, y1), (x2, y_inner), (x1, y_inner)]
    x_inner = x1 + sign * LINE_WIDTH_FT
    return [(x1, y1), (x1, y2), (x_inner, y2), (x_inner, y1)]


def court_line_model(orientation: str) -> list[tuple[int, list[tuple[float, float]]]]:
    """Ideal line bands in court feet for an ``end`` or ``side`` camera view.

    ``end`` looks down the 44 ft axis, ``side`` looks across the 20 ft axis.
    Boundary lines are painted inside the 20 x 44 ft rectangle; kitchen and
    centre lines are centred on their court position.
    """
    if orientation == "end":
        spec = CourtSpec(width_ft=COURT_WIDTH_FT, length_ft=COURT_LENGTH_FT)
        w, length = spec.width_ft, spec.length_ft
        kitchen_a, kitchen_b = length / 2 - KITCHEN_FROM_NET_FT, length / 2 + KITCHEN_FROM_NET_FT
        lines: list[tuple[int, list[tuple[float, float]]]] = [
            (0, _inner_edge_band((0, 0), (w, 0), axis=0, sign=1)),
            (0, _inner_edge_band((0, length), (w, length), axis=0, sign=-1)),
            (1, _inner_edge_band((0, 0), (0, length), axis=1, sign=1)),
            (1, _inner_edge_band((w, 0), (w, length), axis=1, sign=-1)),
            (2, _band(0, kitchen_a, w, kitchen_a)),
            (2, _band(0, kitchen_b, w, kitchen_b)),
            (3, _band(w / 2, 0, w / 2, kitchen_a)),
            (3, _band(w / 2, kitchen_b, w / 2, length)),
        ]
    elif orientation == "side":
        spec = CourtSpec(width_ft=COURT_LENGTH_FT, length_ft=COURT_WIDTH_FT)
        length, w = spec.width_ft, spec.length_ft
        kitchen_a, kitchen_b = length / 2 - KITCHEN_FROM_NET_FT, length / 2 + KITCHEN_FROM_NET_FT
        lines = [
            (0, _inner_edge_band((0, 0), (0, w), axis=1, sign=1)),
            (0, _inner_edge_band((length, 0), (length, w), axis=1, sign=-1)),
            (1, _inner_edge_band((0, 0), (length, 0), axis=0, sign=1)),
            (1, _inner_edge_band((0, w), (length, w), axis=0, sign=-1)),
            (2, _band(kitchen_a, 0, kitchen_a, w)),
            (2, _band(kitchen_b, 0, kitchen_b, w)),
            (3, _band(0, w / 2, kitchen_a, w / 2)),
            (3, _band(kitchen_b, w / 2, length, w / 2)),
        ]
    else:
        raise ValueError("orientation must be 'end' or 'side'")
    return [(cls, band) for cls, band in lines if band]


def guess_orientation(corners_px: np.ndarray) -> str:
    corners = np.asarray(corners_px, dtype=np.float64)
    top = np.linalg.norm(corners[1] - corners[0])
    right = np.linalg.norm(corners[2] - corners[1])
    bottom = np.linalg.norm(corners[3] - corners[2])
    left = np.linalg.norm(corners[0] - corners[3])
    horizontal = (top + bottom) * 0.5
    vertical = (left + right) * 0.5
    return "end" if horizontal <= vertical else "side"


def _clip(polygon: np.ndarray, width: int, height: int) -> np.ndarray | None:
    rect = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    cnt = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    area, clipped = cv2.intersectConvexConvex(cnt, rect)
    if clipped is None or area <= 0:
        return None
    points = clipped.reshape(-1, 2)
    if len(points) < 3:
        return None
    return points.astype(np.float64)


def propose_line_polygons(
    corners_px: np.ndarray,
    frame_shape: tuple[int, int],
    orientation: str = "auto",
) -> tuple[dict[int, list[np.ndarray]], str]:
    """Return pixel-space polygons per class and the orientation used."""

    corners = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    used = guess_orientation(corners) if orientation == "auto" else orientation
    if used == "end":
        model = np.array(
            [[0, 0], [COURT_WIDTH_FT, 0], [COURT_WIDTH_FT, COURT_LENGTH_FT], [0, COURT_LENGTH_FT]],
            dtype=np.float64,
        )
    else:
        model = np.array(
            [[0, 0], [COURT_LENGTH_FT, 0], [COURT_LENGTH_FT, COURT_WIDTH_FT], [0, COURT_WIDTH_FT]],
            dtype=np.float64,
        )
    h = homography_from_points(model, corners)
    height, width = frame_shape[:2]
    result: dict[int, list[np.ndarray]] = {}
    for class_id, band in court_line_model(used):
        projected = apply_homography(h, band)
        clipped = _clip(projected, width, height)
        if clipped is None:
            continue
        result.setdefault(class_id, []).append(clipped)
    return result, used


def _label_line(class_id: int, polygon: np.ndarray, width: int, height: int) -> str:
    coords = polygon.copy()
    coords[:, 0] = np.clip(coords[:, 0] / max(1, width), 0.0, 1.0)
    coords[:, 1] = np.clip(coords[:, 1] / max(1, height), 0.0, 1.0)
    values = " ".join(f"{value:.6f}" for value in coords.reshape(-1))
    return f"{class_id} {values}"


def _preview(frame: np.ndarray, polygons: dict[int, list[np.ndarray]], orientation: str) -> np.ndarray:
    canvas = frame.copy()
    overlay = frame.copy()
    for class_id, items in polygons.items():
        color = COLORS.get(class_id, (255, 255, 255))
        for polygon in items:
            pts = polygon.astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(canvas, [pts], True, color, 2)
    canvas = cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0)
    y = 24
    for class_id, name in enumerate(COURT_LINE_CLASSES):
        cv2.putText(canvas, name, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[class_id], 2, cv2.LINE_AA)
        y += 22
    cv2.putText(canvas, f"orientation={orientation}  REVIEW REQUIRED", (10, y + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="directory of images")
    parser.add_argument("--out", required=True, help="dataset root (labels_assisted/ created)")
    parser.add_argument("--orientation", choices=("auto", "end", "side"), default="auto")
    parser.add_argument("--min-score", type=float, default=0.45)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    image_dir = Path(args.images)
    out = Path(args.out)
    label_dir = out / "labels_assisted"
    preview_dir = out / "previews"
    label_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    detector = CourtBoundaryDetector()
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.limit:
        images = images[: args.limit]
    manifest = []
    written = 0
    for image_path in images:
        frame = cv2.imread(str(image_path))
        if frame is None:
            manifest.append({"image": image_path.name, "status": "unreadable"})
            continue
        target = label_dir / f"{image_path.stem}.txt"
        if target.exists() and not args.overwrite:
            manifest.append({"image": image_path.name, "status": "exists"})
            continue
        detection = detector.detect(frame)
        if not detection.found or detection.score < args.min_score:
            manifest.append(
                {
                    "image": image_path.name,
                    "status": "no-detection",
                    "score": round(float(detection.score), 4),
                    "method": detection.method,
                }
            )
            continue
        polygons, used = propose_line_polygons(
            detection.corners_px, frame.shape[:2], args.orientation
        )
        height, width = frame.shape[:2]
        lines = [
            _label_line(class_id, polygon, width, height)
            for class_id, items in sorted(polygons.items())
            for polygon in items
        ]
        issues = [
            issue
            for line in lines
            for issue in parse_seg_line(line)[2]
        ]
        if not lines or any(issue.severity == "error" for issue in issues):
            manifest.append(
                {"image": image_path.name, "status": "invalid-proposal", "score": round(float(detection.score), 4)}
            )
            continue
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cv2.imwrite(str(preview_dir / f"{image_path.stem}.jpg"), _preview(frame, polygons, used))
        manifest.append(
            {
                "image": image_path.name,
                "status": "proposed",
                "score": round(float(detection.score), 4),
                "method": detection.method,
                "orientation": used,
                "polygons": {COURT_LINE_CLASSES[c]: len(items) for c, items in polygons.items()},
                "classes_proposed": [
                    COURT_LINE_CLASSES[c] for c in sorted(polygons) if 0 <= c < len(COURT_LINE_CLASSES)
                ],
                "manual_required": [
                    COURT_LINE_CLASSES[c]
                    for c in range(len(COURT_LINE_CLASSES))
                    if c not in polygons
                ],
                "needs_review": True,
                "review_status": "pending",
            }
        )
        written += 1
    (out / "assisted_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(images), "proposed": written}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

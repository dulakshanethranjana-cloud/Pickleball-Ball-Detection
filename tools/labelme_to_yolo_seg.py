"""Convert Labelme polygon/rectangle JSON into YOLO-seg labels.

Use this for manual corrections and for adding ``other_court_line`` instances
that the assisted tool cannot propose.  Labels must be one of the five class
names (aliases are accepted); unknown labels are errors, never silently
dropped.

Example::

    python tools/labelme_to_yolo_seg.py \
        --images data/court_lines/raw/images \
        --jsons data/court_lines/raw/json \
        --out data/court_lines/raw/labels

Labelme saves the JSON next to the image by default; in that case use
``--jsons data/court_lines/raw/images`` (only ``*.json`` files are read).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from court_line_dataset import CLASS_ALIASES, COURT_LINE_CLASSES, IMAGE_SUFFIXES


def class_id_for(label: str) -> int | None:
    key = str(label).strip().lower().replace(" ", "_")
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    if key in COURT_LINE_CLASSES:
        return COURT_LINE_CLASSES.index(key)
    return None


def _polygon_points(shape: dict) -> np.ndarray | None:
    points = np.asarray(shape.get("points", []), dtype=np.float64).reshape(-1, 2)
    shape_type = str(shape.get("shape_type", "polygon")).lower()
    if shape_type == "rectangle" and len(points) == 2:
        (x1, y1), (x2, y2) = points
        return np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64
        )
    if shape_type == "polygon" and len(points) >= 3:
        return points
    return None


def convert_file(json_path: Path, width: int, height: int) -> tuple[list[str], list[str]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    lines: list[str] = []
    errors: list[str] = []
    for shape in data.get("shapes", []):
        label = shape.get("label", "")
        class_id = class_id_for(label)
        if class_id is None:
            errors.append(
                f"{json_path.name}: unknown label {label!r} "
                f"(use {', '.join(COURT_LINE_CLASSES)})"
            )
            continue
        points = _polygon_points(shape)
        if points is None:
            errors.append(
                f"{json_path.name}: label {label!r} is not a polygon or rectangle"
            )
            continue
        normalized = points / np.array([width, height], dtype=np.float64)
        if np.any(normalized < -1e-6) or np.any(normalized > 1.0 + 1e-6):
            errors.append(
                f"{json_path.name}: {label!r} has points outside the image"
            )
            continue
        normalized = np.clip(normalized, 0.0, 1.0)
        values = " ".join(f"{value:.6f}" for value in normalized.reshape(-1))
        lines.append(f"{class_id} {values}")
    return lines, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="directory with the images")
    parser.add_argument("--jsons", default=None, help="directory with Labelme JSON")
    parser.add_argument("--out", required=True, help="output labels directory")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--append",
        action="store_true",
        help="append converted polygons to an existing label (e.g. add class 4 only)",
    )
    args = parser.parse_args(argv)

    images_dir = Path(args.images)
    json_dir = Path(args.jsons) if args.jsons else images_dir
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not images_dir.is_dir() or not json_dir.is_dir():
        print("images/jsons directory does not exist", file=sys.stderr)
        return 2

    image_lookup = {
        path.stem: path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    }
    report = {"converted": [], "empty": [], "errors": [], "missing_images": []}
    for json_path in sorted(json_dir.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        image_path = image_lookup.get(json_path.stem)
        if image_path is None:
            report["missing_images"].append(json_path.name)
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            report["errors"].append(f"{json_path.name}: cannot read image")
            continue
        height, width = image.shape[:2]
        lines, errors = convert_file(json_path, width, height)
        if errors:
            report["errors"].extend(errors)
            continue
        target = out / f"{image_path.stem}.txt"
        if args.overwrite:
            target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        elif args.append:
            existing = target.read_text(encoding="utf-8") if target.exists() else ""
            if existing and not existing.endswith("\n"):
                existing += "\n"
            target.write_text(existing + "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        elif target.exists():
            report["errors"].append(f"{target.name}: label exists (use --overwrite or --append)")
            continue
        else:
            target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if lines:
            report["converted"].append(image_path.name)
        else:
            report["empty"].append(image_path.name)

    report_path = out.parent / "labelme_conversion_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "converted": len(report["converted"]),
                "empty": len(report["empty"]),
                "errors": len(report["errors"]),
                "missing_images": len(report["missing_images"]),
                "report": str(report_path),
            },
            indent=2,
        )
    )
    return 0 if not report["errors"] and not report["missing_images"] else 1


if __name__ == "__main__":
    sys.exit(main())

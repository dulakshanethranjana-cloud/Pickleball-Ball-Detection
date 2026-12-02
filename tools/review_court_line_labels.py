"""Review assisted court-line labels before they enter the dataset.

Every label in ``labels_assisted/`` is a *suggestion*.  This tool shows the
image with the proposed polygons, colour-coded by class, and requires an
explicit key press per image.  Only accepted labels are copied into
``labels/``.  Results are stored in ``review_status.json`` so work can resume.

Keys:
    A  accept and copy to labels/ (warns if a different label already exists)
    W  overwrite an existing different label, then accept
    R  reject (label is not copied; file is left untouched)
    S  skip for now
    Q  quit

Example::

    python tools/review_court_line_labels.py --root data/court_lines/raw
    python tools/review_court_line_labels.py --root data/court_lines/raw \
        --labels labels --start 40     # re-check manual edits, e.g. class 4
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from court_line_dataset import (
    COURT_LINE_CLASSES,
    IMAGE_SUFFIXES,
    parse_seg_line,
)

COLORS = {
    0: (0, 0, 255),
    1: (0, 200, 0),
    2: (255, 128, 0),
    3: (0, 255, 255),
    4: (255, 0, 255),
}


def load_status(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"review status must be a JSON object: {path}")
    return data


def save_status(path: Path, status: dict) -> None:
    path.write_text(json.dumps(status, indent=2, sort_keys=True), encoding="utf-8")


def read_label(label_path: Path) -> tuple[dict[int, list[np.ndarray]], list[str]]:
    polygons: dict[int, list[np.ndarray]] = {}
    errors: list[str] = []
    if not label_path.exists():
        return polygons, errors
    for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        class_id, polygon, issues = parse_seg_line(line, line_no)
        errors.extend(
            f"line {issue.line}: {issue.message}"
            for issue in issues
            if issue.severity == "error"
        )
        if polygon is not None and class_id is not None:
            polygons.setdefault(class_id, []).append(polygon)
    return polygons, errors


def promote_label(source: Path, target: Path, overwrite: bool = False) -> str:
    """Copy a reviewed label.  Never clobbers a different label silently."""

    if not source.exists():
        return "missing"
    text = source.read_text(encoding="utf-8")
    if target.exists():
        if target.read_text(encoding="utf-8") == text:
            return "already-copied"
        if not overwrite:
            return "exists-different"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return "copied"


def render_review(
    image: np.ndarray,
    polygons: dict[int, list[np.ndarray]],
    errors: list[str],
    title: str,
) -> tuple[np.ndarray, dict[str, int]]:
    """Draw colour-coded polygons, a class legend and review instructions."""

    canvas = image.copy()
    overlay = image.copy()
    height, width = canvas.shape[:2]
    counts = {name: 0 for name in COURT_LINE_CLASSES}
    for class_id, items in polygons.items():
        color = COLORS.get(class_id, (255, 255, 255))
        name = COURT_LINE_CLASSES[class_id] if 0 <= class_id < len(COURT_LINE_CLASSES) else str(class_id)
        counts[name] = counts.get(name, 0) + len(items)
        for polygon in items:
            points = (polygon * [width, height]).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [points], color)
            cv2.polylines(canvas, [points], True, color, 2)
    canvas = cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0)

    panel = canvas.copy()
    cv2.rectangle(panel, (0, 0), (min(width, 430), 190), (20, 20, 20), -1)
    canvas = cv2.addWeighted(panel, 0.75, canvas, 0.25, 0)
    y = 24
    cv2.putText(canvas, "REVIEW REQUIRED - suggestions only", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    y += 26
    for class_id, name in enumerate(COURT_LINE_CLASSES):
        text = f"{name}: {counts.get(name, 0)}"
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    COLORS[class_id], 1, cv2.LINE_AA)
        y += 20
    if errors:
        cv2.putText(canvas, f"LABEL ERRORS: {len(errors)} (fix before accepting)",
                    (10, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 255), 1, cv2.LINE_AA)
        y += 24
    cv2.putText(canvas, "A accept  W overwrite  R reject  S skip  Q quit",
                (10, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

    footer = canvas.copy()
    cv2.rectangle(footer, (0, height - 34), (width, height), (20, 20, 20), -1)
    canvas = cv2.addWeighted(footer, 0.75, canvas, 0.25, 0)
    cv2.putText(canvas, title[:120], (10, height - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas, counts


def _entry(status: dict, name: str) -> str:
    value = status.get(name, {})
    return value.get("status", "pending") if isinstance(value, dict) else "pending"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="dataset root (images/, labels/, ...)")
    parser.add_argument("--labels", choices=("labels_assisted", "labels"),
                        default="labels_assisted", help="label directory to review")
    parser.add_argument("--status", default="review_status.json")
    parser.add_argument("--start", type=int, default=0, help="image index to start at")
    parser.add_argument("--all", action="store_true", help="also show accepted/rejected images")
    args = parser.parse_args(argv)

    root = Path(args.root)
    image_dir = root / "images"
    if not image_dir.is_dir():
        print(f"missing image directory: {image_dir}", file=sys.stderr)
        return 2
    source_dir = root / args.labels
    target_dir = root / "labels"
    status_path = root / args.status
    status = load_status(status_path)

    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not args.all:
        images = [p for p in images if _entry(status, p.name) in ("pending", "skipped")]
    if not images:
        print("nothing to review", file=sys.stderr)
        return 0
    start = max(0, min(args.start, len(images) - 1))

    window = "Court-line label review"
    pending_overwrite = False
    index = start
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1280, 800)
        while 0 <= index < len(images):
            image_path = images[index]
            frame = cv2.imread(str(image_path))
            if frame is None:
                index += 1
                continue
            label_path = source_dir / f"{image_path.stem}.txt"
            polygons, errors = read_label(label_path)
            title = f"{index + 1}/{len(images)}  {image_path.name}  from {args.labels}/"
            canvas, counts = render_review(frame, polygons, errors, title)
            if pending_overwrite:
                cv2.putText(canvas, "Existing label differs: press W to overwrite",
                            (10, 214), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(0) & 0xFF
            pending_overwrite = False
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                status[image_path.name] = {"status": "skipped", "updated_at": now}
                save_status(status_path, status)
                index += 1
                continue
            if key == ord("r"):
                status[image_path.name] = {
                    "status": "rejected",
                    "label_source": args.labels,
                    "updated_at": now,
                }
                save_status(status_path, status)
                index += 1
                continue
            if key in (ord("a"), ord("w")):
                if not label_path.exists() or not polygons:
                    print(f"{image_path.name}: no usable polygons to accept", file=sys.stderr)
                    continue
                if errors:
                    print(f"{image_path.name}: fix label errors first: {errors[0]}", file=sys.stderr)
                    continue
                result = promote_label(
                    label_path,
                    target_dir / f"{image_path.stem}.txt",
                    overwrite=key == ord("w"),
                )
                if result == "exists-different":
                    pending_overwrite = True
                    continue
                if result in ("copied", "already-copied"):
                    status[image_path.name] = {
                        "status": "accepted",
                        "label_source": args.labels,
                        "class_counts": counts,
                        "updated_at": now,
                    }
                    save_status(status_path, status)
                    index += 1
                else:
                    print(f"{image_path.name}: cannot copy label ({result})", file=sys.stderr)
    except cv2.error as exc:
        print(
            "OpenCV could not open a review window. This tool needs a desktop display; "
            f"use the previews/ folder instead. ({exc})",
            file=sys.stderr,
        )
        return 2
    finally:
        cv2.destroyAllWindows()

    totals: dict[str, int] = {}
    for name in (p.name for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        state = _entry(status, name)
        totals[state] = totals.get(state, 0) + 1
    print(json.dumps({"review_status": totals, "file": str(status_path)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

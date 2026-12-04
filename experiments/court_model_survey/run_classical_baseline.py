"""Benchmark the existing OpenCV/Hough classical court detector on the survey set.

Pure local baseline: no network, no model, no labels. Writes overlays and a JSON
report under ``experiments/court_model_survey/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    COLOR_CLASSICAL,
    Timer,
    draw_quad,
    is_convex_quad,
    list_images,
    quad_area_fraction,
    read_image,
    save_json,
    summarize,
    write_image,
)

from pickleball_ai.detection.court_boundary_detector import CourtBoundaryDetector  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images",
        type=Path,
        default=REPO / "data" / "court_lines" / "raw" / "images",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "results",
    )
    parser.add_argument(
        "--overlays",
        type=Path,
        default=HERE / "overlays" / "classical",
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    images = list_images(args.images)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"no images under {args.images}")
        return 2

    detector = CourtBoundaryDetector()
    timer = Timer()
    records: list[dict] = []

    for index, path in enumerate(images, 1):
        image = read_image(path)
        if image is None:
            records.append(
                {"image": path.name, "ok": False, "error": "unreadable",
                 "latency_ms": None}
            )
            continue
        with timer:
            detection = detector.detect(image)
        corners = detection.corners_px
        found = bool(detection.found)
        record = {
            "image": path.name,
            "ok": True,
            "found": found,
            "method": detection.method,
            "score": round(float(detection.score), 4),
            "line_segments": int(detection.line_segments),
            "line_pixel_fraction": round(float(detection.line_pixel_fraction), 5),
            "edge_support": round(float(detection.edge_support), 4),
            "centerline_alignment": round(float(detection.centerline_alignment), 4),
            "containment": round(float(detection.containment), 4),
            "candidate_count": int(detection.candidate_count),
            "corners_px": None
            if corners is None
            else [[round(float(x), 2), round(float(y), 2)] for x, y in corners],
            "area_fraction": round(quad_area_fraction(corners, image.shape[:2]), 4),
            "convex": is_convex_quad(corners),
            "latency_ms": round(timer.samples_ms[-1], 2),
            "image_shape": list(image.shape[:2]),
        }
        records.append(record)

        label = (
            f"classical: {detection.method} score={detection.score:.2f}"
            if found
            else f"classical: NO COURT ({detection.method})"
        )
        overlay = draw_quad(image, corners, COLOR_CLASSICAL, label)
        if detection.mask is not None:
            tint = image.copy()
            tint[detection.mask > 0] = (0.55 * tint[detection.mask > 0]
                                        + 0.45 * np.array(COLOR_CLASSICAL)).astype(np.uint8)
            overlay = np.maximum(overlay, tint)
        write_image(args.overlays / f"{path.stem}.jpg", overlay)
        if index % 10 == 0 or index == len(images):
            print(f"  {index}/{len(images)} processed", flush=True)

    stats = summarize(records, lambda r: r.get("found"))
    report = {
        "tool": "CourtBoundaryDetector (classical OpenCV/Hough)",
        "images_dir": str(args.images),
        "timing": timer.summary(),
        "summary": stats,
        "by_method": _count_by(records, "method"),
        "records": records,
    }
    out_json = args.out / "classical_benchmark.json"
    save_json(out_json, report)

    print("\nclassical summary:", stats)
    print("timing:", timer.summary())
    print("methods:", report["by_method"])
    print("report:", out_json)
    return 0


def _count_by(records: list[dict], key: str) -> dict:
    counts: dict[str, int] = {}
    for record in records:
        value = str(record.get(key))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    raise SystemExit(main())

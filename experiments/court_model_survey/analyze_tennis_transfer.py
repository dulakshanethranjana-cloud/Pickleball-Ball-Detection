"""Re-score the tennis checkpoints as *corner* detectors for pickleball.

The first pass fitted all 14 tennis landmarks to the official tennis reference
court and rejected a prediction when that tennis grid did not reproject.  That
gate is unfair to a genuine pickleball court: a pickleball court has different
proportions, so a correct set of pickleball landmarks cannot fit a tennis grid.

This script compares two homographies from the same stored keypoints:

* ``full14``  - all confident landmarks -> tennis reference (the original probe)
* ``corners4`` - the four outer doubles corners -> pickleball outer rectangle

It then scores the projected pickleball lines against the white-line pixel mask
and reports geometry plausibility.  ``corners4`` is the fair transfer test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from common import read_image  # noqa: E402
from run_pickleball_yolopose import (  # noqa: E402
    COURT_SEGMENTS as PB_SEGMENTS_FEET,
    _line_support,
    _white_line_distance,
)
from run_tennis_baselines import (  # noqa: E402
    PICKLEBALL_REF_SEGMENTS,
    TENNIS_REF,
    feet_to_ref,
)

# Perimeter order: far-left, far-right, near-right, near-left.
CORNER_TARGETS = np.array(
    [[-10.0, 44.0], [10.0, 44.0], [10.0, 0.0], [-10.0, 0.0]], dtype=np.float32
)
CORNER_INDICES = [0, 1, 3, 2]


def _project_segments_feet(h_court_to_img: np.ndarray) -> list[dict]:
    out = []
    for cls, a, b in PB_SEGMENTS_FEET:
        proj = cv2.perspectiveTransform(
            np.array([[a, b]], dtype=np.float32), h_court_to_img
        )[0]
        out.append(
            {
                "class_name": cls,
                "image_px": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in proj],
            }
        )
    return out


def _project_segments_ref(h_ref_to_img: np.ndarray) -> list[dict]:
    out = []
    for cls, a, b in PICKLEBALL_REF_SEGMENTS:
        proj = cv2.perspectiveTransform(
            np.array([[a, b]], dtype=np.float32), h_ref_to_img
        )[0]
        out.append(
            {
                "class_name": cls,
                "image_px": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in proj],
            }
        )
    return out


def _corners_from_h(h: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(targets.reshape(-1, 1, 2), h).reshape(-1, 2)


def _score(
    segments: list[dict], corners: np.ndarray, dist: np.ndarray, shape: tuple[int, int]
) -> dict:
    from common import is_convex_quad, quad_area_fraction

    h, w = shape
    area = quad_area_fraction(corners, (h, w))
    convex = bool(is_convex_quad(corners))
    inside = bool(
        ((corners[:, 0] >= -0.05 * w) & (corners[:, 0] <= 1.05 * w)
         & (corners[:, 1] >= -0.05 * h) & (corners[:, 1] <= 1.05 * h)).all()
    )
    support = _line_support(segments, dist)
    reliable = bool(
        convex
        and inside
        and 0.005 <= area <= 0.95
        and support["median_px"] is not None
        and support["median_px"] <= 12.0
    )
    return {
        "area_fraction": round(area, 4),
        "convex": convex,
        "corners_inside_frame": inside,
        "line_support": support,
        "reliable_geometry_only": reliable,
        "outer_corners_px": [[round(float(x), 1), round(float(y), 1)] for x, y in corners],
        "projected_segments": segments,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path,
                        default=HERE / "results" / "tennis_baselines_benchmark.json")
    parser.add_argument("--images", type=Path,
                        default=REPO / "data" / "court_lines" / "raw" / "images")
    parser.add_argument("--out", type=Path,
                        default=HERE / "results" / "tennis_transfer_analysis.json")
    args = parser.parse_args()

    data = json.loads(args.benchmark.read_text(encoding="utf-8"))
    dist_cache: dict[str, np.ndarray] = {}
    records = []
    for rec in data["records"]:
        if not rec.get("ok"):
            continue
        image = read_image(args.images / rec["image"])
        if image is None:
            continue
        if rec["image"] not in dist_cache:
            dist_cache[rec["image"]] = _white_line_distance(image)[0]
        dist = dist_cache[rec["image"]]
        entry = {"image": rec["image"], "models": {}}
        for model_name, model in rec["models"].items():
            kp = np.asarray(model["keypoints_px"], dtype=np.float32)
            conf = model.get("confidence")
            if conf is None:
                mask = np.ones(14, dtype=bool)
            else:
                mask = np.asarray(conf, dtype=np.float32) >= 0.1
            model_out: dict = {
                "valid_keypoints": int(mask.sum()),
                "modes": {},
            }

            # Mode A: full 14 -> tennis reference (the original probe).
            if int(mask.sum()) >= 6:
                src = kp[mask]
                dst = TENNIS_REF[mask]
                h_img_to_ref, inliers = cv2.findHomography(
                    src, dst, cv2.RANSAC, 8.0, maxIters=5000, confidence=0.999
                )
                if h_img_to_ref is not None and np.isfinite(h_img_to_ref).all():
                    projected = cv2.perspectiveTransform(
                        kp.reshape(-1, 1, 2), h_img_to_ref
                    ).reshape(-1, 2)
                    err = np.linalg.norm(projected - TENNIS_REF, axis=1)
                    h_ref_to_img = np.linalg.inv(h_img_to_ref)
                    segs = _project_segments_ref(h_ref_to_img)
                    corners = _corners_from_h(
                        h_ref_to_img,
                        np.array([feet_to_ref(-10, 44), feet_to_ref(10, 44),
                                  feet_to_ref(10, 0), feet_to_ref(-10, 0)],
                                 dtype=np.float32),
                    )
                    model_out["modes"]["full14"] = {
                        "tennis_reprojection_median_px": round(float(np.median(err)), 2),
                        "tennis_reprojection_max_px": round(float(np.max(err)), 2),
                        "inliers": int(0 if inliers is None else inliers.sum()),
                        **_score(segs, corners, dist, image.shape[:2]),
                    }

            # Mode B: four outer corners -> pickleball rectangle.
            corner_mask = mask[CORNER_INDICES]
            if bool(corner_mask.all()):
                src = kp[CORNER_INDICES]
                h_img_to_court, _ = cv2.findHomography(src, CORNER_TARGETS, 0)
                if h_img_to_court is not None and np.isfinite(h_img_to_court).all():
                    h_court_to_img = np.linalg.inv(h_img_to_court)
                    segs = _project_segments_feet(h_court_to_img)
                    corners = _corners_from_h(h_court_to_img, CORNER_TARGETS)
                    model_out["modes"]["corners4"] = _score(
                        segs, corners, dist, image.shape[:2]
                    )

            entry["models"][model_name] = model_out
        records.append(entry)

    def summarize(model_name: str, mode: str) -> dict:
        vals = [r["models"][model_name]["modes"].get(mode) for r in records]
        vals = [v for v in vals if v]
        reliable = [v for v in vals if v["reliable_geometry_only"]]
        return {
            "evaluated": len(vals),
            "reliable_geometry_only": len(reliable),
            "reliable_images": [
                r["image"] for r in records
                if r["models"][model_name]["modes"].get(mode, {}).get("reliable_geometry_only")
            ],
            "median_support_px": (
                round(float(np.median([v["line_support"]["median_px"] for v in vals
                                       if v["line_support"]["median_px"] is not None])), 2)
                if any(v["line_support"]["median_px"] is not None for v in vals) else None
            ),
        }

    report = {
        "note": (
            "Geometry-plausibility re-scoring of the tennis checkpoints. "
            "corners4 is the fair transfer test; it is still not ground-truth accuracy."
        ),
        "settings": {"kp_conf_for_fit": 0.1},
        "summary": {
            "tennis_court_detector": {
                "full14": summarize("tennis_court_detector", "full14"),
                "corners4": summarize("tennis_court_detector", "corners4"),
            },
            "tennis_resnet50": {
                "full14": summarize("tennis_resnet50", "full14"),
                "corners4": summarize("tennis_resnet50", "corners4"),
            },
        },
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

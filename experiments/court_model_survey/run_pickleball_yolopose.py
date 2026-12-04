"""Zero-shot survey of the public pickleball YOLOv8-pose court model.

Source: https://github.com/mehmetertac/pickleball-court-detection (Apache-2.0).
The checkpoint is a ``yolov8n-pose`` fine-tuned on 8 pickleball court
keypoints.  This harness runs it on the 57 Wikimedia images, converts the
keypoints to a court homography, projects the five required line classes, and
writes overlays plus a JSON report with reliability diagnostics.

Nothing here is used by production.  It writes only under ``experiments/`` and
never touches ``models/`` or ``config/settings.yaml``.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    Timer,
    is_convex_quad,
    list_images,
    quad_area_fraction,
    read_image,
    save_json,
    write_image,
)

# Model output order -> canonical court order (from the upstream repo).
MODEL_TO_CANONICAL = [0, 4, 5, 1, 6, 7, 2, 3]
# Canonical court coordinates in feet: x in [-10, 10], y in [0, 44].
COURT_COORDS = np.array(
    [
        [-10.0, 44.0],  # 0 far-left baseline corner
        [-10.0, 29.0],  # 1 far-left kitchen corner
        [10.0, 29.0],   # 2 far-right kitchen corner
        [10.0, 44.0],   # 3 far-right baseline corner
        [-10.0, 15.0],  # 4 near-left kitchen corner
        [10.0, 15.0],   # 5 near-right kitchen corner
        [-10.0, 0.0],   # 6 near-left baseline corner
        [10.0, 0.0],    # 7 near-right baseline corner
    ],
    dtype=np.float32,
)

# Canonical line segments and their required class names.
COURT_SEGMENTS: list[tuple[str, tuple[float, float], tuple[float, float]]] = [
    ("baseline", (-10.0, 0.0), (10.0, 0.0)),
    ("baseline", (-10.0, 44.0), (10.0, 44.0)),
    ("sideline", (-10.0, 0.0), (-10.0, 44.0)),
    ("sideline", (10.0, 0.0), (10.0, 44.0)),
    ("kitchen_line", (-10.0, 15.0), (10.0, 15.0)),
    ("kitchen_line", (-10.0, 29.0), (10.0, 29.0)),
    ("centerline", (0.0, 15.0), (0.0, 29.0)),
]

CLASS_COLORS = {
    "baseline": (0, 0, 255),        # red
    "sideline": (255, 96, 0),       # blue
    "kitchen_line": (0, 220, 0),    # green
    "centerline": (255, 0, 255),    # magenta
    "other_court_line": (0, 165, 255),
}

NEAR_INDICES = (4, 5, 6, 7)
FAR_INDICES = (0, 1, 2, 3)
OUTER_ORDER = [0, 3, 7, 6]


def _white_line_distance(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Distance (px) from every pixel to the nearest bright, low-saturation pixel."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    inv = (mask == 0).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
    return dist, float(mask.mean() / 255.0)


def _sample_segment(a: np.ndarray, b: np.ndarray, n: int = 80) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return a[None, :] * (1.0 - t) + b[None, :] * t


def _project_segments(h_court_to_img: np.ndarray) -> list[dict]:
    segments = []
    for cls, a, b in COURT_SEGMENTS:
        pts = np.array([[a, b]], dtype=np.float32)
        projected = cv2.perspectiveTransform(pts, h_court_to_img)[0]
        segments.append(
            {
                "class_name": cls,
                "court_feet": [[round(a[0], 2), round(a[1], 2)],
                               [round(b[0], 2), round(b[1], 2)]],
                "image_px": [[round(float(p[0]), 2), round(float(p[1]), 2)]
                             for p in projected],
            }
        )
    return segments


def _line_support(segments: list[dict], dist: np.ndarray) -> dict:
    h, w = dist.shape
    per_class: dict[str, list[float]] = {}
    all_d: list[float] = []
    for seg in segments:
        a = np.array(seg["image_px"][0], dtype=np.float32)
        b = np.array(seg["image_px"][1], dtype=np.float32)
        pts = _sample_segment(a, b)
        xs = np.clip(pts[:, 0], 0, w - 1).astype(np.int32)
        ys = np.clip(pts[:, 1], 0, h - 1).astype(np.int32)
        inside = (
            (pts[:, 0] >= 0) & (pts[:, 0] < w)
            & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        )
        if not inside.any():
            continue
        d = dist[ys[inside], xs[inside]]
        all_d.extend(float(v) for v in d)
        per_class.setdefault(seg["class_name"], []).extend(float(v) for v in d)
    if not all_d:
        return {"samples": 0, "median_px": None, "hit_3px": 0.0, "hit_8px": 0.0}
    arr = np.asarray(all_d)
    return {
        "samples": int(arr.size),
        "median_px": round(float(np.median(arr)), 2),
        "hit_3px": round(float((arr <= 3).mean()), 4),
        "hit_8px": round(float((arr <= 8).mean()), 4),
        "per_class_median_px": {
            k: round(float(np.median(v)), 2) for k, v in per_class.items()
        },
    }


def _leave_one_out_error(
    pts: np.ndarray, court_pts: np.ndarray
) -> tuple[float | None, int]:
    """Median image-space error when each valid keypoint is predicted from the rest."""
    n = len(pts)
    if n < 5:
        return None, 0
    errors: list[float] = []
    for i in range(n):
        keep = np.arange(n) != i
        h, _ = cv2.findHomography(pts[keep], court_pts[keep], 0)
        if h is None:
            continue
        inv = np.linalg.inv(h)
        predicted = cv2.perspectiveTransform(
            court_pts[i].reshape(1, 1, 2), inv
        )[0, 0]
        errors.append(float(np.linalg.norm(predicted - pts[i])))
    if not errors:
        return None, 0
    return round(float(np.median(errors)), 2), len(errors)


def _outer_geometry(corners: np.ndarray, shape: tuple[int, int]) -> dict:
    area_fraction = quad_area_fraction(corners, shape)
    convex = is_convex_quad(corners)
    ordered = np.asarray(corners, dtype=np.float32)
    near_len = float(np.linalg.norm(ordered[2] - ordered[3]))  # kp7 -> kp6
    far_len = float(np.linalg.norm(ordered[1] - ordered[0]))   # kp3 -> kp0
    side_a = float(np.linalg.norm(ordered[1] - ordered[0]))
    side_b = float(np.linalg.norm(ordered[2] - ordered[1]))
    return {
        "area_fraction": round(area_fraction, 4),
        "convex": bool(convex),
        "near_baseline_px": round(near_len, 1),
        "far_baseline_px": round(far_len, 1),
        "near_to_far_ratio": round(near_len / far_len, 3) if far_len > 1e-6 else None,
        "side_ratio": round(max(side_a, side_b) / max(1e-6, min(side_a, side_b)), 3),
    }


def _draw_overlay(
    image: np.ndarray,
    box: np.ndarray | None,
    box_conf: float | None,
    keypoints: np.ndarray | None,
    confidences: np.ndarray | None,
    segments: list[dict] | None,
    outer: np.ndarray | None,
    label: str,
) -> np.ndarray:
    out = image.copy()
    if box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), (200, 200, 200), 1)
    if segments:
        for seg in segments:
            a = tuple(int(round(v)) for v in seg["image_px"][0])
            b = tuple(int(round(v)) for v in seg["image_px"][1])
            cv2.line(out, a, b, CLASS_COLORS[seg["class_name"]], 2, cv2.LINE_AA)
    if outer is not None:
        pts = np.round(outer).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, (0, 255, 255), 2, cv2.LINE_AA)
    if keypoints is not None:
        for i, (x, y) in enumerate(keypoints):
            c = float(confidences[i]) if confidences is not None else 1.0
            color = (0, 255, 0) if c >= 0.5 else (0, 165, 255)
            cv2.circle(out, (int(round(x)), int(round(y))), 6, color, -1, cv2.LINE_AA)
            cv2.circle(out, (int(round(x)), int(round(y))), 6, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(
                out, str(i), (int(round(x)) + 7, int(round(y)) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
            )
    h, w = out.shape[:2]
    scale = max(0.5, min(1.0, w / 1500.0))
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(out, (0, 0), (tw + 20, th + base + 14), (0, 0, 0), -1)
    cv2.putText(
        out, label, (10, th + 8), cv2.FONT_HERSHEY_SIMPLEX, scale,
        (255, 255, 255), 2, cv2.LINE_AA,
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path,
                        default=REPO / "data" / "court_lines" / "raw" / "images")
    parser.add_argument("--weights", type=Path,
                        default=HERE / "weights" / "pickleball_court_yolov8pose_best.pt")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--overlays", type=Path,
                        default=HERE / "overlays" / "pickleball_yolopose")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05,
                        help="Ultralytics box confidence floor for the survey")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=5)
    parser.add_argument("--kp-conf", type=float, default=0.5)
    parser.add_argument("--box-conf", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from ultralytics import YOLO

    images = list_images(args.images)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"no images under {args.images}")
        return 2

    t0 = time.perf_counter()
    model = YOLO(str(args.weights))
    load_ms = (time.perf_counter() - t0) * 1000.0

    timer = Timer()
    records: list[dict] = []

    for index, path in enumerate(images, 1):
        image = read_image(path)
        if image is None:
            records.append({"image": path.name, "ok": False,
                            "error": "unreadable", "latency_ms": None})
            continue

        with timer:
            result = model.predict(
                image,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                max_det=args.max_det,
                verbose=False,
                device="cpu",
            )[0]
        latency = timer.samples_ms[-1]

        record: dict = {
            "image": path.name,
            "ok": True,
            "latency_ms": round(latency, 2),
            "image_shape": list(image.shape[:2]),
            "box_count": 0,
            "selected_box_conf": None,
            "keypoints": None,
            "keypoint_conf": None,
            "valid_keypoints": 0,
            "mean_keypoint_conf": None,
            "geometry": None,
            "reliable": False,
            "reasons": [],
        }

        if result.boxes is None or len(result.boxes) == 0:
            record["reasons"].append("no_detection")
        else:
            boxes = result.boxes
            record["box_count"] = int(len(boxes))
            box_confs = boxes.conf.cpu().numpy()
            best = int(np.argmax(box_confs))
            record["selected_box_conf"] = round(float(box_confs[best]), 4)
            record["selected_box_xyxy"] = [
                round(float(v), 2) for v in boxes.xyxy[best].cpu().numpy()
            ]

            if result.keypoints is None or result.keypoints.xy is None:
                record["reasons"].append("no_keypoints")
            else:
                xy_all = result.keypoints.xy.cpu().numpy()
                cf_all = (
                    result.keypoints.conf.cpu().numpy()
                    if result.keypoints.conf is not None
                    else np.ones_like(xy_all[:, :, 0])
                )
                if xy_all.ndim == 2:
                    xy_all = xy_all[None, ...]
                    cf_all = cf_all[None, ...]
                raw_xy = xy_all[best]
                raw_cf = cf_all[best]
                if raw_xy.shape[0] != 8:
                    record["reasons"].append(f"unexpected_keypoint_count:{raw_xy.shape[0]}")
                else:
                    kp = raw_xy[MODEL_TO_CANONICAL].astype(np.float32)
                    kc = raw_cf[MODEL_TO_CANONICAL].astype(np.float32)
                    record["keypoints"] = [
                        [round(float(x), 1), round(float(y), 1)] for x, y in kp
                    ]
                    record["keypoint_conf"] = [round(float(v), 3) for v in kc]
                    valid = kc >= args.kp_conf
                    record["valid_keypoints"] = int(valid.sum())
                    record["mean_keypoint_conf"] = round(float(kc.mean()), 3)
                    record["has_near"] = bool(any(valid[i] for i in NEAR_INDICES))
                    record["has_far"] = bool(any(valid[i] for i in FAR_INDICES))

                    if valid.sum() < 4:
                        record["reasons"].append("fewer_than_4_valid_keypoints")
                    # Fit on confident keypoints when possible; otherwise use all
                    # eight so the survey can still show what the model predicts.
                    fit_mask = valid if int(valid.sum()) >= 4 else np.ones(8, dtype=bool)
                    fit_kind = "confident" if int(valid.sum()) >= 4 else "all_keypoints"
                    if fit_kind == "all_keypoints":
                        record["reasons"].append("geometry_from_all_keypoints")
                    if int(fit_mask.sum()) >= 4:
                        pts = kp[fit_mask]
                        court_pts = COURT_COORDS[fit_mask]
                        h_img_to_court, _ = cv2.findHomography(
                            pts, court_pts,
                            cv2.RANSAC if len(pts) > 4 else 0, 3.0,
                        )
                        if h_img_to_court is None:
                            h_img_to_court, _ = cv2.findHomography(pts, court_pts, 0)
                        if h_img_to_court is None or not np.isfinite(h_img_to_court).all():
                            record["reasons"].append("homography_failed")
                        else:
                            h_court_to_img = np.linalg.inv(h_img_to_court)
                            if not np.isfinite(h_court_to_img).all():
                                record["reasons"].append("homography_not_invertible")
                            else:
                                segments = _project_segments(h_court_to_img)
                                overt = np.array(
                                    [kp[i] for i in OUTER_ORDER], dtype=np.float32
                                )
                                geom = _outer_geometry(overt, image.shape[:2])
                                dist, white_frac = _white_line_distance(image)
                                support = _line_support(segments, dist)
                                loo, loo_n = _leave_one_out_error(pts, court_pts)
                                record["geometry"] = {
                                    "outer_corners_px": [
                                        [round(float(x), 1), round(float(y), 1)]
                                        for x, y in overt
                                    ],
                                    **geom,
                                    "homography_court_to_img": [
                                        [round(float(v), 6) for v in row]
                                        for row in h_court_to_img
                                    ],
                                    "leave_one_out_error_px": loo,
                                    "leave_one_out_points": loo_n,
                                    "white_mask_fraction": round(white_frac, 4),
                                    "line_support": support,
                                    "projected_segments": segments,
                                    "class_counts": {
                                        "baseline": 2,
                                        "sideline": 2,
                                        "kitchen_line": 2,
                                        "centerline": 1,
                                        "other_court_line": 0,
                                    },
                                }

                                reliable = True
                                if record["selected_box_conf"] < args.box_conf:
                                    reliable = False
                                    record["reasons"].append("low_box_confidence")
                                if record["mean_keypoint_conf"] < args.kp_conf:
                                    reliable = False
                                    record["reasons"].append("low_keypoint_confidence")
                                if valid.sum() < 6:
                                    reliable = False
                                    record["reasons"].append("too_few_valid_keypoints")
                                if not record["has_near"] or not record["has_far"]:
                                    reliable = False
                                    record["reasons"].append("missing_near_or_far")
                                if not geom["convex"]:
                                    reliable = False
                                    record["reasons"].append("non_convex_outer")
                                if not (0.005 <= geom["area_fraction"] <= 0.95):
                                    reliable = False
                                    record["reasons"].append("implausible_area")
                                if loo is not None and loo > 15.0:
                                    reliable = False
                                    record["reasons"].append("high_leave_one_out_error")
                                if support["median_px"] is None or support["median_px"] > 12.0:
                                    reliable = False
                                    record["reasons"].append("weak_line_support")
                                record["reliable"] = bool(reliable)

                                label = (
                                    f"pickleball-pose: reliable={record['reliable']} "
                                    f"box={record['selected_box_conf']:.2f} "
                                    f"kp={int(valid.sum())}/8"
                                )
                                overlay = _draw_overlay(
                                    image,
                                    np.asarray(record["selected_box_xyxy"]),
                                    record["selected_box_conf"],
                                    kp, kc, segments, overt, label,
                                )
                                write_image(args.overlays / f"{path.stem}.jpg", overlay)
                                records.append(record)
                                if index % 10 == 0 or index == len(images):
                                    print(f"  {index}/{len(images)} processed", flush=True)
                                continue

        label = "pickleball-pose: NO DETECTION"
        overlay = _draw_overlay(image, None, None, None, None, None, None, label)
        write_image(args.overlays / f"{path.stem}.jpg", overlay)
        records.append(record)
        if index % 10 == 0 or index == len(images):
            print(f"  {index}/{len(images)} processed", flush=True)

    detected = [r for r in records if r.get("box_count", 0) > 0]
    confident = [r for r in detected
                 if (r.get("selected_box_conf") or 0.0) >= args.box_conf]
    geometry = [r for r in records if r.get("geometry")]
    reliable = [r for r in records if r.get("reliable")]
    class_totals: dict[str, int] = {}
    for r in reliable:
        for cls, n in r["geometry"]["class_counts"].items():
            class_totals[cls] = class_totals.get(cls, 0) + n
    reason_counts: dict[str, int] = {}
    for r in records:
        for reason in r.get("reasons", []):
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    report = {
        "tool": "pickleball YOLOv8-pose (mehmetertac/pickleball-court-detection)",
        "weights": str(args.weights),
        "license": "Apache-2.0 (repository); checkpoint trained with Ultralytics",
        "model_load_ms": round(load_ms, 2),
        "settings": {
            "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou,
            "max_det": args.max_det, "kp_conf": args.kp_conf,
            "box_conf": args.box_conf, "device": "cpu",
        },
        "images_dir": str(args.images),
        "timing": timer.summary(),
        "summary": {
            "total": len(records),
            "detected_any_conf": len(detected),
            "detected_conf_ge_threshold": len(confident),
            "geometry_computed": len(geometry),
            "reliable_geometry": len(reliable),
            "detection_rate": round(len(confident) / max(1, len(records)), 4),
            "reliable_rate": round(len(reliable) / max(1, len(records)), 4),
            "class_totals_reliable": class_totals,
            "reasons": reason_counts,
        },
        "records": records,
    }
    save_json(args.out / "pickleball_yolopose_benchmark.json", report)
    print(f"wrote {args.out / 'pickleball_yolopose_benchmark.json'}")
    print(f"  detected(any)={len(detected)}/{len(records)} "
          f"confident={len(confident)} reliable={len(reliable)}")
    print(f"  timing={report['timing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

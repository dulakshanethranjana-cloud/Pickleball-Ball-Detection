"""Build a provenance-tracked pseudo-label court-line dataset from real frames.

Teachers
--------
``classical``
    ``CourtBoundaryDetector`` quad projected through the ideal court model.
    Fast, but the quad can lock onto the far kitchen line instead of the far
    baseline on broadcast views, so it is kept for completeness only.
``pose8``
    Public 8-keypoint pickleball YOLO-pose checkpoint (mehmetertac,
    Apache-2.0 repo).  Only the four *near-half* keypoints (near baseline and
    near kitchen corners) are trusted on broadcast frames; they are the points
    that stay on the painted corners.  The homography is fitted from those four
    corners and every line is snapped to the painted pixels afterwards.
``pose12``
    Public 12-keypoint pickleball YOLO11-pose checkpoint (Pranav-B-0071).
    Reliable on photo-style courts (a strict line-support survey found one
    near-perfect frame); all 12 keypoints feed a RANSAC homography.

Every accepted image is recorded with its teacher, checkpoint hash, keypoint /
quad diagnostics, per-line snap residual and final white-pixel support in
``pseudo_manifest.json``.  The output is **pseudo supervision, not ground
truth**: no human label file is read or written, and human-labelled images are
never included.  Usage::

    python tools/build_court_line_pseudo_dataset.py \
        --images data/court_lines/pseudo_demo/images \
        --out data/court_lines/pseudo_demo --teacher pose8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from assisted_court_line_labels import court_line_model, _label_line  # noqa: E402
from court_line_dataset import (  # noqa: E402
    COURT_LINE_CLASSES,
    IMAGE_SUFFIXES,
    parse_seg_line,
)
from pickleball_ai.detection.court_boundary_detector import CourtBoundaryDetector  # noqa: E402
from pickleball_ai.geometry.court_geometry import (  # noqa: E402
    PICKLEBALL_COURT_LENGTH_FT as COURT_LENGTH_FT,
    PICKLEBALL_COURT_WIDTH_FT as COURT_WIDTH_FT,
)
from pickleball_ai.geometry.perspective_transform import (  # noqa: E402
    apply_homography,
    homography_from_points,
)

SURVEY_WEIGHTS = ROOT / "experiments" / "court_model_survey" / "weights"
POSE8_WEIGHTS = SURVEY_WEIGHTS / "pickleball_court_yolov8pose_best.pt"
POSE12_WEIGHTS = SURVEY_WEIGHTS / "pickleball_court_12kp_pranav_best.pt"

# 12-keypoint upstream order in the 0..20 x 0..44 ft frame (near baseline y=44).
KP12_COURT_FEET = np.array(
    [
        [0.0, 0.0], [10.0, 0.0], [20.0, 0.0],
        [20.0, 15.0], [10.0, 15.0], [0.0, 15.0],
        [0.0, 29.0], [10.0, 29.0], [20.0, 29.0],
        [20.0, 44.0], [10.0, 44.0], [0.0, 44.0],
    ],
    dtype=np.float64,
)
# 8-keypoint model raw order: 0 far-left baseline, 1 far-right baseline,
# 2 near-left baseline, 3 near-right baseline, 4 far-left kitchen,
# 5 far-right kitchen, 6 near-left kitchen, 7 near-right kitchen.
KP8_NEAR_INDICES = (2, 3, 6, 7)
KP8_NEAR_COURT = np.array(
    [[0.0, 44.0], [20.0, 44.0], [0.0, 29.0], [20.0, 29.0]], dtype=np.float64
)


def _white_distance(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 3)


def _line_points(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return a[None, :] * (1.0 - t) + b[None, :] * t


def _band_midline(band: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(band, dtype=np.float64)
    return (pts[3] + pts[0]) / 2.0, (pts[2] + pts[1]) / 2.0


def _support(polys: dict[int, list[np.ndarray]], dist: np.ndarray) -> dict:
    h, w = dist.shape
    values: list[float] = []
    for items in polys.values():
        for polygon in items:
            pts = polygon.reshape(-1, 2)
            closed = np.vstack([pts, pts[0]])
            samples = np.vstack([
                _line_points(closed[i], closed[i + 1], 40) for i in range(len(closed) - 1)
            ])
            xs = np.clip(samples[:, 0], 0, w - 1).astype(np.int32)
            ys = np.clip(samples[:, 1], 0, h - 1).astype(np.int32)
            inside = (
                (samples[:, 0] >= 0) & (samples[:, 0] < w)
                & (samples[:, 1] >= 0) & (samples[:, 1] < h)
            )
            values.extend(float(v) for v in dist[ys[inside], xs[inside]])
    if not values:
        return {"median_px": None, "hit3": 0.0, "samples": 0}
    arr = np.asarray(values)
    return {
        "median_px": round(float(np.median(arr)), 2),
        "hit3": round(float((arr <= 3).mean()), 4),
        "samples": int(arr.size),
    }


def _refine_band(
    band: np.ndarray, dist: np.ndarray, search: int
) -> tuple[list[tuple[float, float]] | None, dict]:
    h, w = dist.shape
    m1, m2 = _band_midline([tuple(map(float, p)) for p in band])
    direction = m2 - m1
    norm = float(np.hypot(direction[0], direction[1]))
    if norm < 1e-6:
        return None, {"ok": False, "reason": "degenerate"}
    normal = np.array([-direction[1] / norm, direction[0] / norm])
    t = np.linspace(0.06, 0.94, 68, dtype=np.float32)[:, None]
    mid = m1[None, :] * (1.0 - t) + m2[None, :] * t
    offsets = np.arange(-search, search + 1, dtype=np.float64)
    matched: list[np.ndarray] = []
    half_widths: list[float] = []
    for point in mid:
        candidates = point[None, :] + offsets[:, None] * normal[None, :]
        xs = np.clip(candidates[:, 0], 0, w - 1).astype(np.int32)
        ys = np.clip(candidates[:, 1], 0, h - 1).astype(np.int32)
        inside = (
            (candidates[:, 0] >= 0) & (candidates[:, 0] < w)
            & (candidates[:, 1] >= 0) & (candidates[:, 1] < h)
        )
        d = dist[ys, xs]
        d[~inside] = 1e9
        best = int(np.argmin(d))
        if d[best] > 2.0:
            continue
        matched.append(candidates[best])
        centre = int(np.argmin(np.abs(offsets - offsets[best])))
        run = 1
        for step in (-1, 1):
            i = centre + step
            while 0 <= i < len(offsets) and d[i] <= 0.6:
                run += 1
                i += step
        half_widths.append(max(1.0, run / 2.0))
    fraction = len(matched) / len(mid)
    if len(matched) < 20 or fraction < 0.5:
        return None, {"ok": False, "reason": "few_matches", "matched_fraction": round(fraction, 3)}
    points = np.asarray(matched, dtype=np.float32)
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
    d_vec = np.array([vx, vy], dtype=np.float64)
    d_vec /= max(1e-9, float(np.hypot(*d_vec)))
    anchor = np.array([x0, y0], dtype=np.float64)
    t1 = float(np.dot(m1 - anchor, d_vec))
    t2 = float(np.dot(m2 - anchor, d_vec))
    e1 = anchor + t1 * d_vec
    e2 = anchor + t2 * d_vec
    residuals = []
    for point in points:
        t = np.dot(point.astype(np.float64) - anchor, d_vec)
        residuals.append(float(np.linalg.norm(point - (anchor + t * d_vec))))
    residual = float(np.median(residuals)) if residuals else 0.0
    half_width = float(np.median(half_widths)) if half_widths else 2.0
    half_width = min(max(half_width, 1.5), 7.0)
    perp = np.array([-d_vec[1], d_vec[0]])
    refined = [
        tuple((e1 + perp * half_width).tolist()),
        tuple((e2 + perp * half_width).tolist()),
        tuple((e2 - perp * half_width).tolist()),
        tuple((e1 - perp * half_width).tolist()),
    ]
    return refined, {
        "ok": True,
        "matched_fraction": round(fraction, 3),
        "residual_px": round(residual, 2),
        "half_width_px": round(half_width, 2),
    }


def _clip_polygon(points, width: int, height: int):
    rect = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    cnt = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    area, clipped = cv2.intersectConvexConvex(cnt, rect)
    if clipped is None or area <= 0:
        return None
    out = clipped.reshape(-1, 2)
    return out.astype(np.float64) if len(out) >= 3 else None


def _project_lines(h_court_to_img: np.ndarray) -> list[tuple[int, np.ndarray]]:
    lines = []
    for class_id, band in court_line_model("end"):
        lines.append((class_id, apply_homography(h_court_to_img, band)))
    return lines


def _teacher_classical(frame: np.ndarray, detector) -> dict | None:
    detection = detector.detect(frame)
    if not detection.found or detection.score < 0.75:
        return {
            "teacher": "classical",
            "ok": False,
            "reason": "weak_quad",
            "quad_score": round(float(detection.score), 4),
        }
    corners = np.asarray(detection.corners_px, dtype=np.float64).reshape(4, 2)
    dist = _white_distance(frame)
    best = None
    for orientation in ("end", "side"):
        model = np.array(
            [[0, 0], [COURT_WIDTH_FT, 0],
             [COURT_WIDTH_FT, COURT_LENGTH_FT], [0, COURT_LENGTH_FT]], dtype=np.float64
        ) if orientation == "end" else np.array(
            [[0, 0], [COURT_LENGTH_FT, 0],
             [COURT_LENGTH_FT, COURT_WIDTH_FT], [0, COURT_WIDTH_FT]], dtype=np.float64
        )
        h = homography_from_points(model, corners)
        score = _support({c: [p] for c, p in
                          ((cls, _clip_polygon(apply_homography(h, band), frame.shape[1], frame.shape[0]))
                           for cls, band in court_line_model(orientation))
                          if p is not None}, dist)
        if score["median_px"] is None:
            continue
        key = (score["median_px"], -score["hit3"])
        if best is None or key < best[0]:
            best = (key, orientation, h, score)
    if best is None:
        return {"teacher": "classical", "ok": False, "reason": "no_orientation"}
    _, orientation, h, score = best
    if orientation != "end":
        return {"teacher": "classical", "ok": False, "reason": "side_view"}
    return {
        "teacher": "classical",
        "ok": True,
        "homography": h,
        "quad_score": round(float(detection.score), 4),
        "orientation": orientation,
        "projected_support": score,
        "search_px": 12,
    }


def _teacher_pose(frame: np.ndarray, model, kind: str) -> dict | None:
    if kind == "pose8":
        result = model.predict(
            frame, imgsz=640, conf=0.05, iou=0.5, max_det=5, verbose=False, device="cpu"
        )[0]
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return {"teacher": kind, "ok": False, "reason": "no_detection"}
        boxes = result.boxes
        best = int(np.argmax(boxes.conf.cpu().numpy()))
        box_conf = float(boxes.conf.cpu().numpy()[best])
        xy = result.keypoints.xy.cpu().numpy()
        cf = result.keypoints.conf.cpu().numpy()
        if xy.ndim == 2:
            xy, cf = xy[None], cf[None]
        raw = xy[best]
        conf = cf[best]
        if raw.shape[0] != 8:
            return {"teacher": kind, "ok": False, "reason": f"keypoints:{raw.shape[0]}"}
        if box_conf < 0.25:
            return {"teacher": kind, "ok": False, "reason": "low_box_conf", "box_conf": round(box_conf, 3)}
        near = raw[list(KP8_NEAR_INDICES)].astype(np.float64)
        near_conf = conf[list(KP8_NEAR_INDICES)]
        if float(near_conf.min()) < 0.5:
            return {
                "teacher": kind, "ok": False, "reason": "low_kp_conf",
                "keypoints_near": [[round(float(v), 1) for v in p] for p in near],
                "keypoints_near_conf": [round(float(v), 3) for v in near_conf],
            }
        h_img_to_court, _ = cv2.findHomography(near, KP8_NEAR_COURT, 0)
        if h_img_to_court is None:
            return {"teacher": kind, "ok": False, "reason": "homography_failed"}
        h_court_to_img = np.linalg.inv(h_img_to_court)
        return {
            "teacher": kind,
            "ok": True,
            "homography": h_court_to_img,
            "box_conf": round(box_conf, 4),
            "keypoints_near": [[round(float(v), 1) for v in p] for p in near],
            "keypoints_near_conf": [round(float(v), 3) for v in near_conf],
            "search_px": 40,
        }
    result = model.predict(
        frame, imgsz=1280, conf=0.05, iou=0.5, max_det=5, verbose=False, device="cpu"
    )[0]
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return {"teacher": kind, "ok": False, "reason": "no_detection"}
    boxes = result.boxes
    best = int(np.argmax(boxes.conf.cpu().numpy()))
    box_conf = float(boxes.conf.cpu().numpy()[best])
    xy = result.keypoints.xy.cpu().numpy()
    cf = result.keypoints.conf.cpu().numpy()
    if xy.ndim == 2:
        xy, cf = xy[None], cf[None]
    raw = xy[best].astype(np.float64)
    conf = cf[best]
    if raw.shape[0] != 12:
        return {"teacher": kind, "ok": False, "reason": f"keypoints:{raw.shape[0]}"}
    if box_conf < 0.10:
        return {"teacher": kind, "ok": False, "reason": "low_box_conf", "box_conf": round(box_conf, 3)}
    valid = conf >= 0.5
    if int(valid.sum()) < 8:
        return {"teacher": kind, "ok": False, "reason": "too_few_keypoints", "valid": int(valid.sum())}
    h_img_to_court, inliers = cv2.findHomography(
        raw.astype(np.float32)[valid], KP12_COURT_FEET[valid].astype(np.float32),
        cv2.RANSAC, 3.0,
    )
    if h_img_to_court is None:
        return {"teacher": kind, "ok": False, "reason": "homography_failed"}
    h_court_to_img = np.linalg.inv(h_img_to_court)
    loo = []
    for i in np.where(valid)[0]:
        keep = valid.copy()
        keep[i] = False
        if int(keep.sum()) < 4:
            continue
        h2, _ = cv2.findHomography(
            raw.astype(np.float32)[keep], KP12_COURT_FEET[keep].astype(np.float32), 0
        )
        if h2 is None:
            continue
        inv = np.linalg.inv(h2)
        pred = cv2.perspectiveTransform(
            KP12_COURT_FEET[i].reshape(1, 1, 2).astype(np.float32), inv
        )[0, 0]
        loo.append(float(np.linalg.norm(pred - raw[i])))
    loo_median = float(np.median(loo)) if loo else None
    return {
        "teacher": kind,
        "ok": True,
        "homography": h_court_to_img,
        "box_conf": round(box_conf, 4),
        "valid_keypoints": int(valid.sum()),
        "inliers": int(inliers.sum()) if inliers is not None else None,
        "leave_one_out_px": round(loo_median, 2) if loo_median is not None else None,
        "search_px": 14,
    }


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--teacher", required=True, choices=("classical", "pose8", "pose12"))
    parser.add_argument("--max-median-px", type=float, default=2.5)
    parser.add_argument("--min-hit3", type=float, default=0.6)
    parser.add_argument("--min-lines", type=int, default=5)
    parser.add_argument("--max-loo-px", type=float, default=25.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    label_dir = args.out / "labels"
    preview_dir = args.out / "previews_refined"
    label_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    detector = CourtBoundaryDetector() if args.teacher == "classical" else None
    model = None
    if args.teacher == "pose8":
        from ultralytics import YOLO
        model = YOLO(str(POSE8_WEIGHTS))
    elif args.teacher == "pose12":
        from ultralytics import YOLO
        model = YOLO(str(POSE12_WEIGHTS))

    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.limit:
        images = images[: args.limit]
    manifest: list[dict] = []
    accepted = 0
    for image_path in images:
        frame = cv2.imread(str(image_path))
        if frame is None:
            manifest.append({"image": image_path.name, "status": "unreadable"})
            continue
        target = label_dir / f"{image_path.stem}.txt"
        if target.exists() and not args.overwrite:
            manifest.append({"image": image_path.name, "status": "exists"})
            continue
        if args.teacher == "classical":
            fit = _teacher_classical(frame, detector)
        else:
            fit = _teacher_pose(frame, model, args.teacher)
        if not fit or not fit["ok"]:
            manifest.append({"image": image_path.name, "status": "rejected", **(fit or {})})
            continue
        if (
            args.teacher == "pose12"
            and (fit.get("leave_one_out_px") is None or fit["leave_one_out_px"] > args.max_loo_px)
        ):
            manifest.append({
                "image": image_path.name,
                "status": "rejected",
                **fit,
                "reason": "high_leave_one_out",
            })
            continue

        dist = _white_distance(frame)
        search = int(fit.pop("search_px"))
        h = np.asarray(fit.pop("homography"), dtype=np.float64)
        fit["homography"] = [[round(float(v), 6) for v in row] for row in h]
        refined_polys: dict[int, list[np.ndarray]] = {}
        line_qa: list[dict] = []
        for class_id, band in _project_lines(h):
            refined, qa = _refine_band(np.asarray(band, dtype=np.float64), dist, search)
            qa = {"class": COURT_LINE_CLASSES[class_id], **qa}
            line_qa.append(qa)
            if not qa["ok"] or refined is None:
                continue
            clipped = _clip_polygon(refined, frame.shape[1], frame.shape[0])
            if clipped is None:
                continue
            refined_polys.setdefault(class_id, []).append(clipped)
        ok_lines = sum(1 for q in line_qa if q["ok"])
        final_support = _support(refined_polys, dist)
        if (
            ok_lines < args.min_lines
            or final_support["median_px"] is None
            or final_support["median_px"] > args.max_median_px
            or final_support["hit3"] < args.min_hit3
        ):
            manifest.append({
                "image": image_path.name,
                "status": "rejected",
                "reason": "refinement_failed",
                "teacher_fit": fit,
                "ok_lines": ok_lines,
                "support": final_support,
                "line_qa": line_qa,
            })
            continue

        height, width = frame.shape[:2]
        lines = [
            _label_line(class_id, polygon, width, height)
            for class_id, items in sorted(refined_polys.items())
            for polygon in items
        ]
        issues = [issue for line in lines for issue in parse_seg_line(line)[2]]
        if not lines or any(issue.severity == "error" for issue in issues):
            manifest.append({"image": image_path.name, "status": "rejected", "reason": "invalid_label"})
            continue
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")

        preview = frame.copy()
        overlay = frame.copy()
        colors = {0: (0, 0, 255), 1: (0, 200, 0), 2: (255, 128, 0), 3: (0, 255, 255), 4: (255, 0, 255)}
        for class_id, items in refined_polys.items():
            for polygon in items:
                pts = polygon.astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(overlay, [pts], colors.get(class_id, (255, 255, 255)))
        preview = cv2.addWeighted(overlay, 0.45, preview, 0.55, 0)
        cv2.putText(
            preview,
            f"pseudo-label (not GT) teacher={args.teacher} lines={ok_lines}/8 "
            f"median={final_support['median_px']}px hit3={final_support['hit3']}",
            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.imwrite(str(preview_dir / f"{image_path.stem}.jpg"), preview)

        manifest.append({
            "image": image_path.name,
            "status": "accepted",
            "provenance": f"pseudo:{args.teacher}+white_line_snap",
            "teacher_fit": fit,
            "ok_lines": ok_lines,
            "final_support": final_support,
            "line_qa": line_qa,
            "classes": {
                COURT_LINE_CLASSES[c]: len(items) for c, items in sorted(refined_polys.items())
            },
        })
        accepted += 1

    weights = {
        "classical_detector": _sha256(ROOT / "src" / "pickleball_ai" / "detection" / "court_boundary_detector.py"),
        "pose8": _sha256(POSE8_WEIGHTS),
        "pose12": _sha256(POSE12_WEIGHTS),
    }
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "images": len(images),
        "accepted": accepted,
        "skipped": sum(1 for m in manifest if m["status"] == "exists"),
        "rejected": sum(1 for m in manifest if m["status"] == "rejected"),
        "teacher": args.teacher,
        "tool": "tools/build_court_line_pseudo_dataset.py",
        "label_kind": "pseudo (not ground truth)",
        "provenance": "teacher homography + per-line snap to painted pixels",
        "weights_sha256": weights,
    }
    (args.out / "pseudo_manifest.json").write_text(
        json.dumps({"summary": summary, "records": manifest}, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

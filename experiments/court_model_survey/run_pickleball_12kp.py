"""Zero-shot survey of the 12-keypoint pickleball court YOLO11-pose model.

Source: https://github.com/Pranav-B-0071/PickleBall_Linecaller_Final
Checkpoint: models/best.pt (yolo11m-pose, 12 court keypoints, trained at 1280).
The upstream repository has no LICENSE file, so the checkpoint is treated as
evaluation-only material: it is never copied into ``models/``, never shipped,
and never used to train a distributed model without the author's permission.

The 12 keypoints follow the upstream ``court_model.py`` order; the mapping to
this survey's canonical court frame (x in [-10, 10], y = 0 near baseline,
y = 44 far baseline) is encoded in ``KP_COURT_FEET``.

Nothing here is used by production.  It writes only under ``experiments/``.
"""

from __future__ import annotations

import argparse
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
from run_pickleball_yolopose import (  # noqa: E402
    _draw_overlay,
    _leave_one_out_error,
    _line_support,
    _outer_geometry,
    _project_segments,
    _white_line_distance,
)

# Upstream keypoint order (court_model.KEYPOINTS, x: 0..20 ft, y: 0 far -> 44 near)
# mapped to survey canonical feet (x: -10..10, y: 0 near -> 44 far).
KP_COURT_FEET = np.array(
    [
        [-10.0, 44.0],  # 0  far baseline left
        [0.0, 44.0],    # 1  far baseline mid
        [10.0, 44.0],   # 2  far baseline right
        [10.0, 29.0],   # 3  far kitchen right
        [0.0, 29.0],    # 4  far kitchen mid
        [-10.0, 29.0],  # 5  far kitchen left
        [-10.0, 15.0],  # 6  near kitchen left
        [0.0, 15.0],    # 7  near kitchen mid
        [10.0, 15.0],   # 8  near kitchen right
        [10.0, 0.0],    # 9  near baseline right
        [0.0, 0.0],     # 10 near baseline mid
        [-10.0, 0.0],   # 11 near baseline left
    ],
    dtype=np.float32,
)
CORNER_INDICES = (0, 2, 9, 11)  # tl far-left, tr far-right, br near-right, bl near-left
NEAR_INDICES = (6, 7, 8, 9, 10, 11)
FAR_INDICES = (0, 1, 2, 3, 4, 5)
OUTER_ORDER = [0, 2, 9, 11]


def _fit_homography(kp: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """Fit image->court on confident keypoints, degrading to all when needed."""
    info = {"fit_kind": "confident", "fit_points": int(valid.sum())}
    mask = valid
    if int(mask.sum()) < 4:
        mask = np.ones(len(kp), dtype=bool)
        info["fit_kind"] = "all_keypoints"
    if int(mask.sum()) < 4:
        return None, info
    pts = kp[mask].astype(np.float32)
    court = KP_COURT_FEET[mask]
    h_img_to_court, _ = cv2.findHomography(
        pts, court, cv2.RANSAC if len(pts) > 4 else 0, 3.0
    )
    if h_img_to_court is None:
        h_img_to_court, _ = cv2.findHomography(pts, court, 0)
    if h_img_to_court is None or not np.isfinite(h_img_to_court).all():
        return None, info
    try:
        h_court_to_img = np.linalg.inv(h_img_to_court)
    except np.linalg.LinAlgError:
        return None, info
    if not np.isfinite(h_court_to_img).all():
        return None, info
    return h_court_to_img, info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path,
                        default=REPO / "data" / "court_lines" / "raw" / "images")
    parser.add_argument("--weights", type=Path,
                        default=HERE / "weights" / "pickleball_court_12kp_pranav_best.pt")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--overlays", type=Path,
                        default=HERE / "overlays" / "pickleball_12kp")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=5)
    parser.add_argument("--kp-conf", type=float, default=0.5)
    parser.add_argument("--box-conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tag", default="pickleball_12kp")
    args = parser.parse_args()

    from ultralytics import YOLO

    from pickleball_ai.detection.ball_detector import resolve_device

    device = resolve_device(args.device)
    print(f"device: {device}", flush=True)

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
                device=device,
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
            "strong": False,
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
                if raw_xy.shape[0] != 12:
                    record["reasons"].append(f"unexpected_keypoint_count:{raw_xy.shape[0]}")
                else:
                    kp = raw_xy.astype(np.float32)
                    kc = raw_cf.astype(np.float32)
                    record["keypoints"] = [
                        [round(float(x), 1), round(float(y), 1)] for x, y in kp
                    ]
                    record["keypoint_conf"] = [round(float(v), 3) for v in kc]
                    valid = kc >= args.kp_conf
                    record["valid_keypoints"] = int(valid.sum())
                    record["mean_keypoint_conf"] = round(float(kc.mean()), 3)
                    record["has_near"] = bool(any(valid[i] for i in NEAR_INDICES))
                    record["has_far"] = bool(any(valid[i] for i in FAR_INDICES))

                    if valid.sum() < 6:
                        record["reasons"].append("too_few_valid_keypoints")
                    h_court_to_img, fit_info = _fit_homography(kp, valid)
                    record.update(fit_info)
                    if fit_info["fit_kind"] == "all_keypoints":
                        record["reasons"].append("geometry_from_all_keypoints")
                    if h_court_to_img is None:
                        record["reasons"].append("homography_failed")
                    else:
                        segments = _project_segments(h_court_to_img)
                        overt = np.array(kp[list(OUTER_ORDER)], dtype=np.float32)
                        geom = _outer_geometry(overt, image.shape[:2])
                        dist, white_frac = _white_line_distance(image)
                        support = _line_support(segments, dist)
                        pt_mask = valid if int(valid.sum()) >= 4 else np.ones(12, dtype=bool)
                        loo, loo_n = _leave_one_out_error(
                            kp[pt_mask], KP_COURT_FEET[pt_mask]
                        )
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
                        record["strong"] = bool(
                            reliable
                            and valid.sum() >= 8
                            and (loo is not None and loo <= 8.0)
                            and support["median_px"] is not None
                            and support["median_px"] <= 8.0
                            and record["selected_box_conf"] >= 0.5
                        )

                        label = (
                            f"pb12kp: reliable={record['reliable']} strong={record['strong']} "
                            f"box={record['selected_box_conf']:.2f} kp={int(valid.sum())}/12"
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

        label = "pb12kp: NO DETECTION"
        overlay = _draw_overlay(image, None, None, None, None, None, None, label)
        write_image(args.overlays / f"{path.stem}.jpg", overlay)
        records.append(record)
        if index % 10 == 0 or index == len(images):
            print(f"  {index}/{len(images)} processed", flush=True)

    detected = [r for r in records if r.get("box_count", 0) > 0]
    confident = [r for r in detected
                 if (r.get("selected_box_conf") or 0.0) >= args.box_conf]
    reliability = [r for r in records if r.get("reliable")]
    strong = [r for r in records if r.get("strong")]
    reason_counts: dict[str, int] = {}
    for r in records:
        for reason in r.get("reasons", []):
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    report = {
        "tool": "pickleball 12-keypoint YOLO11-pose "
                "(Pranav-B-0071/PickleBall_Linecaller_Final)",
        "weights": str(args.weights),
        "weights_sha256": "DABB16C6511352FA91082A097A9B371866322E32EA57F2B04B71B426A4D53FFA",
        "license": "No LICENSE file upstream -> evaluation-only, not redistributed",
        "provenance": {
            "repo": "https://github.com/Pranav-B-0071/PickleBall_Linecaller_Final",
            "checkpoint": "models/best.pt",
            "train_args_model": "yolo11m-pose.pt",
            "train_imgsz": 1280,
            "epochs": 200,
        },
        "model_load_ms": round(load_ms, 2),
        "settings": {
            "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou,
            "max_det": args.max_det, "kp_conf": args.kp_conf,
            "box_conf": args.box_conf, "device": device,
        },
        "images_dir": str(args.images),
        "timing": timer.summary(),
        "summary": {
            "total": len(records),
            "detected_any_conf": len(detected),
            "detected_conf_ge_threshold": len(confident),
            "geometry_computed": len(reliability) + len(
                [r for r in records if r.get("geometry") and not r.get("reliable")]
            ),
            "reliable_geometry": len(reliability),
            "strong_geometry": len(strong),
            "detection_rate": round(len(confident) / max(1, len(records)), 4),
            "reliable_rate": round(len(reliability) / max(1, len(records)), 4),
            "strong_rate": round(len(strong) / max(1, len(records)), 4),
            "class_totals_reliable": {
                "baseline": 2 * len(reliability),
                "sideline": 2 * len(reliability),
                "kitchen_line": 2 * len(reliability),
                "centerline": 1 * len(reliability),
                "other_court_line": 0,
            },
            "reasons": reason_counts,
            "reliable_images": [r["image"] for r in reliability],
            "strong_images": [r["image"] for r in strong],
        },
        "records": records,
    }
    save_json(args.out / f"{args.tag}_benchmark.json", report)
    print(f"wrote {args.out / f'{args.tag}_benchmark.json'}")
    print(f"  detected(any)={len(detected)}/{len(records)} "
          f"confident={len(confident)} reliable={len(reliability)} strong={len(strong)}")
    print(f"  timing={report['timing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

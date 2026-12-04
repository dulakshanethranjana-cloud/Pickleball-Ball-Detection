"""Real target-domain line metrics on the three human-accepted labelled images.

Only ``labels/`` entries with polygons are trusted.  The eight
``labels_assisted/`` proposals are *not* used as ground truth.

Metrics are line-band precision/recall at a pixel tolerance: a projected line is
correct when it lands close to a painted line of the same class, and a painted
line is covered when a projected line of the same class passes near it.  This is
a tiny sample (3 images) and must not be presented as a general accuracy claim.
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

CLASS_NAMES = {
    0: "baseline",
    1: "sideline",
    2: "kitchen_line",
    3: "centerline",
    4: "other_court_line",
}


def parse_label_file(path: Path) -> list[dict]:
    segments = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 9:
            continue
        cls = int(float(parts[0]))
        coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float64)
        pts = coords.reshape(-1, 2)
        if len(pts) < 4:
            continue
        # Thin quadrilateral: the centreline joins the midpoints of the two
        # short ends.  Pick the longest pair of edge midpoints.
        mids = [
            (pts[i] + pts[(i + 1) % len(pts)]) / 2.0 for i in range(len(pts))
        ]
        if len(pts) == 4:
            pairs = [
                (mids[0], mids[2]),
                (mids[1], mids[3]),
            ]
            a, b = max(pairs, key=lambda ab: np.linalg.norm(ab[0] - ab[1]))
        else:
            a, b = mids[0], mids[len(mids) // 2]
        segments.append({"class_name": CLASS_NAMES.get(cls, str(cls)), "a": a, "b": b})
    return segments


def _to_pixels(segments: list[dict], size: tuple[int, int]) -> list[dict]:
    h, w = size
    out = []
    for seg in segments:
        a = np.array([seg["a"][0] * w, seg["a"][1] * h], dtype=np.float64)
        b = np.array([seg["b"][0] * w, seg["b"][1] * h], dtype=np.float64)
        out.append({"class_name": seg["class_name"], "a": a, "b": b})
    return out


def _point_segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-9:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(points - proj, axis=1)


def _endpoints(seg: dict) -> tuple[np.ndarray, np.ndarray]:
    if "a" in seg and "b" in seg:
        return np.asarray(seg["a"], dtype=np.float64), np.asarray(seg["b"], dtype=np.float64)
    pts = np.asarray(seg["image_px"], dtype=np.float64)
    return pts[0], pts[-1]


def _sample(seg: dict, n: int = 100) -> np.ndarray:
    a, b = _endpoints(seg)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
    return a[None, :] * (1.0 - t) + b[None, :] * t


def _distance_to_class(points: np.ndarray, segs: list[dict], cls: str) -> np.ndarray | None:
    candidates = [s for s in segs if s["class_name"] == cls]
    if not candidates:
        return None
    distances = []
    for seg in candidates:
        a, b = _endpoints(seg)
        distances.append(_point_segment_distance(points, a, b))
    return np.min(np.stack(distances, axis=0), axis=0)


def score_prediction(
    gt: list[dict], pred: list[dict] | None, tolerance: float
) -> dict:
    classes = sorted({s["class_name"] for s in gt})
    per_class = {}
    for cls in classes:
        gt_cls = [s for s in gt if s["class_name"] == cls]
        pred_cls = [s for s in pred or [] if s["class_name"] == cls]
        if not pred_cls:
            per_class[cls] = {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                              "pred_segments": 0, "gt_segments": len(gt_cls)}
            continue
        pred_pts = np.concatenate([_sample(s) for s in pred_cls], axis=0)
        gt_pts = np.concatenate([_sample(s) for s in gt_cls], axis=0)
        d_pred = _distance_to_class(pred_pts, gt_cls, cls)
        d_gt = _distance_to_class(gt_pts, pred_cls, cls)
        precision = float((d_pred <= tolerance).mean())
        recall = float((d_gt <= tolerance).mean())
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "pred_segments": len(pred_cls),
            "gt_segments": len(gt_cls),
        }
    if per_class:
        f1s = [v["f1"] for v in per_class.values()]
        macro = float(np.mean(f1s))
    else:
        macro = 0.0
    return {"macro_f1": round(macro, 4), "per_class": per_class}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path,
                        default=REPO / "data" / "court_lines" / "raw" / "labels")
    parser.add_argument("--images", type=Path,
                        default=REPO / "data" / "court_lines" / "raw" / "images")
    parser.add_argument("--pickleball", type=Path,
                        default=HERE / "results" / "pickleball_yolopose_benchmark.json")
    parser.add_argument("--tennis-transfer", type=Path,
                        default=HERE / "results" / "tennis_transfer_analysis.json")
    parser.add_argument("--out", type=Path,
                        default=HERE / "results" / "labelled_subset_metrics.json")
    parser.add_argument("--tolerance", type=float, default=10.0)
    args = parser.parse_args()

    pb = {r["image"]: r for r in
          json.loads(args.pickleball.read_text(encoding="utf-8"))["records"]}
    tt = {r["image"]: r for r in
          json.loads(args.tennis_transfer.read_text(encoding="utf-8"))["records"]}

    images = [p for p in sorted(args.labels.glob("*.txt")) if p.stat().st_size > 0]
    report = {"tolerance_px": args.tolerance, "images": [], "summary": {}}
    for label_path in images:
        name = label_path.stem + ".jpg"
        image = read_image(args.images / name)
        if image is None:
            continue
        gt_norm = parse_label_file(label_path)
        gt = _to_pixels(gt_norm, image.shape[:2])
        entry = {"image": name, "gt_segments": len(gt), "models": {}}

        pb_rec = pb.get(name, {})
        pb_segs = (pb_rec.get("geometry") or {}).get("projected_segments")
        entry["models"]["pickleball_yolov8pose"] = score_prediction(gt, pb_segs, args.tolerance)

        tt_rec = tt.get(name, {}).get("models", {})
        for model in ("tennis_resnet50", "tennis_court_detector"):
            modes = tt_rec.get(model, {}).get("modes", {})
            for mode, data in modes.items():
                entry["models"][f"{model}:{mode}"] = score_prediction(
                    gt, data.get("projected_segments"), args.tolerance
                )
        report["images"].append(entry)

    # Macro average across the labelled images for each model/mode.
    keys = set()
    for entry in report["images"]:
        keys.update(entry["models"])
    for key in sorted(keys):
        rows = [e["models"].get(key) for e in report["images"]]
        rows = [r for r in rows if r]
        report["summary"][key] = {
            "images": len(rows),
            "mean_macro_f1": round(float(np.mean([r["macro_f1"] for r in rows])), 4)
            if rows else None,
            "per_image": [
                {"image": e["image"], "macro_f1": e["models"][key]["macro_f1"]}
                for e in report["images"] if key in e["models"]
            ],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")
    print(json.dumps(report["summary"], indent=2))
    print(json.dumps([{"image": e["image"], "gt": e["gt_segments"],
                       "scores": {k: v["macro_f1"] for k, v in e["models"].items()}}
                      for e in report["images"]], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

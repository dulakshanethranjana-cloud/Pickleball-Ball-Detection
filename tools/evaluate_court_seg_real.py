"""Evaluate a trained court-line segmenter on *real* frames without ground truth.

There is no public pixel ground truth for broadcast pickleball footage, so this
tool measures three honest proxies instead of inventing accuracy:

1. paint alignment   -- samples the centre of every predicted line polygon and
   measures distance to the painted white line (HSV mask).  High support means
   the prediction follows real paint.
2. label-set agreement -- on the 57-image review set, counts how often the model
   fires per image and how that relates to the reviewers' accepted/negative
   status.  This is agreement with the label set, not accuracy.
3. latency           -- CPU timing at the requested input size.

Example:
    PYTHONPATH=src:tools python tools/evaluate_court_seg_real.py \
        --model experiments/court_seg_runs/.../weights/best.pt \
        --images data/court_lines/pseudo_demo/images \
        --photos data/court_lines/raw \
        --out experiments/court_seg_runs/.../real_eval.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from build_court_line_pseudo_dataset import _white_distance  # noqa: E402
from court_line_sources import sha256_file  # noqa: E402
from pickleball_ai.detection.ball_detector import describe_device  # noqa: E402
from pickleball_ai.segmentation import CourtLineSegmenter  # noqa: E402


def polygon_centre_line(poly: np.ndarray, samples: int = 40) -> np.ndarray:
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return np.zeros((0, 2))
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    a, b = pts[i], pts[j]
    if np.linalg.norm(b - a) < 3:
        return np.zeros((0, 2))
    t = np.linspace(0.05, 0.95, samples)[:, None]
    return a[None, :] * (1 - t) + b[None, :] * t


def line_support(frame: np.ndarray, dist: np.ndarray, poly: np.ndarray) -> dict | None:
    points = polygon_centre_line(poly)
    if len(points) == 0:
        return None
    h, w = dist.shape
    xs = np.clip(points[:, 0].round().astype(int), 0, w - 1)
    ys = np.clip(points[:, 1].round().astype(int), 0, h - 1)
    values = dist[ys, xs]
    return {
        "median_px": round(float(np.median(values)), 2),
        "hit3": round(float(np.mean(values <= 3.0)), 3),
        "samples": int(len(values)),
    }


def evaluate_dir(segmenter: CourtLineSegmenter, image_dir: Path, imgsz: int, conf: float) -> dict:
    records = []
    timings = []
    for path in sorted(image_dir.glob("*.jpg")):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        started = time.perf_counter()
        segmentation = segmenter.predict(frame, conf=conf, imgsz=imgsz)
        timings.append((time.perf_counter() - started) * 1000.0)
        dist = _white_distance(frame)
        lines = []
        for line in segmentation.lines:
            if line.polygon is None:
                continue
            support = line_support(frame, dist, line.polygon)
            if support is None:
                continue
            lines.append(
                {
                    "class": line.class_name,
                    "conf": round(float(line.confidence), 3),
                    **support,
                    "paint_aligned": support["median_px"] <= 3.0 and support["hit3"] >= 0.5,
                }
            )
        aligned = sum(1 for line in lines if line["paint_aligned"])
        records.append(
            {
                "image": path.name,
                "detections": len(segmentation.lines),
                "lines": lines,
                "paint_aligned_lines": aligned,
                "classes": dict(Counter(line["class"] for line in lines)),
                "inference_ms": round(segmentation.inference_ms, 1),
            }
        )
    aligned_lines = [line for rec in records for line in rec["lines"] if line["paint_aligned"]]
    summary = {
        "images": len(records),
        "images_with_detection": sum(1 for rec in records if rec["detections"] > 0),
        "images_with_aligned_line": sum(1 for rec in records if rec["paint_aligned_lines"] > 0),
        "images_with_three_aligned": sum(1 for rec in records if rec["paint_aligned_lines"] >= 3),
        "lines_total": sum(rec["detections"] for rec in records),
        "lines_paint_aligned": len(aligned_lines),
        "aligned_by_class": dict(Counter(line["class"] for line in aligned_lines)),
        "timing_ms": {
            "mean": round(statistics.fmean(timings), 1) if timings else None,
            "p50": round(statistics.median(timings), 1) if timings else None,
            "p95": round(float(np.percentile(timings, 95)), 1) if timings else None,
        },
    }
    return {"summary": summary, "records": records}


def label_set_agreement(segmenter: CourtLineSegmenter, raw_root: Path, imgsz: int, conf: float) -> dict:
    status_path = raw_root / "review_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    rows = []
    for path in sorted((raw_root / "images").glob("*.jpg")):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        segmentation = segmenter.predict(frame, conf=conf, imgsz=imgsz)
        review = status.get(path.name, "unknown")
        if isinstance(review, dict):
            review = review.get("status", "unknown")
        rows.append({"image": path.name, "review": review, "detections": len(segmentation.lines)})
    per_status = {}
    for review in sorted({row["review"] for row in rows}):
        subset = [row for row in rows if row["review"] == review]
        fired = sum(1 for row in subset if row["detections"] > 0)
        per_status[str(review)] = {"images": len(subset), "fired": fired}
    return {"note": "agreement with reviewer label set, not accuracy", "per_status": per_status, "records": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", type=Path, default=ROOT / "data/court_lines/pseudo_demo/images")
    parser.add_argument("--photos", type=Path, default=ROOT / "data/court_lines/raw")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/court_seg_runs/real_eval.json")
    args = parser.parse_args(argv)

    print(f"[device] court segmenter: {describe_device(args.device)}")
    segmenter = CourtLineSegmenter(args.model, imgsz=args.imgsz, conf=args.conf, device=args.device)
    broadcast = evaluate_dir(segmenter, args.images, args.imgsz, args.conf)
    photos = label_set_agreement(segmenter, args.photos, args.imgsz, args.conf)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": str(args.model),
        "model_sha256": sha256_file(Path(args.model)),
        "device": segmenter.device,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "note": "No pixel ground truth exists for these frames. Paint alignment and label-set agreement are proxies, not accuracy.",
        "broadcast": {"dir": str(args.images), **broadcast},
        "photos": {"dir": str(args.photos), **photos},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"broadcast": broadcast["summary"], "photos": photos["per_status"]}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

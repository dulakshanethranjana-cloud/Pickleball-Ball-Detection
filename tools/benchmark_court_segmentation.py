"""Measure court-line segmentation latency at several input resolutions.

Accuracy is *not* measured here: that requires the labelled test split and the
evaluation notebook.  This tool only answers "how expensive is segmentation on
this machine", which is what the live-pipeline throttling settings need.

Example::

    python tools/benchmark_court_segmentation.py --model models/court_lines_best.pt \
        --images data/court_lines/test/images --imgsz 480 640 960 --repeat 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from court_line_dataset import IMAGE_SUFFIXES  # noqa: E402
from pickleball_ai.segmentation import CourtLineGeometryEstimator, CourtLineSegmenter  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True, help="directory of representative frames")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[480, 640, 960])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", default="output/court_segmentation_benchmark.json")
    args = parser.parse_args(argv)

    paths = sorted(
        p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )[:8]
    frames = [cv2.imread(str(path)) for path in paths]
    frames = [frame for frame in frames if frame is not None]
    if not frames:
        print(json.dumps({"error": "no readable images"}))
        return 1

    estimator = CourtLineGeometryEstimator()
    results = []
    for imgsz in args.imgsz:
        segmenter = CourtLineSegmenter(
            args.model, imgsz=imgsz, conf=args.conf, device=args.device
        )
        segmenter.warmup()
        latencies: list[float] = []
        reliable = 0
        per_image: list[dict] = []
        for repeat in range(max(1, args.repeat)):
            for frame in frames:
                started = time.perf_counter()
                segmentation = segmenter.predict(frame)
                geometry = estimator.estimate(segmentation)
                latencies.append((time.perf_counter() - started) * 1000.0)
                if repeat == 0:
                    reliable += int(geometry.reliable)
                    per_image.append(
                        {
                            "detections": len(segmentation.lines),
                            "reliable": geometry.reliable,
                        }
                    )
        latencies.sort()
        median = statistics.median(latencies)
        results.append(
            {
                "imgsz": imgsz,
                "device": segmenter.device,
                "frames": len(frames),
                "repeats": max(1, args.repeat),
                "median_ms": round(median, 2),
                "mean_ms": round(statistics.fmean(latencies), 2),
                "p95_ms": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2),
                "max_fps_single_camera": round(1000.0 / median, 2) if median > 0 else None,
                "reliable_first_pass": reliable,
                "per_image": per_image,
            }
        )
        print(
            f"imgsz={imgsz:4d} device={segmenter.device:6s} "
            f"median={median:7.1f} ms  p95={results[-1]['p95_ms']:7.1f} ms  "
            f"reliable={reliable}/{len(frames)}",
            flush=True,
        )

    output = {
        "model": str(Path(args.model).resolve()),
        "note": "latency only; accuracy must be measured on the labelled test split",
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

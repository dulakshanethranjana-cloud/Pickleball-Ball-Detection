"""Measure real end-to-end YOLO latency at different input sizes.

Nothing is estimated: every reported number comes from wall-clock timing of
YOLO.predict on this machine. Use --source to benchmark on a real frame.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/pickleball_yolov8n.pt")
    parser.add_argument("--source", type=Path, default=None, help="image used for benchmarking")
    parser.add_argument("--imgsz", default="320,416,512,640")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    if args.source and args.source.exists():
        frame = cv2.imread(str(args.source))
        if frame is None:
            raise SystemExit(f"could not read {args.source}")
    else:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.circle(frame, (640, 360), 40, (40, 160, 240), -1)

    print(f"model={args.model} names={model.names} frame={frame.shape[1]}x{frame.shape[0]}")
    for size in (int(s) for s in args.imgsz.split(",")):
        for _ in range(args.warmup):
            model.predict(source=frame, imgsz=size, conf=0.25, device="cpu", verbose=False)
        times = []
        for _ in range(args.runs):
            started = time.perf_counter()
            model.predict(source=frame, imgsz=size, conf=0.25, device="cpu", verbose=False)
            times.append((time.perf_counter() - started) * 1000.0)
        mean = statistics.mean(times)
        p95 = sorted(times)[max(0, int(0.95 * len(times)) - 1)]
        print(
            f"imgsz={size:4d}  mean={mean:6.2f} ms  p95={p95:6.2f} ms  "
            f"throughput={1000.0 / mean:5.1f} FPS (single-thread, measured)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

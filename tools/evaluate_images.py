"""Run the trained model over a folder of images and save annotated results.

Useful for checking close-up performance and for producing evidence images:
    python tools/evaluate_images.py --source data/raw/web --out runs/closeup_eval
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/pickleball_yolov8n.pt")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs/closeup_eval")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    class_ids = [
        i for i, n in model.names.items() if "pickle" in str(n).lower() or "ball" in str(n).lower()
    ] or sorted(model.names)
    images = sorted(
        p for p in args.source.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES
    )
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"no images under {args.source}")
    args.out.mkdir(parents=True, exist_ok=True)

    found = 0
    boxes_total = 0
    total_ms = 0.0
    for index, path in enumerate(images, start=1):
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        started = time.perf_counter()
        result = model.predict(
            source=frame,
            imgsz=args.imgsz,
            conf=args.conf,
            classes=class_ids,
            device="cpu",
            verbose=False,
        )[0]
        total_ms += (time.perf_counter() - started) * 1000.0
        detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            for (x1, y1, x2, y2), score in zip(
                result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()
            ):
                detections.append((int(x1), int(y1), int(x2), int(y2), float(score)))
        if detections:
            found += 1
            boxes_total += len(detections)
        annotated = frame.copy()
        for x1, y1, x2, y2, score in detections:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 230, 118), 2, cv2.LINE_AA)
            cv2.putText(
                annotated,
                f"pickleball {score:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 230, 118),
                2,
                cv2.LINE_AA,
            )
        target = args.out / path.name
        cv2.imwrite(str(target), annotated)
        print(f"[{index}/{len(images)}] {path.name}: {len(detections)} detection(s)")

    elapsed = total_ms / 1000.0
    print(
        f"[done] images_with_detection={found}/{len(images)} boxes={boxes_total} "
        f"avg_inference={total_ms / max(1, len(images)):.1f} ms "
        f"throughput={len(images) / max(1e-6, elapsed):.1f} img/s"
    )
    print(f"[done] annotated images: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

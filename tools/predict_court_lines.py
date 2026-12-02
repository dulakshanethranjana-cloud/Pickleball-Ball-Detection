"""Run the trained court-line segmentation model on images and save overlays.

This is the offline verification path used before enabling segmentation in the
live pipeline.  It never edits the model or the input images.

Example::

    python tools/predict_court_lines.py --model models/court_lines_best.pt \
        --source data/court_lines/test/images --out output/court_lines_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from court_line_dataset import IMAGE_SUFFIXES  # noqa: E402
from pickleball_ai.geometry.court_geometry import CourtSpec  # noqa: E402
from pickleball_ai.segmentation import (  # noqa: E402
    CourtLineGeometryEstimator,
    CourtLineSegmenter,
    draw_geometry,
    draw_segmentation,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True, help="image file or directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    source = Path(args.source)
    if source.is_dir():
        images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    else:
        images = [source]
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(json.dumps({"error": f"no images in {source}"}))
        return 1

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    segmenter = CourtLineSegmenter(
        args.model, imgsz=args.imgsz, conf=args.conf, device=args.device
    )
    estimator = CourtLineGeometryEstimator()
    court = CourtSpec()
    records = []
    reliable = 0
    for image_path in images:
        frame = cv2.imread(str(image_path))
        if frame is None:
            records.append({"image": image_path.name, "error": "unreadable"})
            continue
        segmentation = segmenter.predict(frame)
        geometry = estimator.estimate(segmentation, court)
        overlay = draw_segmentation(frame, segmentation)
        overlay = draw_geometry(overlay, geometry, court)
        cv2.imwrite(str(out / "images" / f"{image_path.stem}_overlay.jpg"), overlay)
        reliable += int(geometry.reliable)
        records.append(
            {
                "image": image_path.name,
                "segmentation": segmentation.as_dict(),
                "geometry": geometry.as_dict(),
            }
        )
    summary = {
        "model": str(Path(args.model).resolve()),
        "device": segmenter.device,
        "imgsz": args.imgsz,
        "images": len(records),
        "reliable_geometry": reliable,
        "images_checked": len(images),
        "records": records,
    }
    (out / "predictions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("device", "imgsz", "images", "reliable_geometry")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

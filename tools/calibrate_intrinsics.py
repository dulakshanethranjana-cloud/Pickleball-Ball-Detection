"""Calibrate a camera's intrinsics from chessboard photos.

Example:
    python tools/calibrate_intrinsics.py --images data/calibration/chess \
        --cols 9 --rows 6 --square-size 1.0 \
        --output config/intrinsics_camera1.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.calibration.camera_calibration import calibrate_from_images  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(paths: Sequence[str]) -> list[Path]:
    images: list[Path] = []
    for value in paths:
        path = Path(value)
        if path.is_dir():
            images.extend(
                child for child in sorted(path.iterdir()) if child.suffix.lower() in IMAGE_SUFFIXES
            )
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
    return images


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chessboard intrinsic calibration")
    parser.add_argument("--images", nargs="+", required=True, help="Image files or directories")
    parser.add_argument("--cols", type=int, default=9, help="Inner corners per row")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners per column")
    parser.add_argument("--square-size", type=float, default=1.0, help="Square size (any unit)")
    parser.add_argument("--width", type=int, default=0, help="Optional resize width")
    parser.add_argument("--height", type=int, default=0, help="Optional resize height")
    parser.add_argument("--output", required=True, help="Output intrinsics JSON path")
    args = parser.parse_args(argv)

    images = collect_images(args.images)
    if not images:
        parser.error("no calibration images found")
    if args.width > 0 and args.height > 0:
        image_size = (args.width, args.height)
    else:
        image_size = None
    intrinsics, rms_values = calibrate_from_images(
        images,
        cols=args.cols,
        rows=args.rows,
        square_size=args.square_size,
        image_size=image_size,
    )
    if not rms_values:
        parser.error("no chessboard was detected in any image")
    overall = (sum(value * value for value in rms_values) / len(rms_values)) ** 0.5
    intrinsics.rms = overall
    output = intrinsics.save(args.output)
    print(
        f"Used {len(rms_values)}/{len(images)} images; "
        f"reprojection RMS {overall:.3f} px"
    )
    print(
        f"fx={intrinsics.fx:.2f} fy={intrinsics.fy:.2f} "
        f"cx={intrinsics.cx:.2f} cy={intrinsics.cy:.2f} "
        f"size={intrinsics.width}x{intrinsics.height}"
    )
    print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

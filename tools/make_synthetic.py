"""Generate synthetic close-range Pickleball images for webcam-scale training.

A high-resolution Pickleball surface photo is cut into circular patches,
shaded into a sphere, and pasted at 36-220 px diameter onto real court
backgrounds (frames without balls). This adds the scale range a webcam sees
when the ball is 0.5-3 m from the lens.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def ball_patch(source: np.ndarray, rng: random.Random, size: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = source.shape[:2]
    side = int(min(h, w) * rng.uniform(0.55, 0.9))
    x = rng.randint(0, max(0, w - side))
    y = rng.randint(0, max(0, h - side))
    patch = source[y : y + side, x : x + side]
    patch = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        patch = cv2.flip(patch, 1)
    if rng.random() < 0.5:
        patch = cv2.flip(patch, 0)
    patch = cv2.rotate(patch, rng.choice([cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]))

    # Radial shading makes the flat photo read as a sphere.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = (size - 1) / 2.0
    radius = size / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, radius)
    light = np.clip(1.18 - 0.45 * dist**1.6, 0.45, 1.2)[..., None]
    patch = np.clip(patch.astype(np.float32) * light, 0, 255).astype(np.uint8)

    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size * 0.49), 255, -1, cv2.LINE_AA)
    return patch, mask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ball-photo",
        type=Path,
        default=ROOT / "data/raw/web/158133536_Pickleball_yellow_ball7.jpg",
    )
    parser.add_argument(
        "--backgrounds", type=Path, default=ROOT / "data/raw/kailucks/train"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data/synthetic")
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--min-diameter", type=int, default=36)
    parser.add_argument("--max-diameter", type=int, default=240)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    ball_source = cv2.imread(str(args.ball_photo))
    if ball_source is None:
        raise SystemExit(f"cannot read {args.ball_photo}")
    backgrounds = []
    label_dir = args.backgrounds / "labels"
    for image in sorted((args.backgrounds / "images").glob("*.jpg")):
        label = label_dir / (image.stem + ".txt")
        if label.exists() and label.stat().st_size == 0:
            frame = cv2.imread(str(image))
            if frame is not None:
                backgrounds.append(frame)
        if len(backgrounds) >= 250:
            break
    if not backgrounds:
        raise SystemExit(f"no empty backgrounds under {args.backgrounds}")

    image_dir = args.out / "images"
    label_dir_out = args.out / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir_out.mkdir(parents=True, exist_ok=True)

    for index in range(args.count):
        background = rng.choice(backgrounds)
        bg_h, bg_w = background.shape[:2]
        scale = max(args.width / bg_w, args.height / bg_h)
        background = cv2.resize(background, (int(bg_w * scale), int(bg_h * scale)))
        bh, bw = background.shape[:2]
        x0 = rng.randint(0, max(0, bw - args.width))
        y0 = rng.randint(0, max(0, bh - args.height))
        canvas = background[y0 : y0 + args.height, x0 : x0 + args.width].copy()
        if rng.random() < 0.5:
            canvas = cv2.flip(canvas, 1)

        lines = []
        for _ in range(1 if rng.random() < 0.8 else 2):
            diameter = rng.randint(args.min_diameter, max(args.min_diameter, args.max_diameter))
            patch, mask = ball_patch(ball_source, rng, diameter)
            if diameter <= min(args.width, args.height) - 20:
                px = rng.randint(0, args.width - diameter)
                py = rng.randint(0, args.height - diameter)
            else:
                # Close-range balls may extend past the frame edge.
                px = rng.randint(-diameter // 2, max(0, args.width - diameter // 2))
                py = rng.randint(-diameter // 2, max(0, args.height - diameter // 2))
            roi = canvas[
                max(0, py) : min(args.height, py + diameter),
                max(0, px) : min(args.width, px + diameter),
            ]
            patch_roi = patch[
                max(0, -py) : max(0, -py) + roi.shape[0],
                max(0, -px) : max(0, -px) + roi.shape[1],
            ]
            mask_roi = mask[
                max(0, -py) : max(0, -py) + roi.shape[0],
                max(0, -px) : max(0, -px) + roi.shape[1],
            ]
            if roi.size and patch_roi.size:
                roi[mask_roi > 0] = patch_roi[mask_roi > 0]
            x1 = max(0, px)
            y1 = max(0, py)
            x2 = min(args.width, px + diameter)
            y2 = min(args.height, py + diameter)
            if x2 - x1 < 24 or y2 - y1 < 24:
                continue
            cx = (x1 + x2) / 2 / args.width
            cy = (y1 + y2) / 2 / args.height
            lines.append(f"0 {cx:.6f} {cy:.6f} {(x2 - x1) / args.width:.6f} {(y2 - y1) / args.height:.6f}")

        if rng.random() < 0.5:
            canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
        if rng.random() < 0.3:
            canvas = np.clip(canvas.astype(np.int16) + rng.randint(-25, 25), 0, 255).astype(np.uint8)

        name = f"synth_{index:05d}"
        cv2.imwrite(str(image_dir / f"{name}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (label_dir_out / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[done] {args.count} synthetic images -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

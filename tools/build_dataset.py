"""Build the final training set from the annotated Roboflow/Kaggle frames.

Source: kailucks/pickleball-full-data-imgs (CC BY 4.0), 11,721 broadcast frames
with 14,830 single-class ball boxes.

Strategy:
  * split by match id so frames of the same rally never leak into validation;
  * keep full frames for wide-court context;
  * cut square crops around annotated balls (4-9x box size) so the model also
    sees webcam-like close-up balls occupying 10-25% of the image;
  * include frames without balls as natural hard negatives;
  * optionally add teacher-labelled close-up photos (Wikimedia / picklecam).
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

MATCH_RE = re.compile(r"match[_-]?(\d+)", re.IGNORECASE)


def read_label(path: Path) -> list[tuple[float, float, float, float]]:
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            boxes.append(tuple(float(v) for v in parts[1:5]))  # type: ignore[arg-type]
    return boxes


def write_label(path: Path, boxes: list[tuple[float, float, float, float]]) -> None:
    lines = [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def match_key(path: Path) -> str:
    match = MATCH_RE.search(path.name)
    return f"match_{int(match.group(1))}" if match else "unknown"


def transform_boxes(
    boxes: list[tuple[float, float, float, float]],
    width: int,
    height: int,
    x1: int,
    y1: int,
    crop_w: int,
    crop_h: int,
) -> list[tuple[float, float, float, float]]:
    out = []
    for cx, cy, bw, bh in boxes:
        bx1 = (cx - bw / 2) * width
        by1 = (cy - bh / 2) * height
        bx2 = (cx + bw / 2) * width
        by2 = (cy + bh / 2) * height
        ix1, iy1 = max(bx1, x1), max(by1, y1)
        ix2, iy2 = min(bx2, x1 + crop_w), min(by2, y1 + crop_h)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area = max(1e-6, (bx2 - bx1) * (by2 - by1))
        if inter / area < 0.35:
            continue
        ncx = (ix1 + ix2) / 2.0 - x1
        ncy = (iy1 + iy2) / 2.0 - y1
        nw = ix2 - ix1
        nh = iy2 - iy1
        if nw < 3 or nh < 3:
            continue
        out.append((ncx / crop_w, ncy / crop_h, nw / crop_w, nh / crop_h))
    return out


def make_crop(
    frame: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    focus: tuple[float, float, float, float],
    rng: random.Random,
    out_size: int,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]] | None:
    height, width = frame.shape[:2]
    fx, fy, fbw, fbh = focus
    cx, cy = fx * width, fy * height
    box_size = max(fbw * width, fbh * height, 4.0)
    side = box_size * rng.uniform(4.0, 9.0)
    side = max(160.0, min(side, min(height, width) * 0.96))
    side = min(side, max(height, width))
    jitter = box_size * 0.35
    center_x = cx + rng.uniform(-jitter, jitter)
    center_y = cy + rng.uniform(-jitter, jitter)
    side_int = int(round(side))
    x1 = int(round(min(max(0.0, center_x - side_int / 2), max(0, width - side_int))))
    y1 = int(round(min(max(0.0, center_y - side_int / 2), max(0, height - side_int))))
    x2 = min(width, x1 + side_int)
    y2 = min(height, y1 + side_int)
    crop_w, crop_h = x2 - x1, y2 - y1
    if crop_w < 32 or crop_h < 32:
        return None
    crop = frame[y1:y2, x1:x2]
    out_boxes = transform_boxes(boxes, width, height, x1, y1, crop_w, crop_h)
    if not out_boxes:
        return None
    crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return crop, out_boxes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/kailucks/train")
    parser.add_argument("--out", type=Path, default=ROOT / "data/dataset")
    parser.add_argument("--train-frames", type=int, default=900)
    parser.add_argument("--train-crops", type=int, default=1100)
    parser.add_argument("--train-negatives", type=int, default=220)
    parser.add_argument("--val-frames", type=int, default=120)
    parser.add_argument("--val-crops", type=int, default=120)
    parser.add_argument("--val-negatives", type=int, default=60)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument(
        "--extra-dir",
        action="append",
        default=[],
        help="close-up photos to auto-label with the teacher models (repeatable)",
    )
    parser.add_argument("--extra-conf", type=float, default=0.30)
    parser.add_argument("--teacher", action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    src_images = args.source / "images"
    src_labels = args.source / "labels"
    if not src_images.exists():
        raise SystemExit(f"source images not found: {src_images}")
    images = sorted(src_images.glob("*.jpg"))
    if not images:
        raise SystemExit(f"no images under {src_images}")

    by_match: dict[str, list[Path]] = defaultdict(list)
    positive: list[tuple[Path, list[tuple[float, float, float, float]]]] = []
    empty: list[Path] = []
    for image in images:
        boxes = read_label(src_labels / (image.stem + ".txt"))
        by_match[match_key(image)].append(image)
        if boxes:
            positive.append((image, boxes))
        else:
            empty.append(image)
    matches = sorted(by_match)
    val_count = max(2, int(round(len(matches) * 0.2)))
    rng.shuffle(matches)
    val_matches = set(matches[:val_count])
    print(f"[source] {len(images)} frames, {len(positive)} with ball, {len(empty)} empty")
    print(f"[split] {len(val_matches)}/{len(matches)} matches held out for validation")

    out: Path = args.out
    if args.clean and out.exists():
        shutil.rmtree(out)
    folders = {
        "ti": out / "images/train",
        "tl": out / "labels/train",
        "vi": out / "images/val",
        "vl": out / "labels/val",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    def add_full(image: Path, split: str, index: int) -> None:
        boxes = read_label(src_labels / (image.stem + ".txt"))
        prefix = "t" if split == "train" else "v"
        name = f"{prefix}_full_{index:05d}_{image.name[-24:]}"
        shutil.copy2(image, folders["ti" if split == "train" else "vi"] / name)
        write_label(
            folders["tl" if split == "train" else "vl"] / (Path(name).stem + ".txt"), boxes
        )

    def add_crop(
        frame: np.ndarray, boxes, focus, split: str, index: int
    ) -> bool:
        result = make_crop(frame, boxes, focus, rng, args.crop_size)
        if result is None:
            return False
        crop, crop_boxes = result
        prefix = "t" if split == "train" else "v"
        name = f"{prefix}_crop_{index:05d}.jpg"
        cv2.imwrite(
            str(folders["ti" if split == "train" else "vi"] / name),
            crop,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        write_label(folders["tl" if split == "train" else "vl"] / (Path(name).stem + ".txt"), crop_boxes)
        return True

    val_positive = [(p, b) for p, b in positive if match_key(p) in val_matches]
    train_positive = [(p, b) for p, b in positive if match_key(p) not in val_matches]
    val_empty = [p for p in empty if match_key(p) in val_matches]
    train_empty = [p for p in empty if match_key(p) not in val_matches]

    rng.shuffle(val_positive)
    rng.shuffle(train_positive)
    rng.shuffle(val_empty)
    rng.shuffle(train_empty)

    counts = {"train_images": 0, "val_images": 0, "train_crops": 0, "val_crops": 0}

    for i, (path, _boxes) in enumerate(val_positive[: args.val_frames]):
        add_full(path, "val", i)
        counts["val_images"] += 1
    for i, path in enumerate(val_empty[: args.val_negatives]):
        add_full(path, "val", 10_000 + i)
        counts["val_images"] += 1

    for i, (path, _boxes) in enumerate(train_positive[: args.train_frames]):
        add_full(path, "train", i)
        counts["train_images"] += 1
    for i, path in enumerate(train_empty[: args.train_negatives]):
        add_full(path, "train", 10_000 + i)
        counts["train_images"] += 1

    # Crops: walk distinct positives, 1-2 crops each, until the target count.
    def make_crop_split(pairs, split: str, target: int, start_index: int) -> int:
        made = 0
        index = start_index
        for path, boxes in pairs:
            if made >= target:
                break
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            focus_boxes = boxes[:]
            rng.shuffle(focus_boxes)
            for focus in focus_boxes[:2]:
                if made >= target:
                    break
                if add_crop(frame, boxes, focus, split, index):
                    made += 1
                    index += 1
        return made

    counts["val_crops"] = make_crop_split(val_positive, "val", args.val_crops, 0)
    counts["train_crops"] = make_crop_split(
        train_positive, "train", args.train_crops, 0
    )

    # Optional teacher-labelled close-up photos.
    if args.extra_dir:
        from label_dataset import label_image, load_teachers

        specs = args.teacher or [
            "models/teachers/pickleball-person-yolov8n.pt:1",
            "models/teachers/pickleball-12s.pt:0",
        ]
        teachers = load_teachers(specs)
        extra = []
        for directory in args.extra_dir:
            root = Path(directory)
            if root.exists():
                extra.extend(
                    sorted(
                        p
                        for p in root.rglob("*")
                        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
                    )
                )
        rng.shuffle(extra)
        extra_added = 0
        for path in extra:
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            boxes_px = label_image(frame, teachers, args.extra_conf, 640, 8)
            if not boxes_px:
                continue
            height, width = frame.shape[:2]
            norm_boxes = [
                ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
                for x, y, w, h, _score in boxes_px
            ]
            split = "val" if rng.random() < 0.25 else "train"
            prefix = "t" if split == "train" else "v"
            name = f"{prefix}_web_{extra_added:04d}.jpg"
            frame = cv2.resize(frame, (min(width, 1024), int(height * min(width, 1024) / width)))
            cv2.imwrite(
                str(folders["ti" if split == "train" else "vi"] / name),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )
            write_label(
                folders["tl" if split == "train" else "vl"] / (Path(name).stem + ".txt"),
                norm_boxes,
            )
            counts["train_images" if split == "train" else "val_images"] += 1
            extra_added += 1
        print(f"[extra] teacher-labelled close-ups added: {extra_added}")

    n_train = len(list(folders["ti"].glob("*.jpg")))
    n_val = len(list(folders["vi"].glob("*.jpg")))
    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {out.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: pickleball",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        f"[done] train={n_train} (crops={counts['train_crops']}) "
        f"val={n_val} (crops={counts['val_crops']})"
    )
    print(f"[done] yaml={data_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

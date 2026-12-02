"""Merge extra close-range image/label folders into a copy of the base dataset.

Usage:
    python tools/make_finetune_dataset.py \
        --base data/dataset --out data/dataset_ft \
        --extra data/synthetic --extra data/synthetic_large
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "data/dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "data/dataset_ft")
    parser.add_argument("--extra", type=Path, action="append", required=True)
    args = parser.parse_args(argv)

    if args.out.exists():
        shutil.rmtree(args.out)
    shutil.copytree(args.base, args.out)

    yaml_path = args.out / "data.yaml"
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    lines = [
        f"path: {args.out.as_posix()}" if line.startswith("path:") else line
        for line in lines
    ]
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    train_images = args.out / "images/train"
    train_labels = args.out / "labels/train"
    added = 0
    for extra in args.extra:
        image_dir = extra / "images"
        label_dir = extra / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise SystemExit(f"extra folder must contain images/ and labels/: {extra}")
        prefix = extra.name
        for image in sorted(image_dir.glob("*.jpg")):
            label = label_dir / (image.stem + ".txt")
            if not label.exists():
                continue
            shutil.copy2(image, train_images / f"{prefix}_{image.name}")
            shutil.copy2(label, train_labels / f"{prefix}_{label.name}")
            added += 1

    print(f"[done] {args.out}: +{added} training images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

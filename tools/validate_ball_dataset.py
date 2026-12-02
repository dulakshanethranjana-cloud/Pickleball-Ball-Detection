"""Validate a YOLO ball dataset without training anything.

Supports both common on-disk layouts:

  Roboflow export        root/{train,valid,test}/{images,labels}
  Prepared split         root/images/{train,val,test}
                         root/labels/{train,val,test}

Checks label/image pairing, class ids, box ranges and (on a sample) dHash
near-duplicates that cross split boundaries.  Writes a JSON report.

Example::

    python tools/validate_ball_dataset.py --root data/raw/kailucks
    python tools/validate_ball_dataset.py --root data/dataset --dedupe-sample 600
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from court_line_dataset import dhash64  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = ("train", "valid", "val", "test")


def load_names(root: Path) -> tuple[dict[int, str], dict]:
    """Read class names and raw metadata from data.yaml when present."""

    yaml_path = root / "data.yaml"
    if not yaml_path.exists():
        return {}, {}
    try:
        import yaml

        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # malformed yaml is reported, not fatal
        return {}, {"yaml_error": str(exc)}
    names = data.get("names") or {}
    if isinstance(names, list):
        names = {i: str(name) for i, name in enumerate(names)}
    else:
        names = {int(key): str(value) for key, value in names.items()}
    meta = {key: data.get(key) for key in ("nc", "train", "val", "test", "roboflow") if key in data}
    return names, meta


def discover_splits(root: Path) -> dict[str, tuple[Path, Path]]:
    splits: dict[str, tuple[Path, Path]] = {}
    for name in SPLIT_NAMES:
        images = root / name / "images"
        if images.is_dir():
            splits[name] = (images, root / name / "labels")
    if splits:
        return splits
    for name in ("train", "val", "test"):
        images = root / "images" / name
        if images.is_dir():
            splits[name] = (images, root / "labels" / name)
    return splits


def list_images(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def parse_label(path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[int], int]:
    boxes: list[tuple[int, float, float, float, float]] = []
    bad_lines: list[int] = []
    empty = 1
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        empty = 0
        if len(parts) != 5:
            bad_lines.append(number)
            continue
        try:
            cls = int(parts[0])
            cx, cy, w, h = (float(value) for value in parts[1:])
        except ValueError:
            bad_lines.append(number)
            continue
        boxes.append((cls, cx, cy, w, h))
    return boxes, bad_lines, empty


def hash_sample(images: list[Path], limit: int, rng: random.Random) -> list[Path]:
    if limit <= 0 or len(images) <= limit:
        return images
    return sorted(rng.sample(images, limit))


def find_hash_groups(paths: list[Path], max_distance: int) -> list[list[Path]]:
    entries = [(path, dhash64(path)) for path in paths]
    entries = [(path, digest) for path, digest in entries if digest is not None]
    parent = list(range(len(entries)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, (_, left) in enumerate(entries):
        for j in range(i + 1, len(entries)):
            if (left ^ entries[j][1]).bit_count() <= max_distance:
                a, b = find(i), find(j)
                if a != b:
                    parent[b] = a
    groups: dict[int, list[Path]] = {}
    for index, (path, _) in enumerate(entries):
        groups.setdefault(find(index), []).append(path)
    return [group for group in groups.values() if len(group) > 1]


def validate_split(images: list[Path], labels: Path, names: dict[int, str]) -> dict:
    stats = {
        "images": len(images),
        "labels_present": 0,
        "missing_labels": [],
        "empty_labels": 0,
        "boxes": 0,
        "images_with_boxes": 0,
        "boxes_per_image": [],
        "class_counts": Counter(),
        "unknown_class_boxes": 0,
        "malformed_lines": 0,
        "out_of_range_boxes": 0,
        "tiny_boxes": 0,
        "min_box_area_norm": None,
    }
    for image in images:
        label = labels / f"{image.stem}.txt"
        if not label.exists():
            stats["missing_labels"].append(image.name)
            continue
        stats["labels_present"] += 1
        boxes, bad_lines, empty = parse_label(label)
        stats["malformed_lines"] += len(bad_lines)
        if empty:
            stats["empty_labels"] += 1
        if boxes:
            stats["images_with_boxes"] += 1
        stats["boxes_per_image"].append(len(boxes))
        stats["boxes"] += len(boxes)
        for cls, cx, cy, w, h in boxes:
            stats["class_counts"][str(cls)] += 1
            if cls not in names:
                stats["unknown_class_boxes"] += 1
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                stats["out_of_range_boxes"] += 1
            area = w * h
            if area < 1e-4:
                stats["tiny_boxes"] += 1
            if stats["min_box_area_norm"] is None or area < stats["min_box_area_norm"]:
                stats["min_box_area_norm"] = area
    counts = stats["boxes_per_image"]
    stats["boxes_per_image"] = {
        "mean": round(statistics.mean(counts), 4) if counts else 0.0,
        "median": statistics.median(counts) if counts else 0,
        "max": max(counts) if counts else 0,
    }
    stats["class_counts"] = dict(stats["class_counts"])
    stats["missing_labels"] = stats["missing_labels"][:20]
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--max-hash-distance", type=int, default=5)
    parser.add_argument(
        "--dedupe-sample",
        type=int,
        default=400,
        help="images per split to dHash-check (0 = all; large sets get slow)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    root: Path = args.root
    names, meta = load_names(root)
    splits = discover_splits(root)
    if not splits:
        print(f"no dataset splits found under {root}", file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    report: dict = {
        "root": str(root.resolve()),
        "names": {str(key): value for key, value in names.items()},
        "data_yaml": meta,
        "splits": {},
        "dedupe": {"sample_per_split": args.dedupe_sample, "max_hash_distance": args.max_hash_distance},
    }
    sampled: dict[str, list[Path]] = {}
    for split, (image_dir, label_dir) in splits.items():
        images = list_images(image_dir)
        sampled[split] = hash_sample(images, args.dedupe_sample, rng)
        stats = validate_split(images, label_dir, names)
        stats["label_dir_present"] = label_dir.is_dir()
        if not label_dir.is_dir():
            stats["missing_labels"] = [image.name for image in images[:20]]
        report["splits"][split] = stats

    combined = [(split, path) for split, paths in sampled.items() for path in paths]
    groups = find_hash_groups([path for _, path in combined], args.max_hash_distance)
    owner = {path: split for split, path in combined}
    cross_split = []
    within = 0
    for group in groups:
        by_split: dict[str, list[str]] = {}
        for path in group:
            by_split.setdefault(owner[path], []).append(path.name)
        if len(by_split) > 1:
            cross_split.append({split: files[:5] for split, files in by_split.items()})
        else:
            within += 1
    report["dedupe"].update(
        {
            "checked_images": len(combined),
            "duplicate_groups": within + len(cross_split),
            "within_split_groups": within,
            "cross_split_groups": cross_split[:20],
            "cross_split_group_count": len(cross_split),
        }
    )

    errors = []
    for split, stats in report["splits"].items():
        if not stats["label_dir_present"]:
            errors.append(f"{split}: label directory missing")
        if stats["missing_labels"]:
            errors.append(f"{split}: {len(stats['missing_labels'])} image(s) without labels")
        if stats["malformed_lines"]:
            errors.append(f"{split}: {stats['malformed_lines']} malformed label line(s)")
        if stats["unknown_class_boxes"]:
            errors.append(f"{split}: {stats['unknown_class_boxes']} box(es) use class ids not in names")
        if stats["out_of_range_boxes"]:
            errors.append(f"{split}: {stats['out_of_range_boxes']} box(es) outside [0,1]")
    if len(cross_split) > 0:
        errors.append(
            f"{len(cross_split)} near-duplicate group(s) cross split boundaries"
        )
    report["errors"] = errors
    report["ok"] = not errors

    report_path = args.report or root / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"dataset: {root}")
    print(f"classes: {names or 'unknown (no data.yaml)'}")
    for split, stats in report["splits"].items():
        print(
            f"[{split}] images={stats['images']} boxes={stats['boxes']} "
            f"with_ball={stats['images_with_boxes']} empty={stats['empty_labels']} "
            f"missing_labels={len(stats['missing_labels'])} malformed={stats['malformed_lines']}"
        )
    dedupe = report["dedupe"]
    print(
        f"[dedupe] checked={dedupe['checked_images']} groups={dedupe['duplicate_groups']} "
        f"cross_split={dedupe['cross_split_group_count']}"
    )
    print(f"report: {report_path}")
    if errors:
        print("FAILED:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    print("OK: labels are well-formed and no sampled leakage was found")
    return 0


if __name__ == "__main__":
    sys.exit(main())

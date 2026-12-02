"""Verify that no image group crosses train/val/test boundaries.

Checks two independent sources of leakage:

1. ``frame_groups.json`` written by the paired-camera extractor (Camera 1/2
   frames of the same instant must share a split).
2. dHash near-duplicates among the split images themselves (catches manually
   moved or duplicated files).

Example::

    python tools/check_split_leakage.py \
        --raw data/court_lines/raw --split data/court_lines/split
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from court_line_dataset import IMAGE_SUFFIXES, load_frame_groups, near_duplicate_groups


def split_membership(split_root: Path) -> tuple[dict[str, str], list[str]]:
    membership: dict[str, str] = {}
    errors: list[str] = []
    for split in ("train", "val", "test"):
        folder = split_root / "images" / split
        if not folder.is_dir():
            continue
        for image in folder.iterdir():
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if image.name in membership:
                errors.append(
                    f"{image.name} appears in both {membership[image.name]} and {split}"
                )
            membership[image.name] = split
    return membership, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, help="split root (images/train, ...)")
    parser.add_argument("--raw", default=None, help="dataset root containing frame_groups.json")
    parser.add_argument("--max-hash-distance", type=int, default=5)
    if argv is None:
        args = parser.parse_args()
    else:
        args = parser.parse_args(argv)

    split_root = Path(args.split)
    membership, errors = split_membership(split_root)
    if not membership:
        print(f"no split images found under {split_root}", file=sys.stderr)
        return 2

    group_leaks: list[dict] = []
    manifest_path = None
    if args.raw:
        groups, manifest_path = load_frame_groups(Path(args.raw))
        members: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for name, key in groups.items():
            if name in membership:
                members[key][membership[name]].append(name)
        for key, by_split in members.items():
            if len(by_split) > 1:
                group_leaks.append({"group": key, "members": dict(by_split)})

    images = sorted(
        path
        for split in ("train", "val", "test")
        for path in (split_root / "images" / split).glob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    duplicate_groups, _ = near_duplicate_groups(images, args.max_hash_distance)
    hash_leaks = []
    for group in duplicate_groups:
        by_split: dict[str, list[str]] = defaultdict(list)
        for image in group:
            by_split[membership[image.name]].append(image.name)
        if len(by_split) > 1:
            hash_leaks.append(dict(by_split))

    report = {
        "split": str(split_root.resolve()),
        "frame_group_manifest": None if manifest_path is None else str(manifest_path.resolve()),
        "images": len(membership),
        "per_split": {
            split: sum(1 for value in membership.values() if value == split)
            for split in ("train", "val", "test")
        },
        "duplicate_names": errors,
        "frame_group_leaks": group_leaks,
        "hash_leaks": hash_leaks,
        "ok": not errors and not group_leaks and not hash_leaks,
    }
    report_path = split_root / "leakage_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("images", "per_split", "ok")}, indent=2))
    if not report["ok"]:
        print(
            f"LEAKAGE FOUND: {len(group_leaks)} frame-group leak(s), "
            f"{len(hash_leaks)} near-duplicate leak(s), {len(errors)} duplicate name(s). "
            f"See {report_path}",
            file=sys.stderr,
        )
        return 1
    print(f"no leakage found; report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

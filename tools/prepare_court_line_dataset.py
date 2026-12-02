"""Validate and split a YOLO-seg pickleball court-line dataset.

Examples
--------
Validate every image/label pair and print class counts::

    python tools/prepare_court_line_dataset.py validate --root data/court_lines/raw

Build a leakage-free 70/20/10 split plus dataset.yaml::

    python tools/prepare_court_line_dataset.py split \
        --root data/court_lines/raw --output data/court_lines/split

The tool never downloads data and never edits labels in place.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", required=True, help="dataset root (images/ + labels/)")


def main(argv: list[str] | None = None) -> int:
    from court_line_dataset import split_dataset, validate_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="audit labels and class balance")
    _add_common(validate)
    validate.add_argument("--report", default=None, help="write the JSON report here")
    validate.add_argument("--allow-empty", action="store_true", help="treat empty labels as valid negatives")

    split = sub.add_parser("split", help="create a 70/20/10 split with duplicate grouping")
    _add_common(split)
    split.add_argument("--output", required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--train", type=float, default=0.70)
    split.add_argument("--val", type=float, default=0.20)
    split.add_argument("--test", type=float, default=0.10)
    split.add_argument("--max-hash-distance", type=int, default=5)
    split.add_argument("--link", action="store_true", help="hard-link images instead of copying")
    split.add_argument("--overwrite", action="store_true")
    split.add_argument("--keep-invalid", action="store_true", help="do not skip invalid labels")

    args = parser.parse_args(argv)
    if not Path(args.root).is_dir():
        print(json.dumps({
            "root": str(Path(args.root)),
            "ok": False,
            "error": f"dataset root does not exist: {args.root}",
        }, indent=2))
        return 1
    if args.command == "validate":
        report = validate_dataset(args.root, report_path=args.report)
        print(json.dumps(report, indent=2))
        return 0 if report.get("ok") else 1

    result = split_dataset(
        args.root,
        args.output,
        ratios=(args.train, args.val, args.test),
        seed=args.seed,
        max_hash_distance=args.max_hash_distance,
        link=args.link,
        skip_errors=not args.keep_invalid,
        overwrite=args.overwrite,
    )
    print(json.dumps(result.as_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

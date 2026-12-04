"""Enforce training-quality gates on a court-line dataset.

Checks label validity/class mapping, per-class coverage, human-review coverage,
court/condition diversity, and (when a split exists) leakage between
train/val/test.  Writes a JSON and Markdown report and exits non-zero when an
essential gate fails.

Examples
--------
    python tools/validate_court_line_dataset.py --root data/court_lines/raw
    python tools/validate_court_line_dataset.py --root data/court_lines/raw \
        --split data/court_lines/split --min-images 300 --min-class-instances 25
    python tools/validate_court_line_dataset.py --root data/court_lines/raw \
        --assume-reviewed --strict-courts
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_split_leakage import split_membership  # noqa: E402
from court_line_dataset import (  # noqa: E402
    COURT_LINE_CLASSES,
    IMAGE_SUFFIXES,
    iter_dataset_pairs,
    load_frame_groups,
    near_duplicate_groups,
    validate_dataset,
)
from court_line_sources import read_json, write_json  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def reviewed_images(root: Path) -> tuple[set[str], dict[str, str]]:
    """Return accepted/negative image names and a per-status summary."""

    statuses: dict[str, dict] = {}
    for filename in ("review_status.json", "review_status_web.json"):
        payload = read_json(root / filename)
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, dict) and isinstance(value.get("status"), str):
                    statuses[key] = value
    accepted = {
        key
        for key, value in statuses.items()
        if value.get("status") in {"accepted", "negative"}
    }
    return accepted, {key: value.get("status", "") for key, value in statuses.items()}


def manifest_summary(root: Path, manifest_path: Optional[Path]) -> dict:
    path = manifest_path or (root / "dataset_manifest.json")
    payload = read_json(path) or {}
    entries = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return {
            "found": False,
            "path": str(path),
            "images": 0,
            "court_ids": [],
            "court_ids_known": 0,
            "court_ids_unknown": 0,
            "licenses": {},
            "sources": {},
            "brightness_bins": {},
            "quality_buckets": 0,
        }
    court_ids = sorted(
        {
            str(entry.get("court_id")).strip()
            for entry in entries
            if str(entry.get("court_id") or "").strip()
        }
    )
    licenses: Counter = Counter()
    sources: Counter = Counter()
    brightness: Counter = Counter()
    buckets: set[tuple[str, int, int]] = set()
    known = unknown = 0
    for entry in entries:
        if str(entry.get("court_id") or "").strip():
            known += 1
        elif entry.get("court_id_known") is not None:
            unknown += 1
        licenses[str(entry.get("license") or "unknown")] += 1
        sources[str(entry.get("source_name") or "unknown")] += 1
        bins = str(entry.get("quality_bin") or "unknown")
        brightness[bins] += 1
        try:
            bucket = (
                bins,
                int(float(entry.get("brightness") or 0) // 40),
                int(float(entry.get("saturation_mean") or 0) // 40),
            )
        except (TypeError, ValueError):
            continue
        buckets.add(bucket)
    return {
        "found": True,
        "path": str(path),
        "images": len(entries),
        "court_ids": court_ids,
        "court_ids_known": len(court_ids),
        "court_ids_unknown": unknown or max(0, len(entries) - known),
        "licenses": dict(licenses),
        "sources": dict(sources),
        "brightness_bins": dict(brightness),
        "quality_buckets": len(buckets),
    }


def leakage_summary(root: Path, split_root: Path, max_hash_distance: int = 5) -> dict:
    membership, duplicate_names = split_membership(split_root)
    images = sorted(
        path
        for split in ("train", "val", "test")
        for path in (split_root / "images" / split).glob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    groups, _ = near_duplicate_groups(images, max_hash_distance) if images else ([], [])
    hash_leaks = []
    for group in groups:
        by_split: dict[str, list[str]] = defaultdict(list)
        for image in group:
            by_split[membership[image.name]].append(image.name)
        if len(by_split) > 1:
            hash_leaks.append(dict(by_split))
    frame_leaks = []
    groups_manifest, manifest_path = load_frame_groups(root)
    if groups_manifest:
        members: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for name, key in groups_manifest.items():
            if name in membership:
                members[key][membership[name]].append(name)
        for key, by_split in members.items():
            if len(by_split) > 1:
                frame_leaks.append({"group": key, "members": dict(by_split)})
    per_split = {
        split: sum(1 for value in membership.values() if value == split)
        for split in ("train", "val", "test")
    }
    return {
        "split": str(split_root.resolve()),
        "images": len(membership),
        "per_split": per_split,
        "duplicate_names": duplicate_names,
        "frame_group_leaks": frame_leaks,
        "hash_leaks": hash_leaks,
        "frame_group_manifest": None if manifest_path is None else str(manifest_path),
        "ok": not duplicate_names and not frame_leaks and not hash_leaks,
    }


def evaluate_gates(
    *,
    root: Path,
    split: Optional[Path],
    manifest_path: Optional[Path],
    min_images: int,
    min_reviewed: int,
    min_class_instances: int,
    min_courts: int,
    max_invalid: int,
    max_missing_labels: int,
    allow_unreviewed: bool,
    assume_reviewed: bool,
    strict_courts: bool,
    min_test_images: int,
    max_hash_distance: int,
) -> dict:
    validation = validate_dataset(root)
    if validation.get("error"):
        return {
            "generated_at": _now(),
            "ok": False,
            "root": str(root.resolve()),
            "essential_failures": [validation["error"]],
            "warnings": [],
            "validation": validation,
            "manifest": manifest_summary(root, manifest_path),
            "review": {},
            "leakage": None,
        }

    classes = {
        name: int(validation.get("instances_per_class", {}).get(name, 0))
        for name in COURT_LINE_CLASSES
    }
    missing_classes = [name for name, count in classes.items() if count == 0]
    under_min = {
        name: count for name, count in classes.items() if 0 < count < min_class_instances
    }
    accepted, status_map = reviewed_images(root)
    if assume_reviewed or allow_unreviewed:
        reviewed_count = len(iter_dataset_pairs(root))
        review_provenance = (
            "assumed-reviewed by operator flag" if assume_reviewed else "unreviewed allowed by flag"
        )
    else:
        reviewed_count = len(accepted)
        review_provenance = "status files (accepted/negative)"

    manifest = manifest_summary(root, manifest_path)
    essential: list[str] = []
    warnings: list[str] = []
    if int(validation.get("images", 0)) < min_images:
        essential.append(
            f"only {validation.get('images', 0)} images; target minimum is {min_images}"
        )
    if int(validation.get("errors", 0)) > max_invalid:
        essential.append(
            f"{validation.get('errors')} label error(s) exceed limit {max_invalid}"
        )
    if missing_classes:
        essential.append("classes with zero instances: " + ", ".join(missing_classes))
    if under_min:
        essential.append(
            "classes below minimum instances: "
            + ", ".join(f"{name}={count}<{min_class_instances}" for name, count in under_min.items())
        )
    if reviewed_count < min_reviewed:
        essential.append(
            f"only {reviewed_count} human-reviewed images; minimum is {min_reviewed} "
            f"({review_provenance})"
        )
    missing_labels = sum(
        1
        for issue in validation.get("issues", [])
        if issue.get("severity") == "error" and "missing label" in issue.get("message", "")
    )
    if missing_labels > max_missing_labels:
        essential.append(
            f"{missing_labels} image(s) have no label file; limit is {max_missing_labels}"
        )

    if manifest["found"]:
        if manifest["court_ids_known"] < min_courts:
            message = (
                f"known distinct courts = {manifest['court_ids_known']} (< {min_courts}); "
                "add court_id metadata or verify manually"
            )
            (essential if strict_courts else warnings).append(message)
        if manifest["quality_buckets"] < 2:
            warnings.append("manifest shows <2 lighting/surface buckets; diversity is unproven")
        populated_brightness = {
            key: count for key, count in manifest["brightness_bins"].items() if count
        }
        if len(populated_brightness) < 2:
            warnings.append(
                "manifest shows only one brightness bin "
                f"({populated_brightness}); lighting diversity is unproven"
            )
        unknown_licenses = {
            license_value: count
            for license_value, count in manifest["licenses"].items()
            if license_value.strip().lower() in {"", "unknown"}
        }
        if unknown_licenses:
            warnings.append(f"unknown licences present: {unknown_licenses}")
    else:
        message = "dataset_manifest.json missing; court/licence/diversity metadata unverified"
        (essential if strict_courts else warnings).append(message)

    leakage = None
    if split is not None:
        if not (split / "images").is_dir():
            essential.append(f"split root has no images/: {split}")
        else:
            leakage = leakage_summary(root, split, max_hash_distance)
            if not leakage["ok"]:
                essential.append(
                    "split leakage: "
                    f"{len(leakage['frame_group_leaks'])} frame-group, "
                    f"{len(leakage['hash_leaks'])} near-duplicate, "
                    f"{len(leakage['duplicate_names'])} duplicate-name"
                )
            if leakage["per_split"].get("test", 0) < min_test_images:
                warnings.append(
                    f"test split has {leakage['per_split'].get('test', 0)} images "
                    f"(< {min_test_images}); evaluation will be weak"
                )
            if leakage["per_split"].get("test", 0) == 0:
                essential.append("test split is empty")

    return {
        "generated_at": _now(),
        "ok": not essential,
        "root": str(root.resolve()),
        "split": None if split is None else str(split.resolve()),
        "thresholds": {
            "min_images": min_images,
            "min_reviewed": min_reviewed,
            "min_class_instances": min_class_instances,
            "min_courts": min_courts,
            "max_invalid": max_invalid,
            "max_missing_labels": max_missing_labels,
            "strict_courts": strict_courts,
            "min_test_images": min_test_images,
        },
        "essential_failures": essential,
        "warnings": warnings,
        "counts": {
            "images": validation.get("images", 0),
            "polygons": validation.get("polygons", 0),
            "empty_labels": validation.get("empty_labels", 0),
            "errors": validation.get("errors", 0),
            "warnings": validation.get("warnings", 0),
            "reviewed": reviewed_count,
        },
        "class_instances": classes,
        "missing_classes": missing_classes,
        "review": {
            "reviewed_status_images": len(accepted),
            "total_status_entries": len(status_map),
            "provenance": review_provenance,
        },
        "manifest": manifest,
        "leakage": leakage,
        "validation": validation,
    }


def write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# Court-line dataset quality gate report",
        "",
        f"Generated: {report['generated_at']}",
        "",
        f"## Result: {'PASS' if report['ok'] else 'FAIL'}",
        "",
    ]
    if report["essential_failures"]:
        lines.extend(["### Essential failures", ""])
        lines.extend(f"* {item}" for item in report["essential_failures"])
        lines.append("")
    if report["warnings"]:
        lines.extend(["### Warnings", ""])
        lines.extend(f"* {item}" for item in report["warnings"])
        lines.append("")
    counts = report.get("counts", {})
    lines.extend(
        [
            "## Counts",
            "",
            "| metric | value |",
            "|--------|-------|",
        ]
    )
    for key, value in counts.items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Instances per class",
            "",
            "| class | instances |",
            "|-------|-----------|",
        ]
    )
    for name in COURT_LINE_CLASSES:
        lines.append(f"| {name} | {report.get('class_instances', {}).get(name, 0)} |")
    manifest = report.get("manifest", {})
    lines.extend(
        [
            "",
            "## Diversity and provenance",
            "",
            f"* Manifest found: {manifest.get('found')}",
            f"* Known court ids: {manifest.get('court_ids_known')} {manifest.get('court_ids', [])}",
            f"* Sources: {manifest.get('sources')}",
            f"* Licensed images: {manifest.get('licenses')}",
            f"* Lighting/surface buckets: {manifest.get('quality_buckets')}",
        ]
    )
    leakage = report.get("leakage")
    if leakage:
        lines.extend(
            [
                "",
                "## Split leakage",
                "",
                f"* Per split: {leakage['per_split']}",
                f"* Frame-group leaks: {len(leakage['frame_group_leaks'])}",
                f"* Near-duplicate leaks: {len(leakage['hash_leaks'])}",
                f"* Duplicate names: {len(leakage['duplicate_names'])}",
            ]
        )
    lines.extend(
        [
            "",
            "Training must not start while any essential gate fails. Warnings must",
            "be reviewed and recorded before promotion.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="raw dataset (images/ + labels/)")
    parser.add_argument("--split", default="", help="optional split root to check leakage")
    parser.add_argument("--manifest", default="", help="dataset_manifest.json override")
    parser.add_argument("--out", default="", help="report directory (default: --root)")
    parser.add_argument("--min-images", type=int, default=300)
    parser.add_argument("--min-reviewed", type=int, default=300)
    parser.add_argument("--min-class-instances", type=int, default=25)
    parser.add_argument("--min-courts", type=int, default=3)
    parser.add_argument("--max-invalid", type=int, default=0)
    parser.add_argument("--max-missing-labels", type=int, default=0)
    parser.add_argument("--min-test-images", type=int, default=20)
    parser.add_argument("--max-hash-distance", type=int, default=5)
    parser.add_argument(
        "--allow-unreviewed",
        action="store_true",
        help="permit labels whose review status is missing (not recommended)",
    )
    parser.add_argument(
        "--assume-reviewed",
        action="store_true",
        help="explicitly treat existing labels as human-reviewed (manual workflow)",
    )
    parser.add_argument(
        "--strict-courts",
        action="store_true",
        help="fail when court metadata is missing or fewer than --min-courts are known",
    )
    parser.add_argument("--json", action="store_true", help="print the report JSON")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not (root / "images").is_dir() and not (root / "train" / "images").is_dir():
        print(f"dataset images not found under {root}", file=sys.stderr)
        return 2
    report = evaluate_gates(
        root=root,
        split=Path(args.split) if args.split else None,
        manifest_path=Path(args.manifest) if args.manifest else None,
        min_images=args.min_images,
        min_reviewed=args.min_reviewed,
        min_class_instances=args.min_class_instances,
        min_courts=args.min_courts,
        max_invalid=args.max_invalid,
        max_missing_labels=args.max_missing_labels,
        allow_unreviewed=args.allow_unreviewed,
        assume_reviewed=args.assume_reviewed,
        strict_courts=args.strict_courts,
        min_test_images=args.min_test_images,
        max_hash_distance=args.max_hash_distance,
    )
    output = Path(args.out) if args.out else root
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "validation_gates.json", report)
    write_markdown(output / "validation_gates.md", report)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("PASS" if report["ok"] else "FAIL")
        for item in report["essential_failures"]:
            print(f"  FAIL: {item}")
        for item in report["warnings"]:
            print(f"  WARN: {item}")
        print(f"report: {output / 'validation_gates.json'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

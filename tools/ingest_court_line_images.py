"""Ingest downloaded or local images into the court-line annotation workspace.

The ingester never fabricates labels.  It verifies decodability, removes
corrupt/blurry/too-small images (quarantined, not deleted), removes exact and
near duplicates, records provenance for every kept image and writes
``dataset_manifest.json`` plus ``quality_report.json``.

Examples
--------
    python tools/ingest_court_line_images.py --downloads data/court_lines/downloads
    python tools/ingest_court_line_images.py \
        --source-dir recordings/court_a --license "CC BY 4.0" \
        --attribution "Recorded by project owner" --court-id court_a
    python tools/ingest_court_line_images.py --downloads data/court_lines/downloads \
        --check-court --reject-no-court
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from court_line_sources import (  # noqa: E402
    IMAGE_SUFFIXES,
    CourtPresence,
    classify_license,
    inspect_image,
    near_duplicate_groups,
    read_json,
    slug,
    utc_now,
    write_attribution_csv,
    write_json,
)

IGNORED_PARTS = {"_archive", "quarantine", "labels", "previews", "previews_review"}
ATTRIBUTION_FIELDS = [
    "image_path",
    "source_name",
    "source_url",
    "license",
    "attribution",
    "court_id",
]


def sidecar_for(image: Path) -> dict:
    candidates = [
        image.with_suffix(image.suffix + ".json"),
        image.with_suffix(".json"),
    ]
    for candidate in candidates:
        payload = read_json(candidate)
        if isinstance(payload, dict):
            return payload
    manifest = read_json(image.parent / "metadata.json")
    if isinstance(manifest, dict):
        entry = manifest.get(image.name) or manifest.get(str(image))
        if isinstance(entry, dict):
            return entry
    return {}


def iter_images(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    images: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative_parts = {part.lower() for part in path.relative_to(root).parts[:-1]}
        if relative_parts & IGNORED_PARTS:
            continue
        images.append(path)
    return images


def _quality_bin(info: dict) -> str:
    brightness = float(info.get("brightness") or 0.0)
    if brightness < 70:
        return "dark"
    if brightness > 185:
        return "bright"
    return "normal"


def _copy_quarantine(image: Path, quarantine_root: Path, reason: str) -> str:
    target_dir = quarantine_root / slug(reason, "unusable")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / image.name
    counter = 1
    while target.exists():
        target = target_dir / f"{image.stem}_{counter}{image.suffix}"
        counter += 1
    shutil.copy2(image, target)
    return str(target)


def ingest(
    *,
    source_specs: list[dict],
    raw_root: Path,
    downloads_root: Path,
    quarantine_root: Path,
    license_default: str = "",
    attribution_default: str = "",
    court_id_default: str = "",
    min_side: int = 480,
    min_sharpness: float = 15.0,
    max_hash_distance: int = 6,
    keep_near_duplicates: bool = False,
    allow_unknown_license: bool = False,
    allow_restricted: bool = False,
    check_court: bool = False,
    reject_no_court: bool = False,
) -> dict:
    candidates: list[dict] = []
    skipped_license: list[dict] = []
    seen_paths: set[str] = set()
    for spec in source_specs:
        root = Path(spec["root"])
        for image in iter_images(root):
            resolved = str(image.resolve())
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            sidecar = sidecar_for(image)
            license_value = str(sidecar.get("license") or spec.get("license") or license_default or "")
            license_status, license_reason = classify_license(license_value)
            if license_status != "free" and not allow_unknown_license and not (
                allow_restricted and license_status == "restricted"
            ):
                skipped_license.append(
                    {
                        "path": str(image),
                        "license": license_value,
                        "license_status": license_status,
                        "reason": license_reason,
                    }
                )
                continue
            info = inspect_image(image, min_side=min_side, min_sharpness=min_sharpness)
            record = {
                "original_path": str(image),
                "source_name": sidecar.get("source") or spec.get("name") or root.name,
                "source_id": sidecar.get("source_id") or spec.get("id") or "",
                "source_url": sidecar.get("source_url") or spec.get("url") or "",
                "download_url": sidecar.get("download_url") or "",
                "title": sidecar.get("title") or image.name,
                "author": sidecar.get("author") or attribution_default or "",
                "attribution": sidecar.get("author") or attribution_default or "",
                "license": license_value,
                "license_status": license_status,
                "license_reason": license_reason,
                "license_url": sidecar.get("license_url") or "",
                "court_id": sidecar.get("court_id") or court_id_default or "",
                "court_id_known": bool(sidecar.get("court_id") or court_id_default),
                "quality_bin": _quality_bin(info) if info.get("ok") else "unusable",
                **info,
            }
            if not info.get("ok"):
                record["status"] = "quarantined"
                record["reject_reason"] = "quality: " + "; ".join(info.get("issues") or [])
                record["quarantine_path"] = _copy_quarantine(image, quarantine_root, "quality")
                candidates.append(record)
                continue
            if check_court:
                try:
                    detector = CourtPresence()
                    import cv2
                    import numpy as np

                    buffer = np.fromfile(str(image), dtype=np.uint8)
                    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
                    found, score, corners = detector.check(frame)
                    record["court_detected"] = bool(found)
                    record["court_score"] = round(float(score), 4)
                    record["court_corners"] = (
                        None
                        if corners is None
                        else [[round(float(x), 1), round(float(y), 1)] for x, y in corners]
                    )
                except Exception as exc:  # noqa: BLE001
                    record["court_detected"] = None
                    record["court_check_error"] = f"{type(exc).__name__}: {exc}"
            if reject_no_court and record.get("court_detected") is False:
                record["status"] = "quarantined"
                record["reject_reason"] = "no court detected"
                record["quarantine_path"] = _copy_quarantine(image, quarantine_root, "no_court")
                candidates.append(record)
                continue
            record["status"] = "candidate"
            candidates.append(record)

    usable = [record for record in candidates if record.get("status") == "candidate"]
    # Exact duplicates: keep the first path deterministically.
    by_sha: dict[str, dict] = {}
    for record in usable:
        sha = record.get("sha256") or ""
        if not sha:
            continue
        current = by_sha.get(sha)
        if current is None:
            by_sha[sha] = record
        else:
            record["status"] = "duplicate_exact"
            record["reject_reason"] = "exact duplicate"
            record["duplicate_of"] = current["original_path"]

    remaining = [record for record in usable if record.get("status") == "candidate"]
    groups = near_duplicate_groups(
        [
            {
                "record": record,
                "dhash": record.get("dhash"),
            }
            for record in remaining
        ],
        max_hash_distance,
    )
    group_index = 0
    for group in groups:
        records = [item["record"] for item in group]
        records.sort(
            key=lambda record: (
                -float(record.get("sharpness") or 0.0),
                -(int(record.get("width") or 0) * int(record.get("height") or 0)),
                record.get("original_path", ""),
            )
        )
        keeper = records[0]
        keeper["near_duplicate_group"] = f"nd_{group_index:04d}"
        for duplicate in records[1:]:
            duplicate["near_duplicate_group"] = f"nd_{group_index:04d}"
            duplicate["duplicate_of"] = keeper["original_path"]
            if not keep_near_duplicates:
                duplicate["status"] = "duplicate_near"
                duplicate["reject_reason"] = "near duplicate"
        group_index += 1

    kept = [record for record in candidates if record.get("status") in {"candidate"}]
    raw_images = raw_root / "images"
    raw_images.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()
    for record in kept:
        source = Path(record["original_path"])
        source_slug = slug(record.get("source_name") or "source")
        stem = slug(source.stem, "image")
        name = f"{source_slug}__{stem}{source.suffix.lower()}"
        if not name.endswith(tuple(IMAGE_SUFFIXES)):
            name += ".jpg"
        counter = 1
        candidate_name = name
        while candidate_name.lower() in used_names:
            candidate_name = f"{source_slug}__{stem}_{counter}{source.suffix.lower()}"
            counter += 1
        used_names.add(candidate_name.lower())
        target = raw_images / candidate_name
        if not target.exists():
            shutil.copy2(source, target)
        record["raw_path"] = str(target)
        record["status"] = "ingested"
        record["ingested_at"] = utc_now()
        record["review_status"] = None
        record["label_status"] = "unlabelled"
        record["split"] = None

    # Merge with an existing manifest so a re-run does not discard earlier work.
    # Only images that were actually ingested are dataset entries; duplicates and
    # quarantined files are listed separately for traceability, never counted.
    manifest_path = raw_root / "dataset_manifest.json"
    existing = read_json(manifest_path) or {}
    existing_entries = {
        entry.get("raw_path"): entry
        for entry in existing.get("images", [])
        if isinstance(entry, dict) and entry.get("raw_path")
    }
    for record in kept:
        key = record.get("raw_path")
        previous = existing_entries.get(key)
        if previous:
            for field in ("court_id", "court_id_known", "review_status", "label_status", "split"):
                if previous.get(field) not in (None, ""):
                    record[field] = previous[field]
        existing_entries[key] = record
    rejected = [
        {
            "original_path": record.get("original_path"),
            "status": record.get("status"),
            "reason": record.get("reject_reason") or record.get("license_reason"),
            "duplicate_of": record.get("duplicate_of"),
            "quarantine_path": record.get("quarantine_path"),
            "sha256": record.get("sha256"),
        }
        for record in candidates
        if record.get("status") != "ingested"
    ]
    manifest = {
        "generated_at": utc_now(),
        "raw_root": str(raw_root.resolve()),
        "policy": {
            "unknown_license_accepted": allow_unknown_license,
            "restricted_accepted": allow_restricted,
            "near_duplicates_kept": keep_near_duplicates,
        },
        "images": sorted(
            existing_entries.values(),
            key=lambda entry: entry.get("raw_path") or "",
        ),
        "rejected": sorted(
            rejected, key=lambda entry: (entry.get("status") or "", entry.get("original_path") or "")
        ),
    }
    write_json(manifest_path, manifest)

    attribution_rows = [
        {
            "image_path": record.get("raw_path") or record.get("original_path"),
            "source_name": record.get("source_name"),
            "source_url": record.get("source_url"),
            "license": record.get("license"),
            "attribution": record.get("attribution"),
            "court_id": record.get("court_id"),
        }
        for record in kept
    ]
    write_attribution_csv(raw_root / "attribution.csv", attribution_rows, ATTRIBUTION_FIELDS)

    status_counts = Counter(record.get("status") for record in candidates)
    source_counts = Counter(record.get("source_name") for record in kept)
    license_counts = Counter(record.get("license") for record in kept)
    qualities = [float(record.get("sharpness") or 0.0) for record in kept]
    qualities.sort()

    def percentile(values: list[float], fraction: float) -> Optional[float]:
        if not values:
            return None
        index = min(len(values) - 1, max(0, int(round(fraction * (len(values) - 1)))))
        return round(values[index], 2)

    report = {
        "generated_at": utc_now(),
        "raw_root": str(raw_root.resolve()),
        "sources": source_specs,
        "counts": dict(status_counts),
        "ingested": len(kept),
        "quarantined": status_counts.get("quarantined", 0),
        "exact_duplicates": status_counts.get("duplicate_exact", 0),
        "near_duplicates": status_counts.get("duplicate_near", 0),
        "license_skipped": len(skipped_license),
        "license_skipped_examples": skipped_license[:10],
        "by_source": dict(source_counts),
        "by_license": dict(license_counts),
        "quality": {
            "sharpness_p10": percentile(qualities, 0.10),
            "sharpness_p50": percentile(qualities, 0.50),
            "sharpness_p90": percentile(qualities, 0.90),
            "brightness_bins": dict(Counter(record.get("quality_bin") for record in kept)),
            "white_fraction_p50": percentile(
                sorted(float(record.get("white_fraction") or 0.0) for record in kept), 0.50
            ),
        },
        "court_check": {
            "enabled": check_court,
            "detected": sum(1 for record in kept if record.get("court_detected")),
            "not_detected": sum(1 for record in kept if record.get("court_detected") is False),
            "unknown": sum(1 for record in kept if record.get("court_detected") is None),
        },
        "note": (
            "Ingested images are unlabelled. Whole-court masks are not five-class "
            "line annotations. Review gate: use tools/court_line_review_web.py."
        ),
    }
    write_json(raw_root / "quality_report.json", report)
    write_quality_markdown(raw_root / "quality_report.md", report)
    return report


def write_quality_markdown(path: Path, report: dict) -> None:
    lines = [
        "# Court-line image ingestion report",
        "",
        f"Generated: {report['generated_at']}",
        "",
        f"Ingested: **{report['ingested']}** images",
        "",
        "| status | count |",
        "|--------|-------|",
    ]
    for status, count in sorted(report["counts"].items()):
        lines.append(f"| {status} | {count} |")
    lines.extend(
        [
            "",
            f"* Exact duplicates: {report['exact_duplicates']}",
            f"* Near duplicates: {report['near_duplicates']}",
            f"* Skipped for licence: {report['license_skipped']}",
            f"* Quarantined as unusable: {report['quarantined']}",
            "",
            "## Sources",
            "",
            "| source | images |",
            "|--------|--------|",
        ]
    )
    for source, count in sorted(report["by_source"].items()):
        lines.append(f"| {source} | {count} |")
    lines.extend(
        [
            "",
            "## Licences",
            "",
            "| licence | images |",
            "|---------|--------|",
        ]
    )
    for license_value, count in sorted(report["by_license"].items()):
        lines.append(f"| {license_value or 'unknown'} | {count} |")
    lines.extend(
        [
            "",
            "## Quality",
            "",
            f"* Sharpness p10/p50/p90: {report['quality']['sharpness_p10']} / "
            f"{report['quality']['sharpness_p50']} / {report['quality']['sharpness_p90']}",
            f"* Brightness bins: {report['quality']['brightness_bins']}",
            f"* Court check: {report['court_check']}",
            "",
            report["note"],
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", default="data/court_lines/downloads")
    parser.add_argument("--raw", default="data/court_lines/raw")
    parser.add_argument("--quarantine", default="data/court_lines/quarantine")
    parser.add_argument("--source-dir", action="append", default=[], help="local image folder")
    parser.add_argument(
        "--license", default="", help="licence for --source-dir images (required unless sidecars exist)"
    )
    parser.add_argument("--attribution", default="", help="attribution for --source-dir images")
    parser.add_argument("--court-id", default="", help="court/venue id for --source-dir images")
    parser.add_argument("--min-side", type=int, default=480)
    parser.add_argument("--min-sharpness", type=float, default=15.0)
    parser.add_argument("--max-hash-distance", type=int, default=6)
    parser.add_argument("--keep-near-duplicates", action="store_true")
    parser.add_argument("--allow-unknown-license", action="store_true")
    parser.add_argument("--allow-restricted", action="store_true")
    parser.add_argument("--check-court", action="store_true")
    parser.add_argument("--reject-no-court", action="store_true")
    parser.add_argument("--report", default="", help="optional report path override")
    args = parser.parse_args(argv)

    source_specs: list[dict] = []
    downloads = Path(args.downloads)
    if downloads.is_dir():
        for child in sorted(path for path in downloads.iterdir() if path.is_dir()):
            if child.name in {"_archive"}:
                continue
            source_meta = read_json(child / "source.json") or {}
            source_specs.append(
                {
                    "name": source_meta.get("provider") or child.name,
                    "id": source_meta.get("id") or child.name,
                    "url": source_meta.get("url") or "",
                    "root": str(child),
                    "license": source_meta.get("license") or "",
                }
            )
    for folder in args.source_dir:
        source_specs.append(
            {
                "name": Path(folder).name or "local",
                "id": slug(Path(folder).name or "local"),
                "url": "",
                "root": folder,
                "license": args.license,
            }
        )
    if not source_specs:
        print("no source directories found; pass --downloads or --source-dir", file=sys.stderr)
        return 2
    if any(spec.get("root") == folder for spec in source_specs for folder in args.source_dir):
        if not args.license and not any(sidecar_for(image) for folder in args.source_dir for image in iter_images(Path(folder))):
            print(
                "local images need an explicit --license (or per-image sidecar metadata)",
                file=sys.stderr,
            )
            return 2

    report = ingest(
        source_specs=source_specs,
        raw_root=Path(args.raw),
        downloads_root=downloads,
        quarantine_root=Path(args.quarantine),
        license_default=args.license,
        attribution_default=args.attribution,
        court_id_default=args.court_id,
        min_side=args.min_side,
        min_sharpness=args.min_sharpness,
        max_hash_distance=args.max_hash_distance,
        keep_near_duplicates=args.keep_near_duplicates,
        allow_unknown_license=args.allow_unknown_license,
        allow_restricted=args.allow_restricted,
        check_court=args.check_court,
        reject_no_court=args.reject_no_court,
    )
    if args.report:
        write_json(Path(args.report), report)
    print(
        f"ingested {report['ingested']} images; quarantined {report['quarantined']}; "
        f"exact dupes {report['exact_duplicates']}; near dupes {report['near_duplicates']}; "
        f"licence-skipped {report['license_skipped']}"
    )
    print(f"manifest: {Path(args.raw) / 'dataset_manifest.json'}")
    print(f"quality:  {Path(args.raw) / 'quality_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

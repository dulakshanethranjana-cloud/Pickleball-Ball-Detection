"""Download free-licensed pickleball images listed in the source catalogue.

Only sources whose recorded licence is free are downloaded automatically.  Every
image gets a sidecar JSON with provenance, licence and attribution.  Unknown or
restricted licences are skipped unless the operator explicitly passes
``--allow-restricted`` (for sources they have written permission to use).

Keys are read from environment variables only and are never written to disk:
``ROBOFLOW_API_KEY``, ``HF_TOKEN``, ``GITHUB_TOKEN``.

Examples
--------
    python tools/discover_court_line_datasets.py
    python tools/download_court_line_sources.py --all-free --max-images 150
    python tools/download_court_line_sources.py --source wikimedia-pickleball-courts
    ROBOFLOW_API_KEY=... python tools/download_court_line_sources.py \
        --source roboflow-pickleball-court-line-dvjn8 --max-images 100
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tempfile
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from court_line_sources import (  # noqa: E402
    IMAGE_SUFFIXES,
    classify_license,
    download_file,
    http_json,
    http_request,
    read_json,
    require_env,
    sha256_file,
    slug,
    strip_html,
    utc_now,
    write_attribution_csv,
    write_json,
)

ATTRIBUTION_FIELDS = [
    "file",
    "source",
    "title",
    "author",
    "license",
    "license_url",
    "source_url",
    "downloaded_at",
]


def _sidecar_path(image: Path) -> Path:
    return image.with_suffix(image.suffix + ".json")


def _is_per_file_licensed(entry: dict) -> bool:
    """True when the source is auto-downloadable because each file is checked.

    Wikimedia Commons is catalogued as "mixed (per-file)"; the downloader reads
    every file's own licence metadata and skips anything non-free.  Treating the
    whole category as unknown would discard thousands of legitimately free
    images, so this is an explicit, narrow exception.
    """

    if entry.get("provider") != "wikimedia":
        return False
    provenance = entry.get("provenance") or {}
    return bool(provenance.get("free_files")) and bool(provenance.get("query"))


def _licence_allows_download(entry: dict, allow_restricted: bool) -> bool:
    if entry.get("license_status") == "free":
        return True
    if _is_per_file_licensed(entry):
        return True
    return allow_restricted


def _write_sidecar(image: Path, payload: dict) -> None:
    write_json(_sidecar_path(image), payload)


def _download_wikimedia(
    entry: dict, out_dir: Path, max_images: int, allow_restricted: bool
) -> dict:
    provenance = entry.get("provenance") or {}
    query = dict(provenance.get("query") or {})
    if not query:
        return {"downloaded": 0, "skipped": 0, "errors": ["catalogue entry has no Commons query"]}
    query.update(
        {
            "action": "query",
            "format": "json",
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|size",
            "iiurlwidth": "1600",
        }
    )
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0
    errors: list[str] = []
    rows: list[dict] = []
    seen: set[str] = set()
    continuation: dict[str, str] = {}
    while downloaded < max_images:
        request_query = dict(query)
        request_query.update(continuation)
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(request_query)
        try:
            payload = http_json(url, timeout=60)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Commons query failed: {type(exc).__name__}: {exc}")
            break
        pages = list((payload.get("query") or {}).get("pages", {}).values())
        if not pages:
            break
        for page in pages:
            if downloaded >= max_images:
                break
            title = str(page.get("title") or "file")
            key = title.lower()
            if key in seen:
                continue
            seen.add(key)
            info = (page.get("imageinfo") or [{}])[0]
            metadata = info.get("extmetadata") or {}
            license_value = (
                metadata.get("LicenseShortName", {}).get("value")
                or metadata.get("License", {}).get("value")
                or ""
            )
            license_status, license_reason = classify_license(license_value)
            if license_status != "free" and not allow_restricted:
                skipped += 1
                continue
            original_url = str(info.get("url") or "")
            image_url = str(info.get("thumburl") or info.get("url") or "")
            if not image_url:
                skipped += 1
                continue
            suffix = Path(urllib.parse.urlparse(image_url).path).suffix.lower()
            if suffix not in IMAGE_SUFFIXES:
                suffix = ".jpg"
            stem = slug(title.removeprefix("File:").rsplit(".", 1)[0], "commons")
            target = images_dir / f"{stem}{suffix}"
            counter = 1
            while target.exists() and target.with_suffix(target.suffix + ".json").exists():
                if target.with_suffix(target.suffix + ".json").exists():
                    break
                target = images_dir / f"{stem}_{counter}{suffix}"
                counter += 1
            try:
                record = download_file(image_url, target, timeout=240)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{title}: {type(exc).__name__}: {exc}")
                continue
            author = strip_html(
                metadata.get("Artist", {}).get("value")
                or metadata.get("Credit", {}).get("value")
                or "unknown"
            )
            license_url = strip_html(metadata.get("LicenseUrl", {}).get("value") or "")
            sidecar = {
                "source": "wikimedia",
                "source_id": entry["id"],
                "title": title,
                "author": author,
                "credit": strip_html(metadata.get("Credit", {}).get("value") or ""),
                "license": strip_html(license_value),
                "license_status": license_status,
                "license_reason": license_reason,
                "license_url": license_url,
                "source_url": info.get("descriptionurl") or entry.get("url", ""),
                "original_url": original_url,
                "download_url": image_url,
                "width": info.get("width"),
                "height": info.get("height"),
                "sha256": record["sha256"],
                "bytes": record["bytes"],
                "downloaded_at": utc_now(),
                "query": provenance.get("query"),
                "notes": "Real court photograph; five-class line labels still required.",
            }
            _write_sidecar(target, sidecar)
            rows.append(
                {
                    "file": target.name,
                    "source": "wikimedia",
                    "title": title,
                    "author": author,
                    "license": sidecar["license"],
                    "license_url": license_url,
                    "source_url": sidecar["source_url"],
                    "downloaded_at": sidecar["downloaded_at"],
                }
            )
            downloaded += 1
        continuation = {
            key: str(value)
            for key, value in payload.get("continue", {}).items()
            if key in {"gcmcontinue", "gsroffset", "continue"}
        }
        if not continuation:
            break
    write_attribution_csv(out_dir / "attribution.csv", rows, ATTRIBUTION_FIELDS)
    return {"downloaded": downloaded, "skipped": skipped, "errors": errors}


def _download_huggingface(
    entry: dict, out_dir: Path, max_images: int, allow_restricted: bool
) -> dict:
    dataset_id = entry["title"]
    token = require_env("HF_TOKEN") or require_env("HUGGINGFACE_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        tree = http_json(
            "https://huggingface.co/api/datasets/"
            f"{urllib.parse.quote(dataset_id)}/tree/main?recursive=true&expand=false",
            headers=headers,
            timeout=45,
        )
    except Exception as exc:  # noqa: BLE001
        return {"downloaded": 0, "skipped": 0, "errors": [f"tree listing failed: {exc}"]}
    image_paths = [
        item.get("path", "")
        for item in tree
        if item.get("type") == "file"
        and Path(item.get("path", "")).suffix.lower() in IMAGE_SUFFIXES
    ]
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    errors: list[str] = []
    rows: list[dict] = []
    for relative in image_paths[:max_images]:
        url = (
            f"https://huggingface.co/datasets/{dataset_id}/resolve/main/"
            + urllib.parse.quote(relative)
        )
        target = images_dir / slug(relative.replace("/", "__"), "image" + Path(relative).suffix)
        try:
            record = download_file(url, target, headers=headers, timeout=240)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{relative}: {type(exc).__name__}: {exc}")
            continue
        sidecar = {
            "source": "huggingface",
            "source_id": entry["id"],
            "title": relative,
            "author": dataset_id,
            "license": entry.get("license") or "unknown",
            "license_status": entry.get("license_status") or "unknown",
            "license_reason": entry.get("license_reason") or "",
            "license_url": entry.get("url"),
            "source_url": entry.get("url"),
            "original_path": relative,
            "sha256": record["sha256"],
            "bytes": record["bytes"],
            "downloaded_at": utc_now(),
            "notes": entry.get("notes", ""),
        }
        _write_sidecar(target, sidecar)
        rows.append(
            {
                "file": target.name,
                "source": "huggingface",
                "title": relative,
                "author": dataset_id,
                "license": sidecar["license"],
                "license_url": entry.get("url"),
                "source_url": entry.get("url"),
                "downloaded_at": sidecar["downloaded_at"],
            }
        )
        downloaded += 1
    write_attribution_csv(out_dir / "attribution.csv", rows, ATTRIBUTION_FIELDS)
    return {"downloaded": downloaded, "skipped": 0, "errors": errors}


def _roboflow_latest_version(workspace: str, project: str, key: str) -> Optional[int]:
    try:
        payload = http_json(
            "https://api.roboflow.com/"
            + f"{urllib.parse.quote(workspace)}/{urllib.parse.quote(project)}"
            + "?"
            + urllib.parse.urlencode({"api_key": key}),
            timeout=45,
        )
        versions = payload.get("versions") or payload.get("project", {}).get("versions") or []
        numeric = []
        for version in versions:
            value = version.get("version") if isinstance(version, dict) else version
            try:
                numeric.append(int(value))
            except (TypeError, ValueError):
                continue
        return max(numeric) if numeric else None
    except Exception:  # noqa: BLE001 - fall back to trying version 1..N
        return None


def _download_roboflow(
    entry: dict, out_dir: Path, max_images: int, allow_restricted: bool
) -> dict:
    key = require_env("ROBOFLOW_API_KEY")
    if not key:
        return {
            "downloaded": 0,
            "skipped": 0,
            "errors": ["ROBOFLOW_API_KEY is not set; cannot download this source"],
        }
    workspace = entry.get("workspace") or ""
    project = entry.get("project") or ""
    if not workspace or not project:
        return {"downloaded": 0, "skipped": 0, "errors": ["entry lacks workspace/project"]}
    version = _roboflow_latest_version(workspace, project, key)
    versions = [version] if version else [1, 2, 3]
    formats = ["coco-seg", "yolov8", "yolov5pytorch"]
    archive: Optional[Path] = None
    errors: list[str] = []
    work = out_dir / "_archive"
    work.mkdir(parents=True, exist_ok=True)
    for candidate in versions:
        if candidate is None:
            continue
        for export_format in formats:
            url = (
                "https://api.roboflow.com/"
                + f"{urllib.parse.quote(workspace)}/{urllib.parse.quote(project)}/{candidate}/"
                + export_format
                + "?"
                + urllib.parse.urlencode({"api_key": key})
            )
            target = work / f"{slug(project, 'project')}_v{candidate}_{export_format}.zip"
            try:
                download_file(url, target, timeout=300, resume=False)
                archive = target
                break
            except Exception as exc:  # noqa: BLE001
                errors.append(f"v{candidate} {export_format}: {type(exc).__name__}")
        if archive:
            break
    if archive is None:
        return {"downloaded": 0, "skipped": 0, "errors": errors[-6:] or ["no export format worked"]}
    extract_dir = out_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as zip_file:
            for member in zip_file.infolist():
                name = member.filename
                if member.is_dir():
                    continue
                if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                relative = Path(*[part for part in Path(name).parts if part not in {"..", "."}])
                target = extract_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(member) as source, target.open("wb") as handle:
                    shutil.copyfileobj(source, handle, length=1 << 20)
    except Exception as exc:  # noqa: BLE001
        return {"downloaded": 0, "skipped": 0, "errors": [f"zip extraction failed: {exc}"]}
    downloaded = 0
    rows: list[dict] = []
    for image in sorted(extract_dir.rglob("*")):
        if downloaded >= max_images:
            break
        if image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
            continue
        sidecar = {
            "source": "roboflow",
            "source_id": entry["id"],
            "title": image.name,
            "author": workspace,
            "license": entry.get("license") or "unknown",
            "license_status": entry.get("license_status") or "unknown",
            "license_reason": entry.get("license_reason") or "",
            "license_url": entry.get("url"),
            "source_url": entry.get("url"),
            "original_path": str(image.relative_to(extract_dir)).replace("\\", "/"),
            "sha256": sha256_file(image),
            "bytes": int(image.stat().st_size),
            "downloaded_at": utc_now(),
            "notes": (
                "Roboflow export. Whole-court masks are not five-class line labels. "
                "Check the project licence and attribution requirements."
            ),
        }
        _write_sidecar(image, sidecar)
        rows.append(
            {
                "file": sidecar["original_path"],
                "source": "roboflow",
                "title": image.name,
                "author": workspace,
                "license": sidecar["license"],
                "license_url": entry.get("url"),
                "source_url": entry.get("url"),
                "downloaded_at": sidecar["downloaded_at"],
            }
        )
        downloaded += 1
    write_attribution_csv(out_dir / "attribution.csv", rows, ATTRIBUTION_FIELDS)
    return {"downloaded": downloaded, "skipped": 0, "errors": errors[-6:]}


def _download_github(
    entry: dict, out_dir: Path, max_images: int, allow_restricted: bool
) -> dict:
    url = entry.get("url") or ""
    parts = [part for part in urllib.parse.urlparse(url).path.split("/") if part]
    if len(parts) < 2:
        return {"downloaded": 0, "skipped": 0, "errors": ["cannot parse GitHub repository"]}
    owner, repo = parts[0], parts[1]
    headers: dict[str, str] = {}
    token = require_env("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    branch = (entry.get("provenance") or {}).get("default_branch") or "main"
    archive_url = f"https://github.com/{owner}/{repo}/archive/refs/heads/{branch}.zip"
    target = out_dir / "_archive" / f"{slug(owner + '_' + repo)}.zip"
    try:
        download_file(archive_url, target, headers=headers, timeout=300, resume=False)
    except Exception as exc:  # noqa: BLE001
        return {"downloaded": 0, "skipped": 0, "errors": [f"archive download failed: {exc}"]}
    extract_dir = out_dir / "extracted"
    downloaded = 0
    rows: list[dict] = []
    try:
        with zipfile.ZipFile(target) as zip_file:
            for member in zip_file.infolist():
                if member.is_dir() or downloaded >= max_images:
                    continue
                if Path(member.filename).suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                relative = Path(*[p for p in Path(member.filename).parts[1:] if p not in {"..", "."}])
                destination = extract_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(member) as source, destination.open("wb") as handle:
                    shutil.copyfileobj(source, handle, length=1 << 20)
                sidecar = {
                    "source": "github",
                    "source_id": entry["id"],
                    "title": destination.name,
                    "author": f"{owner}/{repo}",
                    "license": entry.get("license") or "unknown",
                    "license_status": entry.get("license_status") or "unknown",
                    "license_reason": entry.get("license_reason") or "",
                    "license_url": entry.get("url"),
                    "source_url": entry.get("url"),
                    "original_path": str(relative).replace("\\", "/"),
                    "sha256": sha256_file(destination),
                    "downloaded_at": utc_now(),
                    "notes": entry.get("notes", ""),
                }
                _write_sidecar(destination, sidecar)
                rows.append(
                    {
                        "file": sidecar["original_path"],
                        "source": "github",
                        "title": destination.name,
                        "author": sidecar["author"],
                        "license": sidecar["license"],
                        "license_url": entry.get("url"),
                        "source_url": entry.get("url"),
                        "downloaded_at": sidecar["downloaded_at"],
                    }
                )
                downloaded += 1
    except Exception as exc:  # noqa: BLE001
        return {"downloaded": downloaded, "skipped": 0, "errors": [f"zip extraction failed: {exc}"]}
    write_attribution_csv(out_dir / "attribution.csv", rows, ATTRIBUTION_FIELDS)
    return {"downloaded": downloaded, "skipped": 0, "errors": []}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", default="data/court_lines/catalog/dataset_sources.json"
    )
    parser.add_argument(
        "--out", default="data/court_lines/downloads", help="download root directory"
    )
    parser.add_argument("--source", action="append", default=[], help="source id (repeatable)")
    parser.add_argument("--all-free", action="store_true", help="download every free public source")
    parser.add_argument("--max-images", type=int, default=200, help="per source")
    parser.add_argument(
        "--allow-restricted",
        action="store_true",
        help="download restricted entries too (only with explicit written permission)",
    )
    parser.add_argument("--list", action="store_true", help="list catalogue entries and exit")
    args = parser.parse_args(argv)

    catalog = read_json(Path(args.catalog))
    if not catalog:
        print(
            f"catalogue not found: {args.catalog}\n"
            "Run tools/discover_court_line_datasets.py first.",
            file=sys.stderr,
        )
        return 2
    entries = catalog.get("entries", [])
    if args.list:
        for entry in entries:
            print(
                f"{entry['id']:<55} {entry['provider']:<12} "
                f"{entry['license_status']:<10} {entry.get('image_count') or '?'}"
            )
        return 0
    if args.source:
        selected = [entry for entry in entries if entry["id"] in set(args.source)]
        missing = set(args.source) - {entry["id"] for entry in selected}
        if missing:
            print(f"unknown source id(s): {', '.join(sorted(missing))}", file=sys.stderr)
    elif args.all_free:
        selected = [
            entry
            for entry in entries
            if _licence_allows_download(entry, False)
            and entry["provider"] in {"wikimedia", "huggingface", "github"}
        ]
    else:
        parser.error("pass --source ID, --all-free, or --list")

    output_root = Path(args.out)
    report = {"started_at": utc_now(), "catalog": str(Path(args.catalog).resolve()), "sources": []}
    for entry in selected:
        if not _licence_allows_download(entry, args.allow_restricted):
            report["sources"].append(
                {
                    "id": entry["id"],
                    "status": "skipped_license",
                    "license_status": entry["license_status"],
                    "reason": entry.get("license_reason", ""),
                }
            )
            print(f"skip {entry['id']}: licence {entry['license_status']}")
            continue
        if entry["provider"] == "wikimedia" and not entry.get("provenance", {}).get("query"):
            report["sources"].append(
                {"id": entry["id"], "status": "skipped", "reason": "no downloader query"}
            )
            continue
        destination = output_root / slug(entry["id"])
        destination.mkdir(parents=True, exist_ok=True)
        write_json(destination / "source.json", entry)
        print(f"downloading {entry['id']} -> {destination}")
        try:
            if entry["provider"] == "wikimedia":
                result = _download_wikimedia(
                    entry, destination, args.max_images, args.allow_restricted
                )
            elif entry["provider"] == "huggingface":
                result = _download_huggingface(
                    entry, destination, args.max_images, args.allow_restricted
                )
            elif entry["provider"] == "roboflow":
                result = _download_roboflow(
                    entry, destination, args.max_images, args.allow_restricted
                )
            elif entry["provider"] == "github":
                result = _download_github(
                    entry, destination, args.max_images, args.allow_restricted
                )
            else:
                result = {"downloaded": 0, "skipped": 0, "errors": ["unsupported provider"]}
        except Exception as exc:  # noqa: BLE001
            result = {"downloaded": 0, "skipped": 0, "errors": [f"{type(exc).__name__}: {exc}"]}
        result.update(
            {
                "id": entry["id"],
                "provider": entry["provider"],
                "status": "ok" if result.get("downloaded") else "no_files",
                "finished_at": utc_now(),
            }
        )
        write_json(destination / "download_report.json", result)
        report["sources"].append(result)
        print(
            f"  {result.get('downloaded', 0)} downloaded, "
            f"{result.get('skipped', 0)} skipped, {len(result.get('errors', []))} errors"
        )
        for error in result.get("errors", [])[:3]:
            print(f"  ! {error}")

    report["finished_at"] = utc_now()
    report["total_downloaded"] = sum(
        int(source.get("downloaded") or 0) for source in report["sources"]
    )
    write_json(output_root / "download_report.json", report)
    print(f"total downloaded: {report['total_downloaded']}")
    print(f"report: {output_root / 'download_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

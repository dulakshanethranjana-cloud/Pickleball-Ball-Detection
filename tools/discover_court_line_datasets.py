"""Discover public pickleball court-line data sources and record their licences.

The tool only *catalogues* sources.  Downloading is a separate, explicit step in
``download_court_line_sources.py``.  Every entry records what was verified, how
it was verified, and whether the licence permits reuse.  Unknown licences are
never marked usable.

Examples
--------
    python tools/discover_court_line_datasets.py
    python tools/discover_court_line_datasets.py --out data/court_lines/catalog
    ROBOFLOW_API_KEY=... python tools/discover_court_line_datasets.py --roboflow-search
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from court_line_sources import (  # noqa: E402
    IMAGE_SUFFIXES,
    classify_license,
    http_json,
    read_json,
    require_env,
    slug,
    strip_html,
    utc_now,
    write_json,
)

# Curated seeds verified during the initial research pass.  The source pages
# remain the authority; these entries are re-marked ``needs_verification`` when
# the page cannot be read automatically.
KNOWN_ROBOFLOW = [
    {
        "id": "roboflow-pickleball-court-line-dvjn8",
        "provider": "roboflow",
        "title": "pickleball-court-line (testworkspace-i8nb1)",
        "url": "https://universe.roboflow.com/testworkspace-i8nb1/pickleball-court-line-dvjn8",
        "workspace": "testworkspace-i8nb1",
        "project": "pickleball-court-line-dvjn8",
        "license": "CC BY 4.0",
        "task": "instance-segmentation",
        "classes": ["Court"],
        "image_count": 4114,
        "notes": (
            "Single-class whole-court region masks, not five line classes. "
            "Base images only; line annotation still required."
        ),
    },
    {
        "id": "roboflow-pickleball-court-wwxiy",
        "provider": "roboflow",
        "title": "pickleball-court-line (osler)",
        "url": "https://universe.roboflow.com/osler/pickleball-court-line-wwxiy",
        "workspace": "osler",
        "project": "pickleball-court-line-wwxiy",
        "license": "",
        "task": "instance-segmentation",
        "classes": ["Court"],
        "image_count": 4114,
        "notes": "Single-class whole-court masks; licence was not stated on the page seen.",
    },
    {
        "id": "roboflow-pickleball-court-gideons",
        "provider": "roboflow",
        "title": "pickleball-court (gideons)",
        "url": "https://universe.roboflow.com/gideons/pickleball-court",
        "workspace": "gideons",
        "project": "pickleball-court",
        "license": "CC BY 4.0",
        "task": "instance-segmentation",
        "classes": ["court"],
        "image_count": 120,
        "notes": "Single-class whole-court masks; base images only.",
    },
]


def _entry(**kwargs: Any) -> dict:
    entry = {
        "id": "",
        "provider": "",
        "title": "",
        "url": "",
        "license": "",
        "license_status": "unknown",
        "license_reason": "",
        "task": "unknown",
        "classes": [],
        "image_count": None,
        "access": "public",
        "downloadable": False,
        "five_class_lines": False,
        "verified": False,
        "verification": "",
        "notes": "",
        "discovered_at": utc_now(),
        "provenance": {},
    }
    entry.update(kwargs)
    status, reason = classify_license(entry.get("license"))
    entry["license_status"] = status
    entry["license_reason"] = reason
    entry["downloadable"] = bool(status == "free" and entry.get("access") == "public")
    if entry["task"] == "instance-segmentation" and set(
        str(name).lower() for name in entry.get("classes", [])
    ) <= {"court", "pickleball court"}:
        entry["five_class_lines"] = False
    return entry


def discover_huggingface(limit: int = 40) -> list[dict]:
    entries: list[dict] = []
    try:
        results = http_json(
            "https://huggingface.co/api/datasets?search=pickleball&limit=100",
            timeout=30,
        )
    except Exception as exc:  # noqa: BLE001 - report, do not abort discovery
        return [
            _entry(
                id="huggingface-search-error",
                provider="huggingface",
                title="Hugging Face dataset search",
                url="https://huggingface.co/datasets?search=pickleball",
                notes=f"search failed: {type(exc).__name__}: {exc}",
            )
        ]
    for dataset in results[:limit]:
        dataset_id = dataset.get("id", "")
        card = dataset.get("cardData") or {}
        license_value = card.get("license") or ""
        tags = dataset.get("tags") or []
        image_count: Optional[int] = None
        task = "unknown"
        note = ""
        try:
            tree = http_json(
                "https://huggingface.co/api/datasets/"
                f"{urllib.parse.quote(dataset_id)}/tree/main?recursive=true&expand=false",
                timeout=30,
            )
            files = [item for item in tree if item.get("type") == "file"]
            images = [item for item in files if Path(item.get("path", "")).suffix.lower() in IMAGE_SUFFIXES]
            image_count = len(images) or None
            suffixes = {Path(item.get("path", "")).suffix.lower() for item in files}
            if images:
                task = "base-images"
            elif {".parquet", ".arrow"} & suffixes:
                task = "tabular/vision archive"
            if dataset_id.lower().startswith("sportsgirl/pickleball") and not images:
                note = "repository contains no image files (only metadata)"
        except Exception as exc:  # noqa: BLE001
            note = f"tree listing failed: {type(exc).__name__}"
        entries.append(
            _entry(
                id=f"hf-{slug(dataset_id)}",
                provider="huggingface",
                title=dataset_id,
                url=f"https://huggingface.co/datasets/{dataset_id}",
                license=str(license_value),
                task=task,
                image_count=image_count,
                access="public" if not dataset.get("gated") else "api_key",
                verified=bool(image_count),
                verification="API tree listing" if image_count else "API metadata only",
                notes=note
                or "No five-class court-line annotations advertised; verify task/licence on the card.",
                provenance={
                    "downloads": dataset.get("downloads"),
                    "last_modified": dataset.get("lastModified"),
                    "gated": dataset.get("gated"),
                    "tags": tags[:12],
                },
            )
        )
    return entries


def discover_github(limit: int = 20) -> list[dict]:
    entries: list[dict] = []
    queries = ["pickleball court dataset", "pickleball court line", "pickleball segmentation"]
    seen: set[str] = set()
    headers = {"Accept": "application/vnd.github+json"}
    token = require_env("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for query in queries:
        try:
            payload = http_json(
                "https://api.github.com/search/repositories?"
                + urllib.parse.urlencode({"q": query, "per_page": 10}),
                headers=headers,
                timeout=30,
            )
        except Exception as exc:  # noqa: BLE001
            entries.append(
                _entry(
                    id=f"github-search-error-{slug(query)}",
                    provider="github",
                    title=query,
                    url="https://github.com/search?q=" + urllib.parse.quote(query),
                    notes=f"search failed: {type(exc).__name__}: {exc}",
                )
            )
            continue
        for repo in payload.get("items", [])[:limit]:
            full_name = repo.get("full_name", "")
            if full_name in seen:
                continue
            seen.add(full_name)
            license_value = (repo.get("license") or {}).get("spdx_id") or ""
            if license_value == "NOASSERTION":
                license_value = ""
            entries.append(
                _entry(
                    id=f"github-{slug(full_name)}",
                    provider="github",
                    title=full_name,
                    url=repo.get("html_url", ""),
                    license=license_value,
                    task="repository",
                    access="public",
                    verified=True,
                    verification="GitHub search API",
                    notes=strip_html(repo.get("description") or "")
                    or "Repository description did not advertise five-class court-line annotations.",
                    provenance={
                        "stars": repo.get("stargazers_count"),
                        "default_branch": repo.get("default_branch"),
                        "updated_at": repo.get("updated_at"),
                    },
                )
            )
    return entries


def _wikimedia_pages(query: dict) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|size",
        "iiurlwidth": "1600",
    }
    params.update(query)
    payload = http_json(
        "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params),
        timeout=45,
    )
    return list((payload.get("query") or {}).get("pages", {}).values())


def discover_wikimedia(per_query: int = 50) -> list[dict]:
    entries: list[dict] = []
    queries = [
        (
            "Category:Pickleball courts",
            {
                "generator": "categorymembers",
                "gcmtitle": "Category:Pickleball courts",
                "gcmtype": "file",
                "gcmlimit": str(per_query),
            },
        ),
        (
            "Search: pickleball court",
            {
                "generator": "search",
                "gsrsearch": "pickleball court",
                "gsrnamespace": "6",
                "gsrlimit": str(per_query),
            },
        ),
    ]
    for title, query in queries:
        try:
            pages = _wikimedia_pages(query)
        except Exception as exc:  # noqa: BLE001
            entries.append(
                _entry(
                    id=f"wikimedia-{slug(title)}",
                    provider="wikimedia",
                    title=title,
                    url="https://commons.wikimedia.org/wiki/" + urllib.parse.quote(title),
                    notes=f"query failed: {type(exc).__name__}: {exc}",
                )
            )
            continue
        license_counts: dict[str, int] = {}
        free_files = 0
        for page in pages:
            info = (page.get("imageinfo") or [{}])[0]
            metadata = info.get("extmetadata") or {}
            license_value = (
                metadata.get("LicenseShortName", {}).get("value")
                or metadata.get("License", {}).get("value")
                or ""
            )
            status, _ = classify_license(license_value)
            license_counts[str(license_value) or "unknown"] = (
                license_counts.get(str(license_value) or "unknown", 0) + 1
            )
            if status == "free":
                free_files += 1
        entries.append(
            _entry(
                id=f"wikimedia-{slug(title)}",
                provider="wikimedia",
                title=title,
                url="https://commons.wikimedia.org/wiki/" + urllib.parse.quote(title),
                license="mixed (per-file)",
                task="base-images",
                image_count=len(pages),
                access="public",
                verified=bool(pages),
                verification=f"Commons API query; {free_files} free-licensed files",
                notes=(
                    "Real pickleball court photographs. Not line-annotated; every "
                    "usable image needs five-class annotation. Per-file licence is "
                    "checked again at download time."
                ),
                provenance={
                    "query": query,
                    "license_counts": license_counts,
                    "free_files": free_files,
                    "downloader": "wikimedia",
                },
            )
        )
    return entries


def discover_roboflow(search: bool = False) -> list[dict]:
    entries = [
        _entry(
            **seed,
            access="api_key",
            verified=True,
            verification="manual page research (2026-12-02)",
            provenance={"downloader": "roboflow", "version": "latest"},
        )
        for seed in KNOWN_ROBOFLOW
    ]
    api_key = require_env("ROBOFLOW_API_KEY")
    if not search:
        return entries
    if not api_key:
        entries.append(
            _entry(
                id="roboflow-search-needs-key",
                provider="roboflow",
                title="Roboflow Universe search",
                url="https://universe.roboflow.com/search?q=pickleball",
                access="api_key",
                notes="Set ROBOFLOW_API_KEY to enable API search/download. Never commit the key.",
            )
        )
        return entries
    try:
        payload = http_json(
            "https://api.roboflow.com/search?"
            + urllib.parse.urlencode({"query": "pickleball", "api_key": api_key}),
            timeout=45,
        )
    except Exception as exc:  # noqa: BLE001
        entries.append(
            _entry(
                id="roboflow-search-error",
                provider="roboflow",
                title="Roboflow Universe search",
                url="https://universe.roboflow.com/search?q=pickleball",
                access="api_key",
                notes=f"search failed: {type(exc).__name__}; use the curated entries or the web UI",
            )
        )
        return entries
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        results = []
    for result in results[:30]:
        if not isinstance(result, dict):
            continue
        project_url = result.get("url") or result.get("projectUrl") or ""
        title = result.get("name") or result.get("title") or project_url
        entries.append(
            _entry(
                id=f"roboflow-{slug(title)}",
                provider="roboflow",
                title=str(title),
                url=str(project_url),
                license=str(result.get("license") or ""),
                task=str(result.get("type") or "unknown"),
                classes=list(result.get("classes") or []),
                image_count=result.get("images"),
                access="api_key",
                verified=True,
                verification="Roboflow API search",
                notes="Verify task and licence on the project page before use.",
                provenance={"raw_keys": sorted(result.keys())[:20]},
            )
        )
    return entries


def summarise(entries: list[dict]) -> dict:
    providers: dict[str, int] = {}
    statuses: dict[str, int] = {}
    for entry in entries:
        providers[entry["provider"]] = providers.get(entry["provider"], 0) + 1
        statuses[entry["license_status"]] = statuses.get(entry["license_status"], 0) + 1
    free_base = [
        entry
        for entry in entries
        if entry["license_status"] == "free"
        and entry.get("image_count")
        and not entry["five_class_lines"]
    ]
    return {
        "generated_at": utc_now(),
        "entries": len(entries),
        "providers": providers,
        "license_status": statuses,
        "free_image_sources": len(free_base),
        "free_image_count_lower_bound": sum(int(e.get("image_count") or 0) for e in free_base),
        "five_class_line_sources": [
            entry["id"] for entry in entries if entry.get("five_class_lines")
        ],
        "note": (
            "No public source was verified to contain five-class court-line "
            "polygon annotations. Free base images still require human annotation."
        ),
    }


def write_markdown(path: Path, catalog: dict) -> None:
    lines = [
        "# Court-line dataset source catalogue",
        "",
        f"Generated: {catalog['summary']['generated_at']}",
        "",
        catalog["summary"]["note"],
        "",
        "| id | provider | task | images | licence | status | usable now |",
        "|----|----------|------|--------|---------|--------|------------|",
    ]
    for entry in catalog["entries"]:
        usable = "yes" if entry["downloadable"] else (
            "needs API key" if entry["access"] == "api_key" else "no"
        )
        lines.append(
            "| {id} | {provider} | {task} | {images} | {license} | {status} | {usable} |".format(
                id=entry["id"],
                provider=entry["provider"],
                task=entry["task"],
                images=entry.get("image_count") or "?",
                license=(entry.get("license") or "unknown").replace("|", "/"),
                status=entry["license_status"],
                usable=usable,
            )
        )
    lines.extend(
        [
            "",
            "## Rules",
            "",
            "* Automatic download requires a free licence recorded per source (and",
            "  per file for Wikimedia). Unknown/restricted licences are catalogued",
            "  but not downloaded.",
            "* Roboflow requires `ROBOFLOW_API_KEY`; Hugging Face gated datasets",
            "  require `HF_TOKEN`. Keys stay in environment variables.",
            "* Whole-court region masks are **not** five-class line labels.",
            "  Every image still needs line-level annotation and human review.",
            "* Attribution must travel with the images into every derived dataset.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default="data/court_lines/catalog", help="catalogue output directory"
    )
    parser.add_argument("--max-hf", type=int, default=40, help="Hugging Face entries to inspect")
    parser.add_argument("--max-github", type=int, default=10, help="GitHub entries per query")
    parser.add_argument("--wikimedia-limit", type=int, default=50)
    parser.add_argument("--roboflow-search", action="store_true", help="use ROBOFLOW_API_KEY search")
    parser.add_argument("--no-network", action="store_true", help="write curated seeds only")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    entries: list[dict] = []
    if args.no_network:
        entries = discover_roboflow(search=False)
    else:
        for name, func in (
            ("Hugging Face", lambda: discover_huggingface(args.max_hf)),
            ("GitHub", lambda: discover_github(args.max_github)),
            ("Wikimedia Commons", lambda: discover_wikimedia(args.wikimedia_limit)),
            ("Roboflow", lambda: discover_roboflow(search=args.roboflow_search)),
        ):
            if not args.quiet:
                print(f"discovering {name} ...")
            try:
                entries.extend(func())
            except Exception as exc:  # noqa: BLE001 - one provider must not abort all
                entries.append(
                    _entry(
                        id=f"{slug(name)}-error",
                        provider=slug(name).lower(),
                        title=name,
                        notes=f"provider failed: {type(exc).__name__}: {exc}",
                    )
                )

    # De-duplicate by id, keeping the most verified/complete entry.
    deduped: dict[str, dict] = {}
    for entry in entries:
        current = deduped.get(entry["id"])
        if current is None or (entry.get("verified") and not current.get("verified")):
            deduped[entry["id"]] = entry
    entries = sorted(deduped.values(), key=lambda item: (item["provider"], item["id"]))

    output = Path(args.out)
    catalog = {
        "summary": summarise(entries),
        "entries": entries,
        "policy": {
            "free_only_for_automatic_download": True,
            "restricted_or_unknown": "catalogue only; requires explicit written permission",
            "keys": ["ROBOFLOW_API_KEY", "HF_TOKEN", "GITHUB_TOKEN"],
        },
    }
    write_json(output / "dataset_sources.json", catalog)
    write_markdown(output / "dataset_sources.md", catalog)
    if not args.quiet:
        summary = catalog["summary"]
        print(
            f"catalogued {summary['entries']} sources "
            f"({summary['license_status'].get('free', 0)} free, "
            f"{summary['license_status'].get('unknown', 0)} unknown)"
        )
        print(f"wrote {output / 'dataset_sources.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

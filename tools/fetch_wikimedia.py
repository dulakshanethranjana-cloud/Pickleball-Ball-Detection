"""Download free-licensed Pickleball pictures from Wikimedia Commons.

Only images that the Commons API marks with a free license are downloaded.
Attribution (author, license, source page) is written next to the images.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "pickleball-detector-research/1.0 (educational dataset)"


def curl_json(url: str) -> dict:
    result = subprocess.run(
        ["curl", "-sL", "--max-time", "60", "-A", USER_AGENT, url],
        capture_output=True,
    )
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(f"curl failed for {url}")
    return json.loads(result.stdout.decode("utf-8", "replace"))


def search(query: str, limit: int) -> list[dict]:
    import urllib.parse

    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {query}",
            "gsrnamespace": "6",
            "gsrlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata",
            "format": "json",
        }
    )
    data = curl_json(f"{API}?{params}")
    pages = (data.get("query") or {}).get("pages") or {}
    return list(pages.values())


def clean_url(url: str) -> str:
    return url.split("?")[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        help="search phrase (repeatable); sensible defaults are used when omitted",
    )
    parser.add_argument("--limit", type=int, default=60, help="results per query")
    parser.add_argument("--min-width", type=int, default=640)
    parser.add_argument("--max-bytes", type=int, default=8_000_000)
    parser.add_argument("--out", type=Path, default=Path("data/raw/web"))
    parser.add_argument("--max-images", type=int, default=250)
    args = parser.parse_args(argv)

    queries = args.query or [
        "pickleball ball",
        "pickleball balls",
        "pickleballs",
        "pickleball close up",
        "pickleball paddle ball",
        "pickleball court",
        "pickleball player",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    attribution_path = args.out / "attribution.csv"
    known: set[int] = set()
    rows: list[dict[str, str]] = []
    downloaded = 0
    skipped = 0

    for query in queries:
        try:
            pages = search(query, args.limit)
        except Exception as exc:
            print(f"[warn] search {query!r} failed: {exc}", file=sys.stderr)
            continue
        print(f"[search] {query!r}: {len(pages)} results")
        for page in pages:
            if downloaded >= args.max_images:
                break
            page_id = int(page.get("pageid", 0))
            if page_id in known:
                continue
            known.add(page_id)
            info = (page.get("imageinfo") or [{}])[0]
            width = int(info.get("width") or 0)
            size = int(info.get("size") or 0)
            url = clean_url(info.get("url") or "")
            meta = info.get("extmetadata") or {}
            if not url or width < args.min_width or size > args.max_bytes:
                skipped += 1
                continue
            title = page.get("title", f"page_{page_id}")
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", title.removeprefix("File:"))[:80]
            target = args.out / f"{page_id:08d}_{safe}"
            if target.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                target = target.with_suffix(".jpg")
            if target.exists():
                continue
            result = subprocess.run(
                ["curl", "-sL", "--max-time", "90", "-A", USER_AGENT, "-o", str(target), url],
                capture_output=True,
            )
            if result.returncode != 0 or not target.exists() or target.stat().st_size < 5000:
                skipped += 1
                if target.exists():
                    target.unlink()
                continue
            downloaded += 1
            rows.append(
                {
                    "file": target.name,
                    "title": title,
                    "author": re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "")),
                    "license": meta.get("LicenseShortName", {}).get("value", ""),
                    "source": info.get("descriptionurl", ""),
                    "width": str(width),
                    "height": str(info.get("height") or 0),
                }
            )
            if downloaded % 20 == 0:
                print(f"[download] {downloaded} images ...")
                time.sleep(0.5)

    with attribution_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["file", "title", "author", "license", "source", "width", "height"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] downloaded={downloaded} skipped={skipped} -> {args.out}")
    print(f"[done] attribution: {attribution_path}")
    return 0 if downloaded else 1


if __name__ == "__main__":
    raise SystemExit(main())

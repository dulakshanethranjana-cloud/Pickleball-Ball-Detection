"""Shared helpers for court-line dataset discovery, download and ingestion.

Nothing in this module downloads data on import.  Network helpers are explicit
functions used by ``discover_court_line_datasets.py`` and
``download_court_line_sources.py``.  Licence policy is deliberately
conservative: an unknown licence is never treated as usable.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np

USER_AGENT = "pickleball-ai-court-lines/1.0 (research dataset; contact: local user)"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Licences that permit reuse (including annotation/derivative datasets) as long
# as attribution is preserved.  Non-commercial and no-derivatives licences are
# deliberately excluded from automatic download.
_FREE_PATTERNS = (
    "cc0",
    "cc-0",
    "public domain",
    "publicdomain",
    "pd-",
    "pd ",
    "cc by 4.0",
    "cc-by-4.0",
    "cc by 3.0",
    "cc-by-3.0",
    "cc by 2.0",
    "cc-by-2.0",
    "cc by-sa",
    "cc-by-sa",
    "creative commons attribution",
    "mit",
    "apache-2.0",
    "apache 2.0",
    "apache license",
    "bsd-2",
    "bsd-3",
    "bsd 3",
    "mpl-2.0",
    "unlicense",
    "odc-by",
    "odbl",
)
_RESTRICTED_PATTERNS = (
    "noncommercial",
    "non-commercial",
    "non commercial",
    "cc-by-nc",
    "cc by-nc",
    "nc-",
    "noderiv",
    "no-deriv",
    "no deriv",
    "cc-by-nd",
    "cc by-nd",
    "nd-",
    "research only",
    "evaluation only",
    "all rights reserved",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slug(value: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._-")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:120] or fallback


def classify_license(value: Optional[str]) -> tuple[str, str]:
    """Return ``(status, reason)`` where status is free/restricted/unknown."""

    if value is None:
        return "unknown", "no licence field"
    raw = str(value).strip()
    key = raw.lower().replace("_", "-")
    if not key or key in {"none", "null", "unknown", "noassertion", "no assertion"}:
        return "unknown", "licence not stated"
    for pattern in _RESTRICTED_PATTERNS:
        if pattern in key:
            return "restricted", f"matched restricted term '{pattern}'"
    for pattern in _FREE_PATTERNS:
        if pattern in key:
            return "free", f"matched free term '{pattern}'"
    if key.startswith("cc by") or key.startswith("cc-by"):
        return "free", "Creative Commons attribution licence"
    if key in {"cc", "creative commons"}:
        return "unknown", "Creative Commons variant not stated"
    return "unknown", f"unrecognised licence '{raw[:80]}'"


def require_env(name: str) -> Optional[str]:
    value = os.environ.get(name, "").strip()
    return value or None


def http_request(
    url: str,
    *,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 60.0,
    data: Optional[bytes] = None,
) -> urllib.response.addinfourl:  # type: ignore[name-defined]
    merged = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if headers:
        merged.update(headers)
    request = urllib.request.Request(url, headers=merged, data=data)
    return urllib.request.urlopen(request, timeout=timeout)


def http_json(
    url: str,
    *,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 60.0,
) -> Any:
    with http_request(url, headers=headers, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def _redact(url: str) -> str:
    return re.sub(r"(api_key|token|access_token)=([^&]+)", r"\1=***", url)


def download_file(
    url: str,
    dest: Path,
    *,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 180.0,
    resume: bool = True,
    retries: int = 2,
) -> dict:
    """Download ``url`` to ``dest`` atomically and return a metadata dict."""

    dest.parent.mkdir(parents=True, exist_ok=True)
    if resume and dest.exists() and dest.stat().st_size > 0:
        return {
            "url": _redact(url),
            "path": str(dest),
            "bytes": int(dest.stat().st_size),
            "sha256": sha256_file(dest),
            "skipped_existing": True,
        }
    part = dest.with_suffix(dest.suffix + ".part")
    last_error = ""
    for attempt in range(retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            request_headers = dict(headers or {})
            if resume and existing:
                request_headers["Range"] = f"bytes={existing}-"
            with http_request(url, headers=request_headers, timeout=timeout) as response:
                mode = "ab" if existing and getattr(response, "status", 200) == 206 else "wb"
                if mode == "wb":
                    existing = 0
                with part.open(mode) as handle:
                    while True:
                        block = response.read(1 << 20)
                        if not block:
                            break
                        handle.write(block)
            if part.stat().st_size == 0:
                raise RuntimeError("empty response body")
            part.replace(dest)
            return {
                "url": _redact(url),
                "path": str(dest),
                "bytes": int(dest.stat().st_size),
                "sha256": sha256_file(dest),
            }
        except Exception as exc:  # noqa: BLE001 - network errors vary
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2.0 * (attempt + 1), 6.0))
    if part.exists():
        try:
            part.unlink()
        except OSError:
            pass
    raise RuntimeError(f"download failed for {_redact(url)}: {last_error}")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def inspect_image(
    path: Path,
    *,
    min_side: int = 320,
    min_sharpness: float = 15.0,
) -> dict:
    """Decode an image and compute conservative usability/quality metrics."""

    path = Path(path)
    info: dict[str, Any] = {
        "ok": False,
        "path": str(path),
        "suffix": path.suffix.lower(),
        "bytes": int(path.stat().st_size) if path.exists() else 0,
        "sha256": sha256_file(path) if path.exists() else "",
        "issues": [],
    }
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        info["issues"].append("unsupported extension")
        return info
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except Exception as exc:  # noqa: BLE001 - corrupt files raise many errors
        info["issues"].append(f"decode failed: {type(exc).__name__}")
        return info
    if image is None or image.size == 0:
        info["issues"].append("decode failed")
        return info
    height, width = image.shape[:2]
    info["width"] = int(width)
    info["height"] = int(height)
    if min(width, height) < min_side:
        info["issues"].append(f"short side {min(width, height)} < {min_side}px")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if width > 960:
        scale = 960.0 / width
        gray_small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        gray_small = gray
    sharpness = float(cv2.Laplacian(gray_small, cv2.CV_64F).var())
    info["sharpness"] = round(sharpness, 3)
    if sharpness < min_sharpness:
        info["issues"].append(f"blurry (sharpness {sharpness:.1f} < {min_sharpness})")
    info["brightness"] = round(float(gray.mean()), 2)
    info["contrast"] = round(float(gray.std()), 2)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    info["saturation_mean"] = round(float(hsv[:, :, 1].mean()), 2)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    info["colour_spread"] = round(
        float(np.mean([lab[:, :, 1].std(), lab[:, :, 2].std()])), 2
    )
    white = (
        (hsv[:, :, 1] < 70)
        & (hsv[:, :, 2] > 170)
    )
    info["white_fraction"] = round(float(np.count_nonzero(white)) / white.size, 5)
    info["dhash"] = f"{dhash64(gray):016x}"
    info["ok"] = not info["issues"]
    return info


def dhash64(gray: np.ndarray, size: int = 8) -> int:
    resized = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def hamming(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


def near_duplicate_groups(
    records: Iterable[dict], max_distance: int = 6
) -> list[list[dict]]:
    """Group image records whose dHash is within ``max_distance``."""

    items = [record for record in records if record.get("dhash")]
    parent = list(range(len(items)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    hashes = [int(record["dhash"], 16) for record in items]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if hamming(hashes[i], hashes[j]) <= max_distance:
                union(i, j)
    buckets: dict[int, list[dict]] = {}
    for index, record in enumerate(items):
        buckets.setdefault(find(index), []).append(record)
    return [group for group in buckets.values() if len(group) > 1]


def copy_image_verified(source: Path, dest: Path) -> None:
    """Copy an image through a temporary file and verify the bytes."""

    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copy2(source, temp)
    try:
        if sha256_file(source) != sha256_file(temp):
            raise RuntimeError(f"copy verification failed for {source}")
        temp.replace(dest)
    finally:
        if temp.exists():
            temp.unlink(missing_ok=True)


def quarantine(path: Path, quarantine_root: Path, reason: str) -> Path:
    """Move a file to quarantine without deleting it."""

    target_dir = quarantine_root / slug(reason, "unusable")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / path.name
    counter = 1
    while target.exists():
        target = target_dir / f"{path.stem}_{counter}{path.suffix}"
        counter += 1
    shutil.move(str(path), str(target))
    return target


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_attribution_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def strip_html(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(value))
    return re.sub(r"\s+", " ", text).strip()


class CourtPresence:
    """Optional classical court check, imported lazily to keep tools light."""

    def __init__(self) -> None:
        import sys

        root = Path(__file__).resolve().parents[1]
        src = str(root / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from pickleball_ai.detection.court_boundary_detector import CourtBoundaryDetector

        self.detector = CourtBoundaryDetector()

    def check(self, image: np.ndarray) -> tuple[bool, float, Optional[np.ndarray]]:
        detection = self.detector.detect(image)
        corners = detection.corners_px
        return bool(detection.found), float(detection.score), corners

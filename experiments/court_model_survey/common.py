"""Shared helpers for the external court-model survey.

This is experiment-only code. It imports nothing from production modules except
optionally the classical detector, writes only under ``experiments/``, and never
touches ``models/`` or ``config/settings.yaml``.

All images are read with ``np.fromfile`` + ``cv2.imdecode`` so Windows Unicode
paths work.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# BGR colours reused across every overlay so the survey is visually comparable.
COLOR_CLASSICAL = (0, 255, 255)   # yellow
COLOR_COURTKEYNET = (0, 165, 255)  # orange
COLOR_TEXFLIP = (255, 0, 255)      # magenta
COLOR_REFERENCE = (0, 255, 0)      # green


def list_images(root: Path) -> list[Path]:
    root = Path(root)
    return sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def read_image(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise IOError(f"could not encode {path}")
    buf.tofile(str(path))


def draw_quad(
    image: np.ndarray,
    corners: Optional[np.ndarray],
    color: tuple[int, int, int],
    label: str,
    thickness: int = 3,
) -> np.ndarray:
    out = image.copy()
    if corners is not None and len(corners) >= 3:
        pts = np.round(np.asarray(corners, dtype=np.float64)).astype(np.int32)
        cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, color, thickness, cv2.LINE_AA)
        for i, (x, y) in enumerate(pts[:4]):
            cv2.circle(out, (int(x), int(y)), 7, color, -1, cv2.LINE_AA)
            cv2.circle(out, (int(x), int(y)), 7, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(
                out, str(i), (int(x) + 8, int(y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
            )
    _banner(out, label, color)
    return out


def draw_lines(
    image: np.ndarray,
    segments: Optional[np.ndarray],
    color: tuple[int, int, int],
    label: str,
    thickness: int = 2,
) -> np.ndarray:
    out = image.copy()
    if segments is not None and len(segments):
        for seg in np.asarray(segments).reshape(-1, 4):
            x1, y1, x2, y2 = [int(round(v)) for v in seg[:4]]
            cv2.line(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    _banner(out, label, color)
    return out


def _banner(image: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
    if not text:
        return
    h, w = image.shape[:2]
    scale = max(0.5, min(1.1, w / 1400.0))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(image, (0, 0), (tw + 20, th + base + 14), (0, 0, 0), -1)
    cv2.putText(
        image, text, (10, th + 8), cv2.FONT_HERSHEY_SIMPLEX, scale,
        color, 2, cv2.LINE_AA,
    )


class Timer:
    def __init__(self) -> None:
        self.samples_ms: list[float] = []

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.samples_ms.append((time.perf_counter() - self._t0) * 1000.0)

    def summary(self) -> dict:
        if not self.samples_ms:
            return {"n": 0}
        vals = sorted(self.samples_ms)
        return {
            "n": len(vals),
            "mean_ms": round(statistics.mean(vals), 2),
            "p50_ms": round(_percentile(vals, 50), 2),
            "p95_ms": round(_percentile(vals, 95), 2),
            "min_ms": round(vals[0], 2),
            "max_ms": round(vals[-1], 2),
        }


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def quad_area_fraction(corners: Optional[np.ndarray], shape: tuple[int, int]) -> float:
    if corners is None or len(corners) < 3:
        return 0.0
    h, w = shape
    return float(cv2.contourArea(np.asarray(corners, dtype=np.float32))) / float(h * w)


def is_convex_quad(corners: Optional[np.ndarray], tolerance: float = 0.02) -> bool:
    if corners is None or len(corners) < 4:
        return False
    pts = np.asarray(corners, dtype=np.float64)[:4]
    area = cv2.contourArea(pts.astype(np.float32))
    hull = cv2.convexHull(pts.astype(np.float32))
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return False
    return (hull_area - area) / hull_area <= tolerance


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def summarize(records: list[dict], predicate: Callable[[dict], bool]) -> dict:
    hits = [r for r in records if predicate(r)]
    return {
        "total": len(records),
        "success": len(hits),
        "success_rate": round(len(hits) / max(1, len(records)), 4),
        "failures": len(records) - len(hits),
    }

"""Line-evidence metric for projected court lines.

A plain "distance to the nearest white pixel" is useless on the Wikimedia
images: 20-45% of many frames is white sky, wall or building, so almost any
line scores well.  This module instead measures a *local bright ridge* along
each projected line:

* sample the line at many points;
* at each point take a perpendicular intensity profile;
* compare the brightest pixel near the line centre with the background
  intensity 8-12 px to either side;
* a painted line is supported when the centre is bright and the contrast is
  positive.

Uniform white surfaces produce near-zero contrast and therefore no support.
"""

from __future__ import annotations

import cv2
import numpy as np

HALF_WINDOW = 12
CENTER_HALF = 4
BG_INNER = 8
BG_OUTER = 12


def _bilinear(gray: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = gray.shape
    x = pts[:, 0]
    y = pts[:, 1]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = x - x0
    wy = y - y0
    vals = (
        gray[y0, x0] * (1 - wx) * (1 - wy)
        + gray[y0, x1] * wx * (1 - wy)
        + gray[y1, x0] * (1 - wx) * wy
        + gray[y1, x1] * wx * wy
    )
    return vals, inside


def line_evidence(
    image: np.ndarray,
    segments: list[dict],
    n: int = 100,
    min_contrast: float = 12.0,
    min_center: float = 100.0,
) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Slight blur suppresses single-pixel noise without erasing a 2-4 px line.
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    offsets = np.arange(-HALF_WINDOW, HALF_WINDOW + 1, dtype=np.float32)
    center_slice = np.abs(offsets) <= CENTER_HALF
    bg_slice = (np.abs(offsets) >= BG_INNER) & (np.abs(offsets) <= BG_OUTER)

    total_hits = 0
    total_samples = 0
    contrasts: list[float] = []
    per_class: dict[str, dict] = {}

    for seg in segments:
        a = np.asarray(seg["image_px"][0], dtype=np.float32)
        b = np.asarray(seg["image_px"][1], dtype=np.float32)
        vec = b - a
        length = float(np.linalg.norm(vec))
        if length < 1e-3:
            continue
        tangent = vec / length
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)

        t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
        centers = a[None, :] * (1.0 - t) + b[None, :] * t
        profiles = centers[:, None, :] + normal[None, None, :] * offsets[None, :, None]
        flat = profiles.reshape(-1, 2)
        vals, inside = _bilinear(gray, flat)
        vals = vals.reshape(n, offsets.size)
        inside = inside.reshape(n, offsets.size)

        # A sample is usable only when the whole profile is inside the frame.
        usable = inside.all(axis=1)
        if not usable.any():
            continue
        vals = vals[usable]
        center = vals[:, center_slice].max(axis=1)
        background = np.median(vals[:, bg_slice], axis=1)
        contrast = center - background
        hit = (contrast >= min_contrast) & (center >= min_center)
        contrasts.extend(float(v) for v in contrast)
        hits = int(hit.sum())
        count = int(hit.size)
        total_hits += hits
        total_samples += count

        bucket = per_class.setdefault(
            seg["class_name"], {"hits": 0, "samples": 0}
        )
        bucket["hits"] += hits
        bucket["samples"] += count

    if total_samples == 0:
        return {"samples": 0, "hit_fraction": 0.0, "median_contrast": None}

    return {
        "samples": total_samples,
        "hit_fraction": round(total_hits / total_samples, 4),
        "median_contrast": round(float(np.median(contrasts)), 2) if contrasts else None,
        "per_class_hit_fraction": {
            k: round(v["hits"] / max(1, v["samples"]), 4)
            for k, v in per_class.items()
        },
    }

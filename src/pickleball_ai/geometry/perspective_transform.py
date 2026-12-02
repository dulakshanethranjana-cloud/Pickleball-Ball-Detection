"""Homography / perspective helpers."""

from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np


def order_quad(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Return four points ordered top-left, top-right, bottom-right, bottom-left.

    Works for any convex quadrilateral by sorting around the centroid, then
    rotating the sequence so it starts at the visually top-left corner.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError("order_quad expects exactly four 2-D points")
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    order = np.argsort(angles)
    pts = pts[order]
    # Start at the corner closest to the image top-left.
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    pts = np.roll(pts, -start, axis=0)
    # In image coordinates (y down) TL -> TR -> BR -> BL is clockwise and has
    # a positive shoelace area.
    if polygon_signed_area(pts) < 0:
        pts = pts[[0, 3, 2, 1]]
    return pts.astype(np.float64)


def polygon_signed_area(points: Sequence[Sequence[float]]) -> float:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    return abs(polygon_signed_area(points))


def is_convex(points: Sequence[Sequence[float]]) -> bool:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return False
    signs = []
    n = len(pts)
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        c = pts[(i + 2) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) > 1e-9:
            signs.append(np.sign(cross))
    return bool(signs) and all(s == signs[0] for s in signs)


def homography_from_points(
    src: Sequence[Sequence[float]],
    dst: Sequence[Sequence[float]],
    ransac_threshold: float = 3.0,
) -> np.ndarray:
    """Estimate the homography mapping ``src`` to ``dst`` (>= 4 points)."""
    s = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if s.shape != d.shape or s.shape[0] < 4:
        raise ValueError("homography_from_points needs >= 4 matching points")
    method = 0 if s.shape[0] == 4 else cv2.RANSAC
    h, _ = cv2.findHomography(s, d, method, ransac_threshold)
    if h is None:
        raise ValueError("homography estimation failed")
    return h / h[2, 2]


def apply_homography(h: np.ndarray, points: Sequence[Sequence[float]]) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((len(pts), 1))])
    mapped = hom @ np.asarray(h, dtype=np.float64).T
    w = mapped[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("point maps to infinity under homography")
    return (mapped[:, :2] / w).astype(np.float64)


def homography_local_scale(h: np.ndarray, u: float, v: float) -> float:
    """Largest singular value of the local Jacobian (target units per pixel)."""
    h = np.asarray(h, dtype=np.float64)
    w = h[2, 0] * u + h[2, 1] * v + h[2, 2]
    if abs(w) < 1e-12:
        return float("inf")
    x = (h[0, 0] * u + h[0, 1] * v + h[0, 2]) / w
    y = (h[1, 0] * u + h[1, 1] * v + h[1, 2]) / w
    j = np.array(
        [
            [(h[0, 0] - x * h[2, 0]) / w, (h[0, 1] - x * h[2, 1]) / w],
            [(h[1, 0] - y * h[2, 0]) / w, (h[1, 1] - y * h[2, 1]) / w],
        ],
        dtype=np.float64,
    )
    return float(np.linalg.svd(j, compute_uv=False)[0])


def project_polygon(h: np.ndarray, polygon: Iterable[Sequence[float]]) -> np.ndarray:
    return apply_homography(h, list(polygon))


def normalize_homography(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    scale = h[2, 2] if abs(h[2, 2]) > 1e-12 else 1.0
    return h / scale


def line_intersection(line_a: Sequence[float], line_b: Sequence[float]) -> tuple[float, float] | None:
    """Intersect two segments given as (x1, y1, x2, y2); None if parallel."""

    x1, y1, x2, y2 = [float(v) for v in line_a]
    x3, y3, x4, y4 = [float(v) for v in line_b]
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    px = x1 + t * (x2 - x1)
    py = y1 + t * (y2 - y1)
    return float(px), float(py)


def point_to_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    vx, vy = x2 - x1, y2 - y1
    length_sq = vx * vx + vy * vy
    if length_sq <= 1e-12:
        return float(np.hypot(px - x1, py - y1))
    t = ((px - x1) * vx + (py - y1) * vy) / length_sq
    t = max(0.0, min(1.0, t))
    return float(np.hypot(px - (x1 + t * vx), py - (y1 + t * vy)))

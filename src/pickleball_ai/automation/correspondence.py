"""Automatic cross-camera correspondence over the rectangular court.

Each camera is calibrated independently, so its court frame is only defined up
to a symmetry of the 20 x 44 ft rectangle (identity, 180 deg rotation, or a
mirror in x / y).  Two calibrated frames are therefore not automatically
comparable.  This module fits the symmetry that best explains paired
ground-contact points and reports whether the fit is trustworthy.  A failed fit
is exactly the mirrored / inconsistent coordinate case the referee must never
silently accept.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np


def symmetries(width_ft: float, length_ft: float) -> list[tuple[str, Callable[[tuple[float, float]], tuple[float, float]]]]:
    w, length = float(width_ft), float(length_ft)
    return [
        ("identity", lambda p: (p[0], p[1])),
        ("mirror x", lambda p: (w - p[0], p[1])),
        ("mirror y", lambda p: (p[0], length - p[1])),
        ("rotate 180", lambda p: (w - p[0], length - p[1])),
    ]


def transform_line(
    axis: str, value_ft: float, symmetry: str, width_ft: float, length_ft: float
) -> tuple[str, float]:
    """Map a boundary line (axis, centre coordinate) through a symmetry."""
    if symmetry == "identity":
        return axis, value_ft
    if symmetry == "mirror x":
        return (axis, width_ft - value_ft) if axis == "x" else (axis, value_ft)
    if symmetry == "mirror y":
        return (axis, length_ft - value_ft) if axis == "y" else (axis, value_ft)
    if symmetry == "rotate 180":
        return (
            (axis, width_ft - value_ft) if axis == "x" else (axis, length_ft - value_ft)
        )
    raise ValueError(f"unknown symmetry {symmetry!r}")


@dataclass(frozen=True)
class CorrespondenceFit:
    symmetry: str
    median_error_ft: float
    pairs: int
    ok: bool
    reason: str

    def as_dict(self) -> dict:
        return {
            "symmetry": self.symmetry,
            "median_error_ft": round(self.median_error_ft, 4),
            "pairs": self.pairs,
            "ok": self.ok,
            "reason": self.reason,
        }


def fit_camera_correspondence(
    points_a: Sequence[tuple[float, float]],
    points_b: Sequence[tuple[float, float]],
    width_ft: float,
    length_ft: float,
    min_pairs: int = 2,
    max_median_ft: float = 0.75,
) -> CorrespondenceFit:
    """Pick the symmetry mapping camera B's court frame into camera A's."""
    count = min(len(points_a), len(points_b))
    if count == 0:
        return CorrespondenceFit("none", float("nan"), 0, False, "no paired contacts")
    a = np.asarray(points_a[:count], dtype=np.float64)
    b = np.asarray(points_b[:count], dtype=np.float64)
    best_name, best_errors = "none", None
    best_median = float("inf")
    for name, fn in symmetries(width_ft, length_ft):
        mapped = np.asarray([fn((float(x), float(y))) for x, y in b], dtype=np.float64)
        errors = np.linalg.norm(a - mapped, axis=1)
        median = float(np.median(errors))
        if median < best_median:
            best_name, best_median, best_errors = name, median, errors
    assert best_errors is not None
    if count < min_pairs:
        return CorrespondenceFit(
            best_name,
            best_median,
            count,
            False,
            f"only {count} paired contacts (need {min_pairs}) to verify correspondence",
        )
    ok = best_median <= max_median_ft
    if ok:
        reason = f"{best_name} fits paired contacts with median error {best_median:.2f} ft"
    else:
        reason = (
            f"no court symmetry fits the paired contacts "
            f"(best {best_name}: median error {best_median:.2f} ft > {max_median_ft:.2f} ft); "
            "mirrored or inconsistent coordinate frames"
        )
    return CorrespondenceFit(best_name, best_median, count, bool(ok), reason)

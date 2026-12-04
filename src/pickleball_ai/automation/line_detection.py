"""Automatic single target-line detection and selection from image evidence.

Each camera view is searched for white paint directly instead of only probing
the four projected court lines.  Hough segments are merged into lines; every
merged line is traced along its own direction and scored with measurable paint
evidence:

* continuity / coverage and the longest unpainted gap,
* straightness (RMS wander of the paint centroid between cross-sections),
* painted width (a white object is not a 2 in line) and edge contrast,
* span relative to the projected boundary.

Candidates that are too short, curved, broken, too thin or too wide (white
balls, towels, paper) or too faint are rejected.  A candidate only becomes a
court-line hypothesis when it agrees geometrically with one of the four
projected outer-boundary segments of the calibrated court (perpendicular offset
and angle), so kitchen/service lines and arbitrary white objects cannot be
selected as the target.

Among the geometrically consistent, well-painted candidates the target is
chosen with a combined score of paint quality, geometric consistency and an aim
term (near the camera and near the aimed view centre).  Aim alone is never
sufficient: an unpainted or mis-centred line is rejected.  If the best line is
not clearly better than a different physical line - or no candidate passes the
gates - the selection reports TARGET_LINE_UNCERTAIN.  Nothing is guessed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import cv2
import numpy as np

from ..calibration.court_calibration import CourtCalibration
from ..geometry.court_geometry import CourtSpec

_CLUSTER_ANGLE_DEG = 3.0
_CLUSTER_DISTANCE_PX = 4.0
_TRACE_HALF_WIDTH_PX = 2.0
_PROFILE_HALF_WIDTH_PX = 12


# ---------------------------------------------------------------------------
# paint segmentation
# ---------------------------------------------------------------------------
def white_mask(frame: np.ndarray, saturation_max: int = 110, value_min: int = 110) -> np.ndarray:
    """Plain global white-paint mask (kept for callers that only need paint)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] <= saturation_max) & (hsv[:, :, 2] >= value_min)
    return mask


def paint_line_mask(
    frame: np.ndarray,
    saturation_max: int = 100,
    value_min: int = 85,
    block_size: int = 41,
    offset: float = -10.0,
) -> np.ndarray:
    """White paint that is *locally brighter than the court*.

    The adaptive term keeps paint visible inside soft shadows (where a global
    brightness gate alone would lose it) while the saturation gate rejects the
    coloured court, grass and shadows cast on the court.  A low absolute value
    floor removes the dark net and black fixtures.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        offset,
    )
    mask = (
        (adaptive > 0)
        & (hsv[:, :, 1] <= saturation_max)
        & (hsv[:, :, 2] >= value_min)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask


# ---------------------------------------------------------------------------
# observations
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ObservedLine:
    """A painted line found in the image, with its measured evidence."""

    p0: tuple[float, float]
    p1: tuple[float, float]
    length_px: float
    coverage: float
    max_gap_ratio: float
    straightness_px: float
    width_px: float
    edge_contrast: float
    mean_value: float
    angle_deg: float
    quality: float
    rejection: str = ""
    # Filled in after matching against the projected court boundary.
    name: str = ""
    offset_px: float = float("nan")
    angle_error_deg: float = float("nan")
    span_ratio: float = 0.0

    @property
    def viable(self) -> bool:
        return not self.rejection

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "p0": [round(v, 1) for v in self.p0],
            "p1": [round(v, 1) for v in self.p1],
            "length_px": round(self.length_px, 1),
            "coverage": round(self.coverage, 3),
            "max_gap_ratio": round(self.max_gap_ratio, 3),
            "straightness_px": round(self.straightness_px, 2),
            "width_px": round(self.width_px, 2),
            "edge_contrast": round(self.edge_contrast, 1),
            "quality": round(self.quality, 3),
            "offset_px": None if not np.isfinite(self.offset_px) else round(self.offset_px, 2),
            "angle_error_deg": None
            if not np.isfinite(self.angle_error_deg)
            else round(self.angle_error_deg, 2),
            "span_ratio": round(self.span_ratio, 3),
            "viable": self.viable,
            "reason": self.rejection,
        }


@dataclass(frozen=True)
class TargetLine:
    name: str
    axis: str  # "x" or "y" in court feet
    line_value_ft: float
    inward_sign: int  # +1 when increasing coordinate moves inside the court
    length_ft: float
    pixel_p0: tuple[float, float]
    pixel_p1: tuple[float, float]
    support: float
    proximity: float  # lower is closer to the camera / view centre
    coverage: float = 0.0
    straightness_px: float = float("nan")
    width_px: float = float("nan")
    contrast: float = float("nan")
    offset_px: float = float("nan")
    angle_error_deg: float = float("nan")
    span_ratio: float = 0.0
    quality: float = 0.0
    centre_distance: float = 0.0
    score: float = 0.0
    rejection: str = ""
    observed_p0: tuple[float, float] = (0.0, 0.0)
    observed_p1: tuple[float, float] = (0.0, 0.0)

    @property
    def family(self) -> str:
        return "sideline" if self.axis == "x" else "baseline"

    @property
    def viable(self) -> bool:
        return not self.rejection

    def distance_ft(self, point: tuple[float, float]) -> float:
        """Signed distance in feet: positive inside the court, negative outside."""
        coord = float(point[0]) if self.axis == "x" else float(point[1])
        return (coord - self.line_value_ft) * float(self.inward_sign)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "line_value_ft": round(self.line_value_ft, 4),
            "support": round(self.support, 3),
            "proximity": round(self.proximity, 4),
            "pixel_p0": [round(v, 2) for v in self.pixel_p0],
            "pixel_p1": [round(v, 2) for v in self.pixel_p1],
            "evidence": {
                "coverage": round(self.coverage, 3),
                "straightness_px": round(self.straightness_px, 2),
                "width_px": round(self.width_px, 2),
                "contrast": round(self.contrast, 1),
                "offset_px": None
                if not np.isfinite(self.offset_px)
                else round(self.offset_px, 2),
                "angle_error_deg": None
                if not np.isfinite(self.angle_error_deg)
                else round(self.angle_error_deg, 2),
                "span_ratio": round(self.span_ratio, 3),
                "quality": round(self.quality, 3),
                "centre_distance": round(self.centre_distance, 3),
                "score": round(self.score, 3),
            },
            "viable": self.viable,
            "rejection": self.rejection,
        }


@dataclass(frozen=True)
class LineSelection:
    target: Optional[TargetLine]
    candidates: tuple[TargetLine, ...]
    ambiguous: bool
    reason: str
    observed: tuple[ObservedLine, ...] = ()

    @property
    def status(self) -> str:
        return "ok" if self.target is not None and not self.ambiguous else "TARGET_LINE_UNCERTAIN"


@dataclass(frozen=True)
class JointLineSelection:
    target_a: Optional[TargetLine]
    target_b: Optional[TargetLine]
    symmetry: str
    ambiguous: bool
    reason: str
    paint_offset_a_px: float = float("nan")
    paint_offset_b_px: float = float("nan")
    candidates_a: tuple[TargetLine, ...] = ()
    candidates_b: tuple[TargetLine, ...] = ()
    observed_a: tuple[ObservedLine, ...] = ()
    observed_b: tuple[ObservedLine, ...] = ()
    score_a: float = float("nan")
    score_b: float = float("nan")

    @property
    def ok(self) -> bool:
        return self.target_a is not None and self.target_b is not None and not self.ambiguous

    @property
    def status(self) -> str:
        return "ok" if self.ok else "TARGET_LINE_UNCERTAIN"


# ---------------------------------------------------------------------------
# detection: segments -> merged lines -> measured candidates
# ---------------------------------------------------------------------------
def _hough_segments(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    diag = float(np.hypot(w, h))
    lines = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180.0,
        threshold=30,
        minLineLength=max(24, int(0.08 * diag)),
        maxLineGap=max(10, int(0.03 * diag)),
    )
    if lines is None:
        return np.zeros((0, 4), dtype=np.int32)
    return lines.reshape(-1, 4)


def _cluster_segments(segments: np.ndarray) -> list[dict]:
    entries = []
    for x1, y1, x2, y2 in segments:
        p0 = np.array([float(x1), float(y1)])
        p1 = np.array([float(x2), float(y2)])
        delta = p1 - p0
        length = float(np.hypot(delta[0], delta[1]))
        if length < 1e-6:
            continue
        entries.append((length, p0, p1, delta / length))
    entries.sort(key=lambda item: -item[0])
    cos_merge = math.cos(math.radians(_CLUSTER_ANGLE_DEG))
    clusters: list[dict] = []
    for length, p0, p1, direction in entries:
        placed = False
        for cluster in clusters:
            origin = cluster["origin"]
            reference = cluster["direction"]
            if abs(float(reference @ direction)) < cos_merge:
                continue
            normal = np.array([-reference[1], reference[0]])
            if (
                abs(float((p0 - origin) @ normal)) > _CLUSTER_DISTANCE_PX
                or abs(float((p1 - origin) @ normal)) > _CLUSTER_DISTANCE_PX
            ):
                continue
            cluster["points"].extend([p0, p1, 0.5 * (p0 + p1)])
            placed = True
            break
        if not placed:
            clusters.append(
                {
                    "origin": p0.copy(),
                    "direction": direction.copy(),
                    "points": [p0, p1, 0.5 * (p0 + p1)],
                }
            )
    return clusters


def _fit_line(points: Sequence[np.ndarray]):
    array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if array.shape[0] < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(array, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    norm = float(np.hypot(vx, vy))
    if norm < 1e-6:
        return None
    return float(x0), float(y0), float(vx / norm), float(vy / norm)


def _trace_line(
    mask: np.ndarray,
    origin: tuple[float, float],
    direction: tuple[float, float],
    t_lo: float,
    t_hi: float,
) -> Optional[dict]:
    """Walk along a fitted line and measure where paint actually exists."""
    h, w = mask.shape[:2]
    vx, vy = direction
    nx, ny = -vy, vx
    ts = np.arange(t_lo, t_hi + 0.5, 1.0)
    if ts.size < 8:
        return None
    xs = origin[0] + vx * ts
    ys = origin[1] + vy * ts
    present = np.zeros(ts.shape, dtype=bool)
    for offset in (-_TRACE_HALF_WIDTH_PX, -1.0, 0.0, 1.0, _TRACE_HALF_WIDTH_PX):
        xi = np.round(xs + nx * offset).astype(np.int64)
        yi = np.round(ys + ny * offset).astype(np.int64)
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        if np.any(inside):
            index = np.nonzero(inside)[0]
            present[index] |= mask[yi[index], xi[index]] > 0
    if not np.any(present):
        return None
    # Anti-aliasing and the 3x3 cleanup open short (1-3 px) holes; treat them
    # as continuity, not as broken paint.
    closed = cv2.morphologyEx(
        present.astype(np.uint8).reshape(1, -1),
        cv2.MORPH_CLOSE,
        np.ones((1, 5), np.uint8),
    ).ravel().astype(bool)
    first = int(np.argmax(closed))
    last = int(len(closed) - 1 - np.argmax(closed[::-1]))
    if last - first < 4:
        return None
    span = float(ts[last] - ts[first])
    if span < 1.0:
        return None
    segment = closed[first : last + 1]
    coverage = float(np.mean(segment))
    longest_gap = run = 0
    for value in ~segment:
        run = run + 1 if value else 0
        longest_gap = max(longest_gap, run)
    return {
        "p0": (float(origin[0] + vx * ts[first]), float(origin[1] + vy * ts[first])),
        "p1": (float(origin[0] + vx * ts[last]), float(origin[1] + vy * ts[last])),
        "span_px": span,
        "coverage": coverage,
        "max_gap_ratio": float(longest_gap) / max(1.0, span),
        "t_first": float(ts[first]),
        "t_last": float(ts[last]),
    }


def _paint_profile(
    mask: np.ndarray,
    origin: tuple[float, float],
    direction: tuple[float, float],
    t_first: float,
    t_last: float,
) -> tuple[float, list[tuple[float, float, float]], float]:
    """Median painted width, contrast samples and centre wander.

    Each contrast sample carries ``(x, y, centroid_offset_px)`` so that the
    gradient is probed just outside the painted band even when the traced
    centreline sits a few pixels off the paint (Hough end points lie on paint
    edges, not the paint centre).

    Straightness is the RMS residual of each cross-section's paint centroid
    against a straight line through the centroids.  Fitting only the paint
    geometry (rather than all white pixels inside a band) keeps the measure
    independent of the paint thickness, which otherwise dominates and falsely
    flags thick but perfectly straight lines as curved.
    """
    h, w = mask.shape[:2]
    vx, vy = direction
    nx, ny = -vy, vx
    offsets = np.arange(-_PROFILE_HALF_WIDTH_PX, _PROFILE_HALF_WIDTH_PX + 1)
    widths: list[float] = []
    samples: list[tuple[float, float, float]] = []
    centroids: list[tuple[float, float]] = []
    for t in np.linspace(t_first, t_last, 60):
        x = origin[0] + vx * t
        y = origin[1] + vy * t
        xi = np.round(x + nx * offsets).astype(np.int64)
        yi = np.round(y + ny * offsets).astype(np.int64)
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        if not np.any(inside):
            continue
        values = np.zeros(offsets.shape, dtype=bool)
        values[inside] = mask[yi[inside], xi[inside]] > 0
        if not np.any(values[np.abs(offsets) <= _TRACE_HALF_WIDTH_PX]):
            continue
        # Width of the contiguous run closest to the line centre.
        runs: list[tuple[int, int]] = []
        start = None
        for index, value in enumerate(values):
            if value and start is None:
                start = index
            elif not value and start is not None:
                runs.append((start, index - 1))
                start = None
        if start is not None:
            runs.append((start, len(values) - 1))
        if not runs:
            continue
        ideal = len(offsets) // 2
        begin, end = min(runs, key=lambda run: 0 if run[0] <= ideal <= run[1] else min(abs(run[0] - ideal), abs(run[1] - ideal)))
        centroid = float(np.mean(offsets[begin : end + 1]))
        widths.append(float(end - begin + 1))
        samples.append((x, y, centroid))
        centroids.append((float(t), centroid))
    width = float(np.median(widths)) if widths else float("nan")
    straightness = float("inf")
    if len(centroids) >= 10:
        ts = np.asarray([c[0] for c in centroids], dtype=np.float64)
        cs = np.asarray([c[1] for c in centroids], dtype=np.float64)
        slope, intercept = np.polyfit(ts, cs, 1)
        residual = cs - (slope * ts + intercept)
        straightness = float(np.sqrt(np.mean(residual * residual)))
    return width, samples, straightness


def _edge_contrast(
    gradient: np.ndarray,
    direction: tuple[float, float],
    samples: Sequence[tuple[float, float, float]],
    width_px: float,
) -> float:
    if not samples or not np.isfinite(width_px):
        return 0.0
    h, w = gradient.shape[:2]
    nx, ny = -direction[1], direction[0]
    reach = 0.5 * width_px + 1.5
    # The predicted paint edge can be a couple of pixels off because paint
    # width and centroid are quantised; take the strongest gradient within a
    # small window so a real edge is not missed, while flat regions stay near 0.
    deltas = np.arange(-2.0, 2.01, 1.0)
    values: list[float] = []
    for x, y, centroid in samples:
        for sign in (-1.0, 1.0):
            best = 0.0
            for delta in deltas:
                offset = centroid + sign * reach + delta
                xi = int(round(x + nx * offset))
                yi = int(round(y + ny * offset))
                if 0 <= xi < w and 0 <= yi < h:
                    best = max(best, float(gradient[yi, xi]))
            values.append(best)
    return float(np.median(values)) if values else 0.0


def _quality(
    coverage: float,
    max_gap_ratio: float,
    straightness_px: float,
    width_px: float,
    contrast: float,
) -> float:
    coverage_term = min(1.0, max(0.0, coverage))
    gap_term = 1.0 - min(1.0, max_gap_ratio / 0.30)
    straight_term = 1.0 - min(1.0, max(0.0, straightness_px) / 1.5)
    if width_px < 0.8:
        width_term = 0.0
    elif width_px <= 14.0:
        width_term = 1.0
    else:
        width_term = max(0.0, 1.0 - (width_px - 14.0) / 20.0)
    contrast_term = min(1.0, max(0.0, (contrast - 5.0) / 40.0))
    return float(
        0.30 * coverage_term
        + 0.20 * gap_term
        + 0.20 * straight_term
        + 0.15 * width_term
        + 0.15 * contrast_term
    )


def detect_paint_lines(
    frame: np.ndarray,
    max_candidates: int = 16,
    min_coverage: float = 0.55,
    max_gap_ratio: float = 0.30,
    max_straightness_px: float = 1.5,
    min_width_px: float = 0.8,
    max_width_px: float = 25.0,
    min_contrast: float = 5.0,
    min_quality: float = 0.35,
) -> list[ObservedLine]:
    """Find and measure painted line candidates in one frame.

    Returned candidates include rejected ones (``rejection`` set) so that
    diagnostics can show what was found and why it was not usable.
    """
    if frame is None or frame.ndim != 3:
        return []
    h, w = frame.shape[:2]
    diag = float(np.hypot(w, h))
    mask = paint_line_mask(frame)
    segments = _hough_segments(mask)
    if len(segments) == 0:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    observed: list[ObservedLine] = []
    for cluster in _cluster_segments(segments):
        fitted = _fit_line(cluster["points"])
        if fitted is None:
            continue
        x0, y0, vx, vy = fitted
        projections = [
            float((point[0] - x0) * vx + (point[1] - y0) * vy)
            for point in cluster["points"]
        ]
        t_lo = min(projections) - 6.0
        t_hi = max(projections) + 6.0
        traced = _trace_line(mask, (x0, y0), (vx, vy), t_lo, t_hi)
        if traced is None:
            continue
        p0, p1 = traced["p0"], traced["p1"]
        span = traced["span_px"]
        coverage = traced["coverage"]
        gap_ratio = traced["max_gap_ratio"]
        width, samples, straight = _paint_profile(
            mask, (x0, y0), (vx, vy), traced["t_first"], traced["t_last"]
        )
        contrast = _edge_contrast(gradient, (vx, vy), samples, width)
        quality = _quality(coverage, gap_ratio, straight, width, contrast)
        mean_value = 0.0
        line_mask = np.zeros_like(mask)
        cv2.line(
            line_mask,
            (int(round(p0[0])), int(round(p0[1]))),
            (int(round(p1[0])), int(round(p1[1]))),
            255,
            5,
        )
        ys, xs = np.nonzero(cv2.bitwise_and(mask, line_mask))
        if xs.size:
            mean_value = float(np.median(hsv[:, :, 2][ys, xs]))

        rejection = ""
        if span < max(24.0, 0.06 * diag):
            rejection = "too short to be a court line"
        elif coverage < min_coverage:
            rejection = f"paint continuity {coverage:.2f} < {min_coverage:.2f}"
        elif gap_ratio > max_gap_ratio:
            rejection = f"paint gap {gap_ratio:.2f} > {max_gap_ratio:.2f}"
        elif straight > max_straightness_px:
            rejection = f"curved (straightness {straight:.2f} px)"
        elif width < min_width_px:
            rejection = f"paint too thin ({width:.2f} px)"
        elif width > max_width_px:
            rejection = f"paint too wide ({width:.2f} px)"
        elif contrast < min_contrast:
            rejection = f"weak paint contrast ({contrast:.1f})"
        elif quality < min_quality:
            rejection = f"low paint quality ({quality:.2f})"

        angle = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
        observed.append(
            ObservedLine(
                p0=p0,
                p1=p1,
                length_px=span,
                coverage=coverage,
                max_gap_ratio=gap_ratio,
                straightness_px=straight,
                width_px=width,
                edge_contrast=contrast,
                mean_value=mean_value,
                angle_deg=angle,
                quality=quality,
                rejection=rejection,
            )
        )

    observed.sort(key=lambda line: (-line.quality, -line.length_px))
    kept: list[ObservedLine] = []
    for line in observed:
        duplicate = False
        for other in kept:
            if _same_line(line, other):
                duplicate = True
                break
        if not duplicate:
            kept.append(line)
    return kept[:max_candidates]


def _same_line(a: ObservedLine, b: ObservedLine) -> bool:
    if abs(((a.angle_deg - b.angle_deg + 90.0) % 180.0) - 90.0) > _CLUSTER_ANGLE_DEG:
        return False
    dx, dy = b.p1[0] - b.p0[0], b.p1[1] - b.p0[1]
    norm = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / norm, dx / norm
    return all(
        abs((px - b.p0[0]) * nx + (py - b.p0[1]) * ny) <= 3.0
        for px, py in (a.p0, a.p1)
    )


# ---------------------------------------------------------------------------
# geometric consistency: match observations to projected court boundaries
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Boundary:
    name: str
    axis: str
    line_value_ft: float
    inward_sign: int
    length_ft: float
    p0: np.ndarray
    p1: np.ndarray
    direction: np.ndarray
    length_px: float


def _project_boundaries(calibration: CourtCalibration, court: CourtSpec) -> list[_Boundary]:
    half_w, length = court.width_ft / 2.0, court.length_ft
    boundaries: list[_Boundary] = []
    for name, a, b in court.boundary_segments():
        p0 = np.asarray(calibration.court_to_pixel(*a), dtype=np.float64)
        p1 = np.asarray(calibration.court_to_pixel(*b), dtype=np.float64)
        delta = p1 - p0
        length_px = float(np.hypot(delta[0], delta[1]))
        if length_px < 1e-6:
            continue
        if name.startswith("sideline"):
            axis, value = "x", a[0]
            inward = 1 if value <= half_w else -1
            length_ft = length
        else:
            axis, value = "y", a[1]
            inward = 1 if value <= length / 2.0 else -1
            length_ft = court.width_ft
        boundaries.append(
            _Boundary(
                name=name,
                axis=axis,
                line_value_ft=float(value),
                inward_sign=inward,
                length_ft=length_ft,
                p0=p0,
                p1=p1,
                direction=delta / length_px,
                length_px=length_px,
            )
        )
    return boundaries


def _match_boundary(
    line: ObservedLine,
    boundaries: Sequence[_Boundary],
    frame_shape: tuple[int, int],
    max_offset_px: float,
    max_angle_deg: float,
) -> Optional[tuple[_Boundary, float, float, float]]:
    height, width = frame_shape[:2]
    obs_d = np.array(
        [line.p1[0] - line.p0[0], line.p1[1] - line.p0[1]], dtype=np.float64
    )
    obs_norm = float(np.hypot(obs_d[0], obs_d[1]))
    if obs_norm < 1e-6:
        return None
    obs_d /= obs_norm
    best: Optional[tuple[float, _Boundary, float, float, float]] = None
    for boundary in boundaries:
        normal = np.array([-boundary.direction[1], boundary.direction[0]])
        offsets = [
            abs(float((np.asarray(point) - boundary.p0) @ normal))
            for point in (line.p0, line.p1)
        ]
        offset = max(offsets)
        cosine = abs(float(obs_d @ boundary.direction))
        angle = math.degrees(math.acos(min(1.0, max(-1.0, cosine))))
        if offset > max_offset_px or angle > max_angle_deg:
            continue
        fractions = [
            float((np.asarray(point) - boundary.p0) @ boundary.direction)
            / boundary.length_px
            for point in (line.p0, line.p1)
        ]
        midpoint = 0.5 * (fractions[0] + fractions[1])
        if not (-0.10 <= midpoint <= 1.10):
            continue
        if fractions[0] < -0.30 or fractions[1] > 1.30:
            continue
        # Span ratio is measured against the part of the projected boundary
        # that is actually inside the frame; a line running off-screen is not
        # penalised for the invisible rest.
        clipped = cv2.clipLine(
            (0, 0, width, height),
            (int(round(boundary.p0[0])), int(round(boundary.p0[1]))),
            (int(round(boundary.p1[0])), int(round(boundary.p1[1]))),
        )
        visible = (
            float(np.hypot(clipped[2][0] - clipped[1][0], clipped[2][1] - clipped[1][1]))
            if clipped[0]
            else 0.0
        )
        if visible < 1.0:
            continue
        combined = offset / max_offset_px + angle / max_angle_deg
        if best is None or combined < best[0]:
            span_ratio = min(1.0, line.length_px / visible)
            best = (combined, boundary, offset, angle, span_ratio)
    if best is None:
        return None
    _, boundary, offset, angle, span_ratio = best
    return boundary, offset, angle, span_ratio


def _camera_xy(calibration: CourtCalibration) -> Optional[tuple[float, float]]:
    if not calibration.has_pose:
        return None
    rotation = np.asarray(calibration.rotation, dtype=np.float64)
    translation = np.asarray(calibration.translation, dtype=np.float64).reshape(3)
    centre = -rotation.T @ translation
    return float(centre[0]), float(centre[1])


def _centre_distance(
    pixel_p0: tuple[float, float],
    pixel_p1: tuple[float, float],
    frame_shape: tuple[int, int],
) -> float:
    height, width = frame_shape[:2]
    diagonal = float(np.hypot(width, height)) or 1.0
    mid_x = (pixel_p0[0] + pixel_p1[0]) / 2.0
    mid_y = (pixel_p0[1] + pixel_p1[1]) / 2.0
    return float(np.hypot(mid_x - width / 2.0, mid_y - height / 2.0)) / diagonal


def _line_proximity(
    line: TargetLine,
    calibration: CourtCalibration,
    camera_xy: Optional[tuple[float, float]],
    frame_shape: tuple[int, int],
) -> float:
    """Lower is better: near the camera plus near the view centre."""
    height, width = frame_shape[:2]
    diagonal = float(np.hypot(width, height)) or 1.0
    mid_x = (line.pixel_p0[0] + line.pixel_p1[0]) / 2.0
    mid_y = (line.pixel_p0[1] + line.pixel_p1[1]) / 2.0
    centre_term = float(np.hypot(mid_x - width / 2.0, mid_y - height / 2.0)) / diagonal
    if camera_xy is not None:
        coord = camera_xy[0] if line.axis == "x" else camera_xy[1]
        near_ft = abs(float(coord) - line.line_value_ft)
        near_term = near_ft / max(calibration.court.length_ft, 1.0)
    else:
        bottom_term = float(np.hypot(mid_x - width / 2.0, mid_y - height)) / diagonal
        near_term = bottom_term
    return float(near_term + centre_term)


def _associate(
    calibration: CourtCalibration,
    court: CourtSpec,
    observed: Sequence[ObservedLine],
    frame_shape: tuple[int, int],
    max_offset_px: float,
    max_angle_deg: float,
    min_span_ratio: float,
    max_centre_distance: float,
) -> tuple[list[TargetLine], list[ObservedLine]]:
    boundaries = _project_boundaries(calibration, court)
    camera_xy = _camera_xy(calibration)
    targets: list[TargetLine] = []
    diagnostics: list[ObservedLine] = []
    for line in observed:
        match = _match_boundary(
            line, boundaries, frame_shape, max_offset_px, max_angle_deg
        )
        if match is None:
            diagnostics.append(
                replace(
                    line,
                    rejection=line.rejection
                    or "no court boundary agrees within "
                    f"{max_offset_px:.0f} px / {max_angle_deg:.0f} deg",
                )
            )
            continue
        boundary, offset, angle_error, span_ratio = match
        centre_distance = _centre_distance(line.p0, line.p1, frame_shape)
        rejection = line.rejection
        if not rejection and span_ratio < min_span_ratio:
            rejection = f"only {span_ratio:.0%} of the boundary is painted"
        if not rejection and centre_distance > max_centre_distance:
            rejection = (
                f"line does not pass near the aimed view centre "
                f"(centre distance {centre_distance:.2f})"
            )
        candidate = TargetLine(
            name=boundary.name,
            axis=boundary.axis,
            line_value_ft=boundary.line_value_ft,
            inward_sign=boundary.inward_sign,
            length_ft=boundary.length_ft,
            pixel_p0=(float(boundary.p0[0]), float(boundary.p0[1])),
            pixel_p1=(float(boundary.p1[0]), float(boundary.p1[1])),
            support=float(line.coverage),
            proximity=0.0,
            coverage=float(line.coverage),
            straightness_px=float(line.straightness_px),
            width_px=float(line.width_px),
            contrast=float(line.edge_contrast),
            offset_px=float(offset),
            angle_error_deg=float(angle_error),
            span_ratio=float(span_ratio),
            quality=float(line.quality),
            centre_distance=float(centre_distance),
            rejection=rejection,
            observed_p0=line.p0,
            observed_p1=line.p1,
        )
        proximity = _line_proximity(candidate, calibration, camera_xy, frame_shape)
        targets.append(replace(candidate, proximity=proximity))
        diagnostics.append(
            replace(
                line,
                name=boundary.name,
                offset_px=float(offset),
                angle_error_deg=float(angle_error),
                span_ratio=float(span_ratio),
                rejection=rejection,
            )
        )
    return targets, diagnostics


def _aggregate_targets(
    frames: Sequence[np.ndarray],
    calibration: CourtCalibration,
    court: CourtSpec,
    max_frames: int = 3,
    **params,
) -> tuple[list[TargetLine], list[ObservedLine], Optional[np.ndarray]]:
    """Detect on up to ``max_frames`` frames and keep median evidence per line."""
    if not frames:
        return [], [], None
    if len(frames) <= max_frames:
        picks = list(frames)
    else:
        picks = [frames[0], frames[len(frames) // 2], frames[-1]]
    by_name: dict[str, list[TargetLine]] = {}
    best_diagnostics: list[ObservedLine] = []
    best_score = -1.0
    representative: Optional[np.ndarray] = None
    for frame in picks:
        observed = detect_paint_lines(frame)
        targets, diagnostics = _associate(
            calibration,
            court,
            observed,
            frame.shape[:2],
            max_offset_px=float(params.get("max_offset_px", 6.0)),
            max_angle_deg=float(params.get("max_angle_deg", 10.0)),
            min_span_ratio=float(params.get("min_span_ratio", 0.40)),
            max_centre_distance=float(params.get("max_centre_distance", 0.13)),
        )
        for target in targets:
            by_name.setdefault(target.name, []).append(target)
        score = sum(max(0.0, target.quality) for target in targets if target.viable)
        if score > best_score:
            best_score = score
            best_diagnostics = diagnostics
            representative = frame
    aggregated: list[TargetLine] = []
    for items in by_name.values():
        viable = [item for item in items if item.viable]
        pool = viable or items
        pool.sort(key=lambda item: item.quality)
        aggregated.append(pool[len(pool) // 2])
    return aggregated, best_diagnostics, representative


def _consistency_score(line: TargetLine, max_offset_px: float) -> float:
    if not np.isfinite(line.offset_px):
        return 0.0
    offset_term = 1.0 - min(1.0, max(0.0, line.offset_px) / max_offset_px)
    angle_term = 1.0 - min(1.0, max(0.0, line.angle_error_deg) / 10.0)
    return 0.6 * offset_term + 0.4 * angle_term


def _aim_score(line: TargetLine) -> float:
    return 1.0 - min(1.0, max(0.0, line.proximity))


def _selection_score(line: TargetLine, max_offset_px: float) -> float:
    return float(
        0.50 * line.quality
        + 0.30 * _aim_score(line)
        + 0.20 * _consistency_score(line, max_offset_px)
    )


def _score_all(lines: Sequence[TargetLine], max_offset_px: float) -> list[TargetLine]:
    return [replace(line, score=_selection_score(line, max_offset_px)) for line in lines]


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------
def select_target_line(
    calibration: CourtCalibration,
    frames: Sequence[np.ndarray],
    min_support: float = 0.50,
    ambiguity_margin: float = 0.06,
    max_offset_px: float = 6.0,
    max_angle_deg: float = 10.0,
    min_span_ratio: float = 0.40,
    max_centre_distance: float = 0.13,
    min_quality: float = 0.35,
) -> LineSelection:
    """Select the painted outer line a single view was aimed at.

    Viable candidates must be painted (support), well-measured (curvature,
    width, contrast), geometrically consistent with a projected outer boundary
    and pass near the aimed view centre.  Paint quality and geometric
    consistency dominate; the aim term breaks ties.  If the runner-up is a
    different physical line within ``ambiguity_margin`` the result is uncertain.
    """
    if not frames:
        return LineSelection(None, (), True, "no frames available for line scoring")
    targets, diagnostics, _representative = _aggregate_targets(
        frames,
        calibration,
        calibration.court,
        max_offset_px=max_offset_px,
        max_angle_deg=max_angle_deg,
        min_span_ratio=min_span_ratio,
        max_centre_distance=max_centre_distance,
    )
    if not targets:
        return LineSelection(
            None,
            (),
            True,
            "no white court-line candidate reached the support gate "
            f"({min_support:.2f}); white paint mask found no boundary line",
            tuple(diagnostics),
        )
    viable = [
        line
        for line in targets
        if line.viable and line.quality >= min_quality and line.support >= min_support
    ]
    scored = sorted(_score_all(targets, max_offset_px), key=lambda line: -line.score)
    if not viable:
        best = max(targets, key=lambda line: line.quality)
        detail = best.rejection or f"support {best.support:.2f} below {min_support:.2f}"
        return LineSelection(
            None,
            tuple(scored),
            True,
            f"strongest painted boundary {best.name} rejected: {detail}",
            tuple(diagnostics),
        )
    viable_scored = [line for line in scored if line.name in {item.name for item in viable}]
    best = viable_scored[0]
    if len(viable_scored) > 1 and viable_scored[1].name != best.name:
        if best.score - viable_scored[1].score < ambiguity_margin:
            return LineSelection(
                None,
                tuple(scored),
                True,
                (
                    f"ambiguous target line: {best.name} (score {best.score:.2f}) "
                    f"vs {viable_scored[1].name} ({viable_scored[1].score:.2f})"
                ),
                tuple(diagnostics),
            )
    reason = (
        f"selected {best.name} (paint quality {best.quality:.2f}, coverage "
        f"{best.support:.2f}, offset {best.offset_px:.1f} px, "
        f"score {best.score:.2f})"
    )
    return LineSelection(best, tuple(scored), False, reason, tuple(diagnostics))


def _line_pairs(
    candidates_a: Sequence[TargetLine],
    candidates_b: Sequence[TargetLine],
    court: CourtSpec,
    max_offset_px: float,
) -> list[tuple[float, str, TargetLine, TargetLine]]:
    from .correspondence import symmetries, transform_line

    width, length = court.width_ft, court.length_ft
    pairs: list[tuple[float, str, TargetLine, TargetLine]] = []
    for name, _fn in symmetries(width, length):
        for la in candidates_a:
            for lb in candidates_b:
                mapped_axis, mapped_value = transform_line(
                    lb.axis, lb.line_value_ft, name, width, length
                )
                if mapped_axis != la.axis or abs(mapped_value - la.line_value_ft) > 0.25:
                    continue
                aim = 1.0 - min(1.0, 0.5 * (la.proximity + lb.proximity))
                quality = min(la.quality, lb.quality)
                offsets = [
                    value for value in (la.offset_px, lb.offset_px) if np.isfinite(value)
                ]
                consistency = (
                    1.0 - min(1.0, max(offsets) / max_offset_px) if offsets else 0.0
                )
                score = 0.50 * quality + 0.25 * aim + 0.25 * consistency
                pairs.append((float(score), name, la, lb))
    return pairs


def select_joint_target_lines(
    calibration_a: CourtCalibration,
    frames_a: Sequence[np.ndarray],
    calibration_b: CourtCalibration,
    frames_b: Sequence[np.ndarray],
    court: CourtSpec,
    min_support: float = 0.50,
    ambiguity_margin: float = 0.04,
    max_paint_offset_px: float = 3.0,
    max_offset_px: float = 6.0,
    max_angle_deg: float = 10.0,
    min_span_ratio: float = 0.40,
    max_centre_distance: float = 0.13,
    min_quality: float = 0.35,
) -> JointLineSelection:
    """Pick the *same physical line* in both views from image evidence.

    A candidate pair is only valid when one camera's line maps onto the
    other's through a symmetry of the rectangular court (identity, mirror x/y
    or 180 deg).  A 90 deg rotation would map a 20 x 44 ft rectangle onto a
    44 x 20 ft one and is therefore not a self-symmetry; it is never used.
    Among valid pairs the joint paint quality, geometric consistency and the
    aim (both operators point at the target) rank them.  Pairs that are close
    in score but name different physical lines are uncertain.
    """
    if not frames_a or not frames_b:
        return JointLineSelection(
            None, None, "none", True, "no frames available for line scoring"
        )
    targets_a, diagnostics_a, representative_a = _aggregate_targets(
        frames_a,
        calibration_a,
        court,
        max_offset_px=max_offset_px,
        max_angle_deg=max_angle_deg,
        min_span_ratio=min_span_ratio,
        max_centre_distance=max_centre_distance,
    )
    targets_b, diagnostics_b, representative_b = _aggregate_targets(
        frames_b,
        calibration_b,
        court,
        max_offset_px=max_offset_px,
        max_angle_deg=max_angle_deg,
        min_span_ratio=min_span_ratio,
        max_centre_distance=max_centre_distance,
    )
    scored_a = _score_all(targets_a, max_offset_px)
    scored_b = _score_all(targets_b, max_offset_px)
    viable_a = [
        line
        for line in scored_a
        if line.viable and line.quality >= min_quality and line.support >= min_support
    ]
    viable_b = [
        line
        for line in scored_b
        if line.viable and line.quality >= min_quality and line.support >= min_support
    ]
    if not viable_a or not viable_b:
        return JointLineSelection(
            None,
            None,
            "none",
            True,
            "painted target line below "
            f"{min_support:.2f} support or paint-quality gate in "
            + ("both" if not viable_a and not viable_b else "one")
            + " view (detected "
            f"{len(targets_a)}/{len(targets_b)} boundary candidates)",
            candidates_a=tuple(scored_a),
            candidates_b=tuple(scored_b),
            observed_a=tuple(diagnostics_a),
            observed_b=tuple(diagnostics_b),
        )
    pairs = sorted(
        _line_pairs(viable_a, viable_b, court, max_offset_px),
        key=lambda item: -item[0],
    )
    if not pairs:
        return JointLineSelection(
            None,
            None,
            "none",
            True,
            "no court symmetry maps a painted line in one view onto a line in the other",
            candidates_a=tuple(scored_a),
            candidates_b=tuple(scored_b),
            observed_a=tuple(diagnostics_a),
            observed_b=tuple(diagnostics_b),
        )
    score, symmetry, best_a, best_b = pairs[0]
    for alt_score, _alt_sym, alt_a, alt_b in pairs[1:]:
        if alt_a.name == best_a.name and alt_b.name == best_b.name:
            continue
        if score - alt_score < ambiguity_margin:
            return JointLineSelection(
                None,
                None,
                "none",
                True,
                (
                    f"ambiguous target line: {best_a.name}/{best_b.name} (score "
                    f"{score:.2f}) vs {alt_a.name}/{alt_b.name} ({alt_score:.2f})"
                ),
                candidates_a=tuple(scored_a),
                candidates_b=tuple(scored_b),
                observed_a=tuple(diagnostics_a),
                observed_b=tuple(diagnostics_b),
                score_a=score,
                score_b=alt_score,
            )
    mask_a = paint_line_mask(representative_a)
    mask_b = paint_line_mask(representative_b)
    offset_a, _ = line_paint_offset_px(mask_a, best_a.pixel_p0, best_a.pixel_p1)
    offset_b, _ = line_paint_offset_px(mask_b, best_b.pixel_p0, best_b.pixel_p1)
    for camera, offset in (("camera1", offset_a), ("camera2", offset_b)):
        if abs(offset) > float(max_paint_offset_px):
            return JointLineSelection(
                best_a,
                best_b,
                symmetry,
                True,
                (
                    f"{camera} calibrated line is {offset:+.0f} px from the painted "
                    f"line (limit {max_paint_offset_px:.0f} px); calibration and "
                    "paint disagree"
                ),
                offset_a,
                offset_b,
                tuple(scored_a),
                tuple(scored_b),
                tuple(diagnostics_a),
                tuple(diagnostics_b),
                score,
            )
    return JointLineSelection(
        best_a,
        best_b,
        symmetry,
        False,
        (
            f"same physical line via {symmetry}: {best_a.name} / {best_b.name} "
            f"(quality {best_a.quality:.2f}/{best_b.quality:.2f}, coverage "
            f"{best_a.support:.2f}/{best_b.support:.2f}, offsets "
            f"{offset_a:+.0f}/{offset_b:+.0f} px)"
        ),
        offset_a,
        offset_b,
        tuple(scored_a),
        tuple(scored_b),
        tuple(diagnostics_a),
        tuple(diagnostics_b),
        score,
    )


# ---------------------------------------------------------------------------
# paint-support helpers kept for calibration / offset checks
# ---------------------------------------------------------------------------
def _support_from_mask(
    mask: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    samples: int = 120,
    half_width_px: int = 2,
) -> float:
    height, width = mask.shape[:2]
    ts = np.linspace(0.15, 0.85, samples)
    xs = p0[0] + (p1[0] - p0[0]) * ts
    ys = p0[1] + (p1[1] - p0[1]) * ts
    xs = np.round(xs).astype(int)
    ys = np.round(ys).astype(int)
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if not np.any(inside):
        return 0.0
    xs, ys = xs[inside], ys[inside]
    hits = np.zeros(xs.shape[0], dtype=bool)
    for dx in range(-half_width_px, half_width_px + 1):
        for dy in range(-half_width_px, half_width_px + 1):
            if dx == 0 and dy == 0:
                hits |= mask[ys, xs].astype(bool)
                continue
            x = np.clip(xs + dx, 0, width - 1)
            y = np.clip(ys + dy, 0, height - 1)
            hits |= mask[y, x].astype(bool)
    return float(np.mean(hits))


def line_paint_offset_px(
    mask: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    search_px: int = 4,
    samples: int = 120,
) -> tuple[float, float]:
    """Perpendicular distance (px) from a projected line to the painted line.

    The calibrated line is shifted by ``d`` pixels perpendicular to its own
    direction; the shift with the strongest white-paint support is the paint
    centre.  A large offset means the calibration does not agree with the
    paint the referee is judging, which must be rejected rather than used.
    """
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    norm = float(np.hypot(dx, dy)) or 1.0
    nx, ny = -dy / norm, dx / norm
    offsets = np.arange(-int(search_px), int(search_px) + 1, dtype=np.float64)
    supports = np.zeros_like(offsets)
    for index, offset in enumerate(offsets):
        shifted0 = (p0[0] + nx * offset, p0[1] + ny * offset)
        shifted1 = (p1[0] + nx * offset, p1[1] + ny * offset)
        supports[index] = _support_from_mask(
            mask, shifted0, shifted1, samples=samples, half_width_px=1
        )
    total = float(np.sum(supports))
    if total <= 1e-9:
        return 0.0, 0.0
    return float(np.dot(offsets, supports) / total), float(np.max(supports))


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------
def draw_line_diagnostics(
    frame: np.ndarray,
    observed: Sequence[ObservedLine],
    target: Optional[TargetLine] = None,
    title: str = "",
) -> np.ndarray:
    """Overlay every detected candidate, rejected candidates and the target."""
    out = frame.copy()
    for line in observed:
        colour = (0, 200, 0) if line.viable else (0, 0, 220)
        cv2.line(
            out,
            (int(round(line.p0[0])), int(round(line.p0[1]))),
            (int(round(line.p1[0])), int(round(line.p1[1]))),
            colour,
            2,
            cv2.LINE_AA,
        )
        mid_x = int(round(0.5 * (line.p0[0] + line.p1[0])))
        mid_y = int(round(0.5 * (line.p0[1] + line.p1[1])))
        label = f"{line.name or 'unmatched'} q={line.quality:.2f} cov={line.coverage:.2f}"
        if line.rejection:
            label += " | " + line.rejection
        cv2.putText(
            out,
            label[:70],
            (max(2, mid_x + 6), max(14, mid_y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            colour,
            1,
            cv2.LINE_AA,
        )
    if target is not None:
        cv2.line(
            out,
            (int(round(target.observed_p0[0])), int(round(target.observed_p0[1]))),
            (int(round(target.observed_p1[0])), int(round(target.observed_p1[1]))),
            (0, 255, 255),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"TARGET {target.name} score={target.score:.2f}",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    if title:
        cv2.putText(
            out,
            title,
            (12, out.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out

"""Detect the painted *boundary* of a pickleball court in an image.

The detector builds a quadrilateral from four long white line segments:

* all Hough segments are merged into infinite lines; the longest lines are kept;
* every four-line combination is split into two pairs of opposite sides;
* the four pairwise intersections become the candidate corners;
* candidates are scored by how much of each side lies on white paint, by how
  much of the painted line network the quad contains, and by how well a pinhole
  homography from the quad predicts the painted *centre service line*.

The centre-line check is what separates the full 20 x 44 ft boundary from
plausible-looking interior rectangles such as one half of the court split by
the centre line.  Kitchen lines are deliberately *not* required: on broadcast
courts they are frequently dark, logo-covered or outside the white-paint mask,
while the centre service line is long, straight and reliably painted.

This is a classical fallback/initialiser for cameras without a saved or
segmentation-derived calibration.  It assumes an end-view where the image is
dominated by the 20 ft width and the centre line runs roughly towards the
camera; a 90 degree side view, a court cropped by the frame, or a missing
centre line is reported as "no court" rather than guessed.  Verify the corners
with ``tools/calibrate_court.py`` before relying on IN/OUT calls.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..geometry.court_geometry import CourtSpec
from ..geometry.perspective_transform import (
    homography_from_points,
    is_convex,
    order_quad,
    polygon_area,
)

_MAX_LINES = 26
_MIN_CROSS_ANGLE = math.radians(25.0)
_MERGE_ANGLE = math.radians(3.0)
_MERGE_DISTANCE_PX = 8.0
_SUPPORT_SAMPLES = 33
_CENTRELINE_SAMPLES = 30


@dataclass
class CourtLineDetection:
    corners_px: Optional[np.ndarray]
    score: float = 0.0
    method: str = "none"
    line_segments: int = 0
    line_pixel_fraction: float = 0.0
    mask: Optional[np.ndarray] = field(default=None, repr=False)
    edge_support: float = 0.0
    centerline_alignment: float = 0.0
    containment: float = 0.0
    candidate_count: int = 0

    @property
    def found(self) -> bool:
        return self.corners_px is not None


def _canonical(a: float, b: float, c: float) -> tuple[float, float, float]:
    if a < 0 or (abs(a) < 1e-12 and b < 0):
        return -a, -b, -c
    return a, b, c


def _line_of_segment(x1: float, y1: float, x2: float, y2: float):
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    a, b = dy / length, -dx / length
    c = (dx * y1 - dy * x1) / length
    a, b, c = _canonical(a, b, c)
    return a, b, c, length


def _point_line_distance(x: float, y: float, line) -> float:
    return abs(line[0] * x + line[1] * y + line[2])


class CourtBoundaryDetector:
    """Find the outer painted court boundary as a quadrilateral."""

    def __init__(
        self,
        saturation_max: int = 110,
        value_min: int = 110,
        min_area_fraction: float = 0.06,
        max_area_fraction: float = 0.92,
        hough_threshold: int = 40,
        min_line_fraction: float = 0.06,
        max_lines: int = _MAX_LINES,
        min_quad_support: float = 0.60,
        min_centerline_alignment: float = 0.65,
    ) -> None:
        self.saturation_max = int(saturation_max)
        self.value_min = int(value_min)
        self.min_area_fraction = float(min_area_fraction)
        self.max_area_fraction = float(max_area_fraction)
        self.hough_threshold = int(hough_threshold)
        self.min_line_fraction = float(min_line_fraction)
        self.max_lines = max(4, int(max_lines))
        self.min_quad_support = float(min_quad_support)
        self.min_centerline_alignment = float(min_centerline_alignment)

    # -- white line segmentation ------------------------------------------
    def white_line_mask(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        # Bright relative to the local surroundings -> adaptive threshold.
        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            41,
            -12,
        )
        low_sat = (sat < self.saturation_max).astype(np.uint8) * 255
        bright = (val > self.value_min).astype(np.uint8) * 255
        mask = cv2.bitwise_and(adaptive, cv2.bitwise_and(low_sat, bright))
        # Remove isolated speckle while keeping thin lines.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return mask

    def detect_segments(self, mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape[:2]
        diag = float(np.hypot(w, h))
        lines = cv2.HoughLinesP(
            mask,
            rho=1,
            theta=np.pi / 180.0,
            threshold=self.hough_threshold,
            minLineLength=max(20, int(self.min_line_fraction * diag)),
            maxLineGap=max(8, int(0.025 * diag)),
        )
        if lines is None:
            return np.zeros((0, 4), dtype=np.int32)
        return lines.reshape(-1, 4)

    # -- line merging ------------------------------------------------------
    def _merged_lines(self, segments: np.ndarray, diag: float) -> list[list]:
        entries = []
        for x1, y1, x2, y2 in segments:
            line = _line_of_segment(float(x1), float(y1), float(x2), float(y2))
            if line is None:
                continue
            a, b, c, length = line
            entries.append([a, b, c, length, (float(x1), float(y1), float(x2), float(y2))])
        entries.sort(key=lambda item: item[3], reverse=True)
        merged: list[list] = []
        cos_merge = math.cos(_MERGE_ANGLE)
        for entry in entries:
            (x1, y1, x2, y2) = entry[4]
            for target in merged:
                if abs(target[0] * entry[0] + target[1] * entry[1]) < cos_merge:
                    continue
                if (
                    _point_line_distance(x1, y1, target) <= _MERGE_DISTANCE_PX
                    and _point_line_distance(x2, y2, target) <= _MERGE_DISTANCE_PX
                ):
                    target[3] += entry[3]
                    break
            else:
                merged.append(entry)
        minimum = max(0.08, self.min_line_fraction) * diag
        usable = [line for line in merged if line[3] >= minimum]
        usable.sort(key=lambda item: item[3], reverse=True)
        return usable[: self.max_lines]

    # -- candidate scoring -------------------------------------------------
    def _edge_support(self, quad: np.ndarray, dilated: np.ndarray) -> float:
        h, w = dilated.shape[:2]
        ts = np.linspace(0.03, 0.97, _SUPPORT_SAMPLES)
        hits = total = 0
        for index in range(4):
            start, end = quad[index], quad[(index + 1) % 4]
            xs = np.round(start[0] + ts * (end[0] - start[0])).astype(np.int64)
            ys = np.round(start[1] + ts * (end[1] - start[1])).astype(np.int64)
            valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            total += int(valid.sum())
            hits += int(np.count_nonzero(dilated[ys[valid], xs[valid]]))
        return hits / max(1, total)

    def _corner_support(self, quad: np.ndarray, mask: np.ndarray) -> float:
        h, w = mask.shape[:2]
        hits = 0
        for x, y in quad:
            xi, yi = int(round(x)), int(round(y))
            x0, x1 = max(0, xi - 5), min(w, xi + 6)
            y0, y1 = max(0, yi - 5), min(h, yi + 6)
            if x0 < x1 and y0 < y1 and np.count_nonzero(mask[y0:y1, x0:x1]) >= 4:
                hits += 1
        return hits / 4.0

    def _containment(self, quad: np.ndarray, mask: np.ndarray) -> float:
        total = int(np.count_nonzero(mask))
        if total == 0:
            return 0.0
        canvas = np.zeros_like(mask)
        cv2.fillPoly(canvas, [np.round(quad).astype(np.int32)], 255)
        return float(np.count_nonzero(cv2.bitwise_and(mask, canvas))) / float(total)

    @staticmethod
    def _opposite_sides_cross_inside(quad: np.ndarray, first, second) -> bool:
        """True when two asserted opposite sides meet inside the quad.

        Perspective can make a court's opposite sidelines converge at a
        vanishing point close to the image, so their angle is a poor test.
        What must never happen is the two lines crossing between the corners.
        """
        denominator = first[0] * second[1] - second[0] * first[1]
        if abs(denominator) < 1e-6:
            return False
        x = (first[1] * second[2] - second[1] * first[2]) / denominator
        y = (first[2] * second[0] - second[2] * first[0]) / denominator
        contour = np.asarray(quad, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.pointPolygonTest(contour, (float(x), float(y)), False) > 0

    def _centerline_alignment(self, quad: np.ndarray, wide_mask: np.ndarray) -> float:
        """Fraction of the model centre service line that lands on white paint.

        The quad is interpreted as a 20 x 44 ft end view: world y runs from the
        far baseline to the near baseline, x = 10 ft is the centre service line
        and is painted only between each baseline and its kitchen line.
        """
        court = CourtSpec()
        world = np.asarray(court.corners, dtype=np.float64)
        try:
            homography = homography_from_points(world, np.asarray(quad, dtype=np.float64))
        except (cv2.error, np.linalg.LinAlgError):
            return 0.0
        half = court.length_ft / 2.0
        kitchen = 7.0
        ys = np.concatenate(
            [
                np.linspace(0.5, half - kitchen - 0.5, _CENTRELINE_SAMPLES // 2),
                np.linspace(half + kitchen + 0.5, court.length_ft - 0.5, _CENTRELINE_SAMPLES // 2),
            ]
        )
        points = np.column_stack([np.full(ys.shape, court.width_ft / 2.0), ys])
        homogeneous = np.hstack([points, np.ones((len(points), 1))]) @ homography.T
        with np.errstate(divide="ignore", invalid="ignore"):
            mapped = homogeneous[:, :2] / homogeneous[:, 2:3]
        h, w = wide_mask.shape[:2]
        hits = total = 0
        for x, y in mapped:
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            if not (0 <= x < w and 0 <= y < h):
                continue
            total += 1
            if wide_mask[int(round(y)), int(round(x))] > 0:
                hits += 1
        return hits / max(1, total)

    # -- main entry point --------------------------------------------------
    def detect(self, frame: np.ndarray) -> CourtLineDetection:
        if frame is None or frame.ndim != 3:
            return CourtLineDetection(None, method="invalid-frame")
        h, w = frame.shape[:2]
        frame_area = float(h * w)
        diag = float(math.hypot(w, h))
        mask = self.white_line_mask(frame)
        line_fraction = float(np.count_nonzero(mask)) / frame_area
        segments = self.detect_segments(mask)

        if line_fraction < 0.0015 or line_fraction > 0.6:
            return CourtLineDetection(
                None,
                method="insufficient-lines",
                line_segments=int(len(segments)),
                line_pixel_fraction=line_fraction,
                mask=mask,
            )

        lines = self._merged_lines(segments, diag)
        if len(lines) < 4:
            return CourtLineDetection(
                None,
                method="no-quadrilateral",
                line_segments=int(len(segments)),
                line_pixel_fraction=line_fraction,
                mask=mask,
            )

        normals = np.array([[line[0], line[1]] for line in lines], dtype=np.float64)
        directions = np.column_stack([normals[:, 1], -normals[:, 0]])
        pairwise = np.arccos(np.clip(np.abs(directions @ directions.T), 0.0, 1.0))

        dilated = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        wide = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        margin_x, margin_y = 0.02 * w, 0.02 * h
        min_side = 0.10 * diag

        candidates: list[tuple[float, float, np.ndarray]] = []
        for combo in itertools.combinations(range(len(lines)), 4):
            for side_a, side_b in (
                ((combo[0], combo[1]), (combo[2], combo[3])),
                ((combo[0], combo[2]), (combo[1], combo[3])),
                ((combo[0], combo[3]), (combo[1], combo[2])),
            ):
                (a0, a1), (b0, b1) = side_a, side_b
                if min(
                    pairwise[a0, b0],
                    pairwise[a0, b1],
                    pairwise[a1, b0],
                    pairwise[a1, b1],
                ) < _MIN_CROSS_ANGLE:
                    continue
                corners = []
                valid = True
                for first, second in ((a0, b0), (a0, b1), (a1, b0), (a1, b1)):
                    la, lb = lines[first], lines[second]
                    denominator = la[0] * lb[1] - lb[0] * la[1]
                    if abs(denominator) < 1e-4:
                        valid = False
                        break
                    x = (la[1] * lb[2] - lb[1] * la[2]) / denominator
                    y = (la[2] * lb[0] - lb[2] * la[0]) / denominator
                    if not (-margin_x <= x <= w + margin_x and -margin_y <= y <= h + margin_y):
                        valid = False
                        break
                    corners.append((x, y))
                if not valid:
                    continue
                quad = order_quad(np.array(corners, dtype=np.float64))
                if not is_convex(quad):
                    continue
                if self._opposite_sides_cross_inside(quad, lines[a0], lines[a1]):
                    continue
                if self._opposite_sides_cross_inside(quad, lines[b0], lines[b1]):
                    continue
                area_fraction = polygon_area(quad) / frame_area
                if not (self.min_area_fraction <= area_fraction <= self.max_area_fraction):
                    continue
                sides = [
                    float(np.linalg.norm(quad[(index + 1) % 4] - quad[index]))
                    for index in range(4)
                ]
                if min(sides) < min_side:
                    continue
                support = self._edge_support(quad, dilated)
                if support < 0.55:
                    continue
                candidates.append((support, area_fraction, quad))

        if not candidates:
            return CourtLineDetection(
                None,
                method="no-quadrilateral",
                line_segments=int(len(segments)),
                line_pixel_fraction=line_fraction,
                mask=mask,
            )

        candidates.sort(key=lambda item: item[0] * min(1.0, item[1] / 0.25), reverse=True)
        best = None
        best_score = -1.0
        best_diagnostics = (0.0, 0.0, 0.0)
        for support, area_fraction, quad in candidates[:60]:
            centerline = self._centerline_alignment(quad, wide)
            if centerline < self.min_centerline_alignment or support < self.min_quad_support:
                continue
            containment = self._containment(quad, mask)
            corner = self._corner_support(quad, mask)
            score = (
                0.40 * centerline
                + 0.25 * support
                + 0.12 * containment
                + 0.10 * corner
                + 0.13 * min(1.0, area_fraction / 0.30)
            )
            if score > best_score:
                best_score = score
                best = quad
                best_diagnostics = (support, centerline, containment)

        if best is None:
            return CourtLineDetection(
                None,
                method="no-valid-court",
                line_segments=int(len(segments)),
                line_pixel_fraction=line_fraction,
                mask=mask,
                candidate_count=len(candidates),
            )
        support, centerline, containment = best_diagnostics
        return CourtLineDetection(
            corners_px=best,
            score=float(best_score),
            method="line-family",
            line_segments=int(len(segments)),
            line_pixel_fraction=line_fraction,
            mask=mask,
            edge_support=float(support),
            centerline_alignment=float(centerline),
            containment=float(containment),
            candidate_count=len(candidates),
        )


@dataclass
class BoundaryStability:
    corners_px: Optional[np.ndarray]
    stable: bool
    hits: int
    jitter_px: float


class TemporalBoundaryTracker:
    """Smooth boundary detections over time and report when they are stable."""

    def __init__(self, window: int = 8, min_hits: int = 4, max_jitter_px: float = 20.0) -> None:
        self.window = int(window)
        self.min_hits = int(min_hits)
        self.max_jitter_px = float(max_jitter_px)
        self._history: deque[np.ndarray] = deque(maxlen=self.window)

    def reset(self) -> None:
        self._history.clear()

    def update(self, detection: CourtLineDetection) -> BoundaryStability:
        if not detection.found:
            return BoundaryStability(self.median(), False, 0, float("inf"))
        corners = order_quad(detection.corners_px)
        if self._history:
            reference = np.mean(np.stack(list(self._history)), axis=0)
            jitter = float(np.mean(np.linalg.norm(corners - reference, axis=1)))
            if jitter > self.max_jitter_px:
                # The view jumped (camera moved); restart the estimate.
                self._history.clear()
        self._history.append(corners)
        median = self.median()
        stack = np.stack(list(self._history))
        jitter = float(np.mean(np.linalg.norm(stack - stack.mean(axis=0), axis=2)))
        stable = len(self._history) >= self.min_hits and jitter <= self.max_jitter_px
        return BoundaryStability(median, stable, len(self._history), jitter)

    def median(self) -> Optional[np.ndarray]:
        if not self._history:
            return None
        return np.median(np.stack(list(self._history)), axis=0)

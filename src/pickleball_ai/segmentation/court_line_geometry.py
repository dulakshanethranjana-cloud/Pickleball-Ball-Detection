"""Turn court-line segmentation masks into validated court geometry.

The estimator fits straight lines to the detected outer boundary, intersects
them into four corners, then uses the interior lines (kitchen, centre) to pick
the correct court rotation and to decide whether the geometry is trustworthy.
Any doubt is reported as ``reliable=False``; callers must then fall back to a
verified calibration or return UNCERTAIN instead of an IN/OUT decision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..calibration.court_calibration import CourtCalibration
from ..geometry.court_geometry import CourtSpec
from ..geometry.perspective_transform import (
    apply_homography,
    homography_from_points,
    is_convex,
    order_quad,
    point_to_segment_distance,
    polygon_area,
)
from .court_line_segmenter import COURT_LINE_CLASSES, CourtLineSegmentation, LinePrediction

_SAMPLE_LIMIT = 60
_KITCHEN_FROM_NET_FT = 7.0


@dataclass
class CourtLineGeometry:
    corners_px: Optional[np.ndarray] = None
    homography_court_to_img: Optional[np.ndarray] = None
    homography_img_to_court: Optional[np.ndarray] = None
    reliable: bool = False
    reasons: list[str] = field(default_factory=list)
    confidence: float = 0.0
    line_alignment_px: float = float("inf")
    internal_line_error_ft: float = float("nan")
    used_fallback: bool = False
    rotation_degrees: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    image_shape: tuple[int, int] = (0, 0)

    def to_calibration(
        self,
        court: Optional[CourtSpec] = None,
        name: str = "camera",
        intrinsics=None,
    ) -> CourtCalibration:
        if self.corners_px is None:
            raise ValueError("cannot build a calibration without corners")
        calibration = CourtCalibration.from_corners(
            self.corners_px,
            court=court or CourtSpec(),
            intrinsics=intrinsics,
            name=name,
            source="court-segmentation",
            assume_ordered=True,
        )
        calibration.metadata["segmentation"] = self.as_dict()
        return calibration

    def as_dict(self) -> dict:
        return {
            "reliable": bool(self.reliable),
            "confidence": round(float(self.confidence), 4),
            "reasons": list(self.reasons),
            "line_alignment_px": None
            if not math.isfinite(self.line_alignment_px)
            else round(float(self.line_alignment_px), 2),
            "internal_line_error_ft": None
            if not math.isfinite(self.internal_line_error_ft)
            else round(float(self.internal_line_error_ft), 3),
            "used_fallback": bool(self.used_fallback),
            "rotation_degrees": int(self.rotation_degrees),
            "class_counts": dict(self.class_counts),
            "corners_px": None
            if self.corners_px is None
            else [[round(float(x), 2), round(float(y), 2)] for x, y in self.corners_px],
            "image_shape": list(self.image_shape),
        }

    def project_court_point(self, x: float, y: float) -> Optional[tuple[float, float]]:
        if self.homography_court_to_img is None:
            return None
        point = apply_homography(self.homography_court_to_img, [(x, y)])[0]
        return float(point[0]), float(point[1])


@dataclass
class _FittedLine:
    point: np.ndarray
    direction: np.ndarray
    confidence: float
    points: np.ndarray

    def perpendicular_distance(self, other: "_FittedLine") -> float:
        normal = np.array([-self.direction[1], self.direction[0]])
        return abs(float((other.point - self.point) @ normal))


@dataclass
class _RotationOption:
    rotation_degrees: int
    corners: np.ndarray
    homography: np.ndarray
    inverse: np.ndarray
    score: float
    internal_error: float
    alignment_px: float


def _fit_line(points: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)
    direction = np.array([float(vx), float(vy)])
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return None
    return np.array([float(x0), float(y0)]), direction / norm


def _prediction_points(prediction: LinePrediction) -> Optional[np.ndarray]:
    if prediction.polygon is None or len(prediction.polygon) < 3:
        return None
    polygon = np.asarray(prediction.polygon, dtype=np.float64).reshape(-1, 2)
    # Vertices alone only describe a band's corners, which hides where a line
    # sits along its length.  Resample the outline so axis checks see the line.
    closed = np.vstack([polygon, polygon[0]])
    samples: list[np.ndarray] = []
    for start, end in zip(closed[:-1], closed[1:]):
        # Sample by arc length so a thin band's short end caps do not dominate.
        count = int(np.clip(round(float(np.linalg.norm(end - start)) / 4.0), 1, 33))
        for t in np.linspace(0.0, 1.0, count, endpoint=False):
            samples.append(start + t * (end - start))
    points = np.asarray(samples, dtype=np.float64)
    if len(points) > _SAMPLE_LIMIT:
        points = points[:: max(1, len(points) // _SAMPLE_LIMIT)]
    return points


def _group_lines(
    predictions: list[LinePrediction], diagonal: float, min_confidence: float
) -> list[_FittedLine]:
    usable = [
        prediction
        for prediction in predictions
        if prediction.confidence >= min_confidence and _prediction_points(prediction) is not None
    ]
    usable.sort(key=lambda item: item.confidence, reverse=True)
    groups: list[list[np.ndarray]] = []
    group_conf: list[float] = []
    group_lines: list[_FittedLine] = []
    for prediction in usable:
        points = _prediction_points(prediction)
        assert points is not None
        fit = _fit_line(points)
        if fit is None:
            continue
        candidate = _FittedLine(fit[0], fit[1], prediction.confidence, points)
        merged = False
        for index, line in enumerate(group_lines):
            same_direction = abs(float(candidate.direction @ line.direction)) > math.cos(
                math.radians(10)
            )
            if same_direction and candidate.perpendicular_distance(line) <= 0.015 * diagonal:
                groups[index].append(points)
                group_conf[index] = max(group_conf[index], prediction.confidence)
                merged = True
                break
        if not merged:
            groups.append([points])
            group_conf.append(prediction.confidence)
            group_lines.append(candidate)
    fitted: list[_FittedLine] = []
    for points_list, confidence in zip(groups, group_conf):
        points = np.vstack(points_list)
        fit = _fit_line(points)
        if fit is None:
            continue
        fitted.append(_FittedLine(fit[0], fit[1], confidence, points))
    fitted.sort(key=lambda line: (line.confidence, len(line.points)), reverse=True)
    return fitted[:2]


def _intersect(line_a: _FittedLine, line_b: _FittedLine) -> Optional[np.ndarray]:
    denom = line_a.direction[0] * line_b.direction[1] - line_a.direction[1] * line_b.direction[0]
    if abs(denom) < 1e-12:
        return None
    delta = line_b.point - line_a.point
    t = (delta[0] * line_b.direction[1] - delta[1] * line_b.direction[0]) / denom
    return line_a.point + t * line_a.direction


def _fallback_quad(segmentation: CourtLineSegmentation) -> Optional[np.ndarray]:
    masks = [
        segmentation.class_masks[class_id]
        for class_id in (0, 1)
        if class_id in segmentation.class_masks
    ]
    if not masks:
        masks = list(segmentation.class_masks.values())
    if not masks:
        for prediction in segmentation.lines:
            if prediction.polygon is None:
                continue
            mask = np.zeros(segmentation.image_shape, dtype=np.uint8)
            cv2.fillPoly(mask, [prediction.polygon.astype(np.int32)], 255)
            masks.append(mask)
    if not masks:
        return None
    union = np.zeros_like(masks[0])
    for mask in masks:
        union = np.maximum(union, mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(union, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    perimeter = cv2.arcLength(hull, True)
    for fraction in (0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1):
        approx = cv2.approxPolyDP(hull, fraction * perimeter, True)
        if len(approx) == 4 and is_convex(approx.reshape(4, 2)):
            return order_quad(approx.reshape(4, 2).astype(np.float64))
    rect = cv2.minAreaRect(hull)
    if rect[1][0] < 5 or rect[1][1] < 5:
        return None
    return order_quad(cv2.boxPoints(rect).astype(np.float64))


def _sample_court_points(
    predictions: list[LinePrediction], homography_img_to_court: np.ndarray
) -> np.ndarray:
    samples: list[np.ndarray] = []
    for prediction in predictions:
        points = _prediction_points(prediction)
        if points is None:
            continue
        try:
            samples.append(apply_homography(homography_img_to_court, points))
        except ValueError:
            continue
    if not samples:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(samples)


def _kitchen_positions(court: CourtSpec) -> tuple[float, float]:
    return (
        court.length_ft / 2 - _KITCHEN_FROM_NET_FT,
        court.length_ft / 2 + _KITCHEN_FROM_NET_FT,
    )


def _axis_errors(samples: dict[int, np.ndarray], court: CourtSpec) -> tuple[float, float]:
    """Sum of median distance (ft) to expected line positions per class."""

    width, length = court.width_ft, court.length_ft
    kitchen_a, kitchen_b = _kitchen_positions(court)
    total = 0.0
    count = 0
    internal_terms: list[float] = []
    for class_id in (0, 1, 2, 3):
        points = samples.get(class_id)
        if points is None or len(points) == 0:
            continue
        x, y = points[:, 0], points[:, 1]
        if class_id == 0:
            term = float(np.median(np.minimum(np.abs(y), np.abs(y - length))))
        elif class_id == 1:
            term = float(np.median(np.minimum(np.abs(x), np.abs(x - width))))
        elif class_id == 2:
            term = float(np.median(np.minimum(np.abs(y - kitchen_a), np.abs(y - kitchen_b))))
            internal_terms.append(term)
        else:
            term = float(np.median(np.abs(x - width / 2.0)))
            internal_terms.append(term)
        total += term
        count += 1
    internal = float(np.median(internal_terms)) if internal_terms else float("nan")
    score = total / count if count else float("inf")
    return score, internal


def _model_segments(court: CourtSpec) -> dict[int, list[tuple[tuple[float, float], tuple[float, float]]]]:
    width, length = court.width_ft, court.length_ft
    kitchen_a, kitchen_b = _kitchen_positions(court)
    return {
        0: [((0.0, 0.0), (width, 0.0)), ((0.0, length), (width, length))],
        1: [((0.0, 0.0), (0.0, length)), ((width, 0.0), (width, length))],
        2: [((0.0, kitchen_a), (width, kitchen_a)), ((0.0, kitchen_b), (width, kitchen_b))],
        3: [
            ((width / 2, 0.0), (width / 2, kitchen_a)),
            ((width / 2, kitchen_b), (width / 2, length)),
        ],
    }


def _alignment_px(
    segmentation: CourtLineSegmentation,
    homography_court_to_img: np.ndarray,
    court: CourtSpec,
) -> float:
    segments = _model_segments(court)
    errors: list[float] = []
    for prediction in segmentation.lines:
        if prediction.class_id not in segments:
            continue
        points = _prediction_points(prediction)
        if points is None:
            continue
        centroid = points.mean(axis=0)
        best = float("inf")
        for start, end in segments[prediction.class_id]:
            projected = apply_homography(homography_court_to_img, [start, end])
            best = min(
                best,
                point_to_segment_distance(
                    float(centroid[0]),
                    float(centroid[1]),
                    float(projected[0][0]),
                    float(projected[0][1]),
                    float(projected[1][0]),
                    float(projected[1][1]),
                ),
            )
        if math.isfinite(best):
            errors.append(best)
    return float(np.median(errors)) if errors else float("inf")


class CourtLineGeometryEstimator:
    """Fits and validates a court homography from segmentation masks."""

    def __init__(
        self,
        min_confidence: float = 0.35,
        max_alignment_fraction: float = 0.025,
        max_internal_error_ft: float = 1.0,
        min_area_fraction: float = 0.01,
        max_area_fraction: float = 0.99,
        require_internal: bool = True,
    ) -> None:
        self.min_confidence = float(min_confidence)
        self.max_alignment_fraction = float(max_alignment_fraction)
        self.max_internal_error_ft = float(max_internal_error_ft)
        self.min_area_fraction = float(min_area_fraction)
        self.max_area_fraction = float(max_area_fraction)
        self.require_internal = bool(require_internal)

    def estimate(
        self,
        segmentation: CourtLineSegmentation,
        court: Optional[CourtSpec] = None,
        frame_shape: Optional[tuple[int, int]] = None,
    ) -> CourtLineGeometry:
        court = court or CourtSpec()
        shape = frame_shape or segmentation.image_shape
        height, width = shape[:2]
        geometry = CourtLineGeometry(image_shape=(int(height), int(width)))
        geometry.class_counts = segmentation.counts()
        reasons = geometry.reasons

        if segmentation.empty:
            reasons.append("no court lines detected")
            return geometry
        if width <= 0 or height <= 0:
            reasons.append("invalid frame size")
            return geometry
        diagonal = float(math.hypot(width, height))

        baselines = _group_lines(segmentation.by_class(0), diagonal, self.min_confidence)
        sidelines = _group_lines(segmentation.by_class(1), diagonal, self.min_confidence)
        if len(baselines) < 2 or len(sidelines) < 2:
            quad = _fallback_quad(segmentation)
            geometry.used_fallback = True
            reasons.append("outer lines incomplete; used fallback quadrilateral")
            if quad is None or not self._quad_sane(quad, width, height):
                reasons.append("could not build a plausible court quadrilateral")
                return geometry
            ordered = order_quad(quad)
            try:
                court_to_img = homography_from_points(
                    np.asarray(court.corners, dtype=np.float64), ordered
                )
                img_to_court = np.linalg.inv(court_to_img)
            except (ValueError, np.linalg.LinAlgError):
                reasons.append("degenerate homography")
                return geometry
            internal = self._internal_error(segmentation, img_to_court, court)
            alignment = _alignment_px(segmentation, court_to_img, court)
            rotation = 0
        else:
            options = self._rotation_options(
                np.asarray(
                    [
                        point
                        for base in baselines
                        for side in sidelines
                        for point in [_intersect(base, side)]
                        if point is not None
                    ],
                    dtype=np.float64,
                ),
                segmentation,
                court,
            )
            if len(options) < 4:
                reasons.append("boundary lines neither intersect nor stay parallel")
                return geometry
            finite = [option for option in options if math.isfinite(option.score)]
            if not finite:
                reasons.append("no consistent court rotation")
                return geometry
            best = min(finite, key=lambda option: (round(option.score, 6), option.rotation_degrees))
            best_index = options.index(best)
            if self._rotation_ambiguous(options, best_index):
                reasons.append("court rotation is ambiguous")
            ordered = best.corners
            court_to_img = best.homography
            img_to_court = best.inverse
            internal = best.internal_error
            alignment = best.alignment_px
            rotation = best.rotation_degrees

        if not self._quad_sane(ordered, width, height):
            reasons.append("court corners are not plausible")
            return geometry
        area_fraction = polygon_area(ordered) / float(width * height)
        if not self.min_area_fraction <= area_fraction <= self.max_area_fraction:
            reasons.append("court occupies an implausible share of the frame")
            return geometry

        geometry.corners_px = ordered
        geometry.homography_court_to_img = court_to_img
        geometry.homography_img_to_court = img_to_court
        geometry.rotation_degrees = rotation
        geometry.internal_line_error_ft = internal
        geometry.line_alignment_px = alignment

        outer_conf = [
            line.confidence
            for class_id in (0, 1)
            for line in segmentation.by_class(class_id)
        ]
        mean_conf = float(np.mean(outer_conf)) if outer_conf else 0.0
        alignment_penalty = min(1.0, alignment / max(1e-6, 0.05 * diagonal))
        geometry.confidence = float(np.clip(mean_conf * (1.0 - alignment_penalty), 0.0, 1.0))

        if geometry.used_fallback:
            reasons.append("geometry derived from a fallback rectangle")
        if mean_conf < self.min_confidence:
            reasons.append(f"low outer-line confidence ({mean_conf:.2f})")
        if alignment > self.max_alignment_fraction * diagonal:
            reasons.append(f"detected lines deviate from the model ({alignment:.1f} px)")
        if self.require_internal and not math.isfinite(internal):
            reasons.append("no kitchen/centre line to verify the geometry")
        if math.isfinite(internal) and internal > self.max_internal_error_ft:
            reasons.append(f"interior line error too large ({internal:.2f} ft)")

        geometry.reliable = not reasons
        return geometry

    # -- helpers -----------------------------------------------------------
    def _quad_sane(self, quad: np.ndarray, width: int, height: int) -> bool:
        if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
            return False
        if not is_convex(quad):
            return False
        if polygon_area(quad) < 0.005 * width * height:
            return False
        margin_x, margin_y = 0.15 * width, 0.15 * height
        if (
            quad[:, 0].min() < -margin_x
            or quad[:, 0].max() > width + margin_x
            or quad[:, 1].min() < -margin_y
            or quad[:, 1].max() > height + margin_y
        ):
            return False
        return True

    def _rotation_options(
        self,
        intersections: np.ndarray,
        segmentation: CourtLineSegmentation,
        court: CourtSpec,
    ) -> list[_RotationOption]:
        model = np.asarray(court.corners, dtype=np.float64)
        if intersections.shape != (4, 2):
            return []
        ordered = order_quad(intersections)
        options: list[_RotationOption] = []
        for rotation in range(4):
            candidate = np.roll(ordered, -rotation, axis=0)
            try:
                homography = homography_from_points(model, candidate)
                inverse = np.linalg.inv(homography)
            except (ValueError, np.linalg.LinAlgError):
                continue
            samples = {
                class_id: _sample_court_points(segmentation.by_class(class_id), inverse)
                for class_id in (0, 1, 2, 3)
            }
            score, internal = _axis_errors(samples, court)
            alignment = _alignment_px(segmentation, homography, court) if math.isfinite(score) else float("inf")
            options.append(
                _RotationOption(
                    rotation_degrees=rotation * 90,
                    corners=candidate,
                    homography=homography,
                    inverse=inverse,
                    score=score,
                    internal_error=internal,
                    alignment_px=alignment,
                )
            )
        return options

    def _rotation_ambiguous(self, options: list[_RotationOption], best_index: int) -> bool:
        if len(options) < 4:
            return False
        scores = [option.score for option in options]
        if not all(math.isfinite(value) for value in scores):
            return False
        # 180-degree flips are symmetric for this court; only 90-degree
        # alternatives can change which physical axis is being measured.
        same_axis = min(scores[best_index], scores[(best_index + 2) % 4])
        other_axis = min(scores[(best_index + 1) % 4], scores[(best_index + 3) % 4])
        return abs(same_axis - other_axis) < 0.1

    def _internal_error(
        self,
        segmentation: CourtLineSegmentation,
        homography_img_to_court: np.ndarray,
        court: CourtSpec,
    ) -> float:
        samples = {
            class_id: _sample_court_points(segmentation.by_class(class_id), homography_img_to_court)
            for class_id in (2, 3)
        }
        _, internal = _axis_errors(samples, court)
        return internal


def draw_geometry(
    frame: np.ndarray,
    geometry: CourtLineGeometry,
    court: Optional[CourtSpec] = None,
) -> np.ndarray:
    court = court or CourtSpec()
    canvas = frame.copy()
    if geometry.homography_court_to_img is None:
        return canvas
    width, length = court.width_ft, court.length_ft
    kitchen_a, kitchen_b = _kitchen_positions(court)
    lines = [
        ((0, 0), (width, 0), (0, 0, 255)),
        ((0, length), (width, length), (0, 0, 255)),
        ((0, 0), (0, length), (0, 200, 0)),
        ((width, 0), (width, length), (0, 200, 0)),
        ((0, kitchen_a), (width, kitchen_a), (255, 128, 0)),
        ((0, kitchen_b), (width, kitchen_b), (255, 128, 0)),
        ((width / 2, 0), (width / 2, kitchen_a), (0, 255, 255)),
        ((width / 2, kitchen_b), (width / 2, length), (0, 255, 255)),
    ]
    for start, end, color in lines:
        projected = apply_homography(geometry.homography_court_to_img, [start, end]).astype(int)
        cv2.line(canvas, tuple(projected[0]), tuple(projected[1]), color, 2, cv2.LINE_AA)
    if geometry.corners_px is not None:
        for point in geometry.corners_px.astype(int):
            cv2.circle(canvas, tuple(point), 5, (255, 255, 255), -1, cv2.LINE_AA)
    label = "RELIABLE" if geometry.reliable else "UNRELIABLE"
    color = (0, 255, 0) if geometry.reliable else (0, 0, 255)
    cv2.putText(
        canvas,
        f"court segmentation: {label}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )
    return canvas


__all__ = [
    "COURT_LINE_CLASSES",
    "CourtLineGeometry",
    "CourtLineGeometryEstimator",
    "draw_geometry",
]

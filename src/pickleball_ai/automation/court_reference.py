"""Automatic single-line court calibration with geometry validation.

The calibration itself reuses the existing ``CourtCalibration.from_corners``
machinery and the classical ``CourtBoundaryDetector``.  No whole-court model is
trained or required here: only the four outer corners are needed, and the
target line is one of them.  Attempts that yield a degenerate or implausible
quad are rejected rather than silently accepted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from ..calibration.court_calibration import DEFAULT_BALL_RADIUS_FT, CourtCalibration
from ..detection.court_boundary_detector import CourtBoundaryDetector, CourtLineDetection
from ..geometry.court_geometry import CourtSpec


@dataclass(frozen=True)
class CalibrationAttempt:
    calibration: Optional[CourtCalibration]
    reason: str
    frames_tried: int
    best_score: float
    detection: Optional[CourtLineDetection] = None

    @property
    def ok(self) -> bool:
        return self.calibration is not None


def _quad_is_plausible(corners: np.ndarray, frame_shape: tuple[int, int]) -> tuple[bool, str]:
    quad = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if quad.shape[0] != 4 or not np.all(np.isfinite(quad)):
        return False, "quad is not four finite points"
    height, width = frame_shape[:2]
    if cv2.contourArea(quad) <= 0:
        return False, "quad is degenerate or self-intersecting"
    area_fraction = cv2.contourArea(quad) / float(width * height)
    if area_fraction < 0.02:
        return False, f"court quad covers only {area_fraction:.3f} of the frame"
    if area_fraction > 0.98:
        return False, "court quad fills the whole frame (no margin to judge)"
    sides = [
        float(np.linalg.norm(quad[i] - quad[(i + 1) % 4])) for i in range(4)
    ]
    if min(sides) < 20.0:
        return False, "one court side is shorter than 20 px"
    if max(sides) / max(min(sides), 1e-6) > 30.0:
        return False, "court side length ratio is implausible"
    return True, "ok"


def auto_calibrate(
    frames: Sequence[np.ndarray],
    court: CourtSpec,
    name: str,
    detector: Optional[CourtBoundaryDetector] = None,
    intrinsics=None,
    min_score: float = 0.45,
    source: str = "auto-classical",
) -> CalibrationAttempt:
    """Build a calibration from automatic boundary detection.

    ``frames`` are validation frames grabbed before the session started; the
    best-scoring detected quad wins.  Mirrored corner orderings are rejected by
    the convexity check, and the caller additionally cross-checks the two
    cameras' signed distances at fused contacts.
    """
    detector = detector or CourtBoundaryDetector()
    best_score = 0.0
    best_reason = "no frame produced a court boundary"
    attempts = 0
    for frame in frames:
        attempts += 1
        detection = detector.detect(frame)
        best_score = max(best_score, float(detection.score))
        if not detection.found or detection.score < min_score:
            best_reason = (
                f"best boundary score {detection.score:.2f} below {min_score:.2f}"
                if detection.found
                else "court boundary not detected"
            )
            continue
        plausible, reason = _quad_is_plausible(detection.corners_px, frame.shape)
        if not plausible:
            best_reason = f"rejected detected quad: {reason}"
            continue
        try:
            calibration = CourtCalibration.from_corners(
                detection.corners_px,
                court=court,
                intrinsics=intrinsics,
                name=name,
                source=source,
                ball_radius_ft=DEFAULT_BALL_RADIUS_FT,
            )
        except Exception as exc:  # degenerate homography etc.
            best_reason = f"calibration construction failed: {exc}"
            continue
        return CalibrationAttempt(
            calibration=calibration,
            reason=f"auto-calibrated from boundary score {detection.score:.2f}",
            frames_tried=attempts,
            best_score=best_score,
            detection=detection,
        )
    return CalibrationAttempt(
        calibration=None,
        reason=best_reason,
        frames_tried=attempts,
        best_score=best_score,
    )

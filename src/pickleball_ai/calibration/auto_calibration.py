"""Build a court calibration automatically from a live image."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..detection.court_boundary_detector import (
    CourtBoundaryDetector,
    TemporalBoundaryTracker,
)
from ..geometry.court_geometry import CourtSpec
from .camera_calibration import CameraIntrinsics
from .court_calibration import CourtCalibration


class AutoCourtCalibrator:
    """Accumulates boundary detections until a stable quadrilateral exists."""

    def __init__(
        self,
        court: CourtSpec,
        name: str = "camera",
        intrinsics: Optional[CameraIntrinsics] = None,
        detector: Optional[CourtBoundaryDetector] = None,
        tracker: Optional[TemporalBoundaryTracker] = None,
        required_hits: int = 4,
        min_score: float = 0.45,
        attempt_every: int = 3,
    ) -> None:
        self.court = court
        self.name = name
        self.intrinsics = intrinsics
        self.detector = detector or CourtBoundaryDetector()
        self.tracker = tracker or TemporalBoundaryTracker(
            window=max(6, required_hits + 2), min_hits=required_hits
        )
        self.min_score = float(min_score)
        self.attempt_every = max(1, int(attempt_every))
        self.calibration: Optional[CourtCalibration] = None
        self.attempts = 0
        self.last_error = ""
        self.last_detection = None
        self.last_jitter = float("inf")

    def update(self, frame: np.ndarray, frame_index: int) -> Optional[CourtCalibration]:
        if self.calibration is not None:
            return self.calibration
        if frame_index % self.attempt_every != 0:
            return None
        self.attempts += 1
        detection = self.detector.detect(frame)
        self.last_detection = detection
        if not detection.found or detection.score < self.min_score:
            return None
        stability = self.tracker.update(detection)
        self.last_jitter = stability.jitter_px
        if not stability.stable or stability.corners_px is None:
            return None
        try:
            calibration = CourtCalibration.from_corners(
                stability.corners_px,
                court=self.court,
                intrinsics=self.intrinsics,
                name=self.name,
                source="auto-boundary",
            )
        except Exception as exc:  # pragma: no cover - defensive
            self.last_error = str(exc)
            return None
        if calibration.corner_pixel_rms > 25.0:
            self.last_error = f"unstable corners ({calibration.corner_pixel_rms:.1f} px RMS)"
            return None
        calibration.metadata["image_size"] = [int(frame.shape[1]), int(frame.shape[0])]
        self.calibration = calibration
        return calibration

    def reset(self) -> None:
        self.calibration = None
        self.tracker.reset()
        self.attempts = 0
        self.last_error = ""

"""Court calibration driven by the YOLO court-line segmentation model.

This provider runs segmentation only occasionally (throttled by frame count and
wall-clock interval), votes across a few frames, then caches one calibration.
The live loop keeps using the cached homography every frame, so segmentation
cost does not scale with the frame rate.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Optional

import numpy as np

from ..geometry.court_geometry import CourtSpec
from ..segmentation.court_line_geometry import CourtLineGeometry, CourtLineGeometryEstimator
from ..segmentation.court_line_segmenter import CourtLineSegmenter, CourtLineSegmentation
from .camera_calibration import CameraIntrinsics
from .court_calibration import CourtCalibration


class SegmentationCourtCalibrator:
    """Produces a :class:`CourtCalibration` from segmentation, with voting."""

    def __init__(
        self,
        segmenter: CourtLineSegmenter,
        court: CourtSpec,
        name: str = "camera",
        intrinsics: Optional[CameraIntrinsics] = None,
        estimator: Optional[CourtLineGeometryEstimator] = None,
        every_n_frames: int = 30,
        min_interval_s: float = 2.0,
        required_hits: int = 2,
        max_corner_jitter_px: float = 20.0,
    ) -> None:
        self.segmenter = segmenter
        self.court = court
        self.name = name
        self.intrinsics = intrinsics
        self.estimator = estimator or CourtLineGeometryEstimator()
        self.every_n_frames = max(1, int(every_n_frames))
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.required_hits = max(1, int(required_hits))
        self.max_corner_jitter_px = float(max_corner_jitter_px)
        self.calibration: Optional[CourtCalibration] = None
        self.attempts = 0
        self.last_error = ""
        self.last_geometry: Optional[CourtLineGeometry] = None
        self.last_segmentation: Optional[CourtLineSegmentation] = None
        self.last_inference_ms = 0.0
        self._hits: deque[np.ndarray] = deque(maxlen=self.required_hits)
        self._last_attempt_frame: Optional[int] = None
        self._last_attempt_time = 0.0

    @property
    def done(self) -> bool:
        return self.calibration is not None

    def reset(self) -> None:
        self.calibration = None
        self.attempts = 0
        self.last_error = ""
        self.last_geometry = None
        self.last_segmentation = None
        self._hits.clear()
        self._last_attempt_frame = None
        self._last_attempt_time = 0.0

    def _throttled(self, frame_index: int) -> bool:
        if self._last_attempt_frame is not None:
            if frame_index - self._last_attempt_frame < self.every_n_frames:
                return True
        now = time.monotonic()
        if self.min_interval_s > 0 and now - self._last_attempt_time < self.min_interval_s:
            return True
        self._last_attempt_frame = int(frame_index)
        self._last_attempt_time = now
        return False

    def update(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp: Optional[float] = None,
    ) -> Optional[CourtCalibration]:
        if self.calibration is not None or frame is None:
            return self.calibration
        if self._throttled(frame_index):
            return None
        self.attempts += 1
        try:
            segmentation = self.segmenter.predict(frame)
            geometry = self.estimator.estimate(segmentation, self.court)
        except Exception as exc:  # keep the live loop alive on model/runtime errors
            self.last_error = f"segmentation failed: {exc}"
            return None
        self.last_segmentation = segmentation
        self.last_geometry = geometry
        self.last_inference_ms = segmentation.inference_ms
        if not geometry.reliable or geometry.corners_px is None:
            self.last_error = "; ".join(geometry.reasons) or "unreliable geometry"
            return None

        corners = np.asarray(geometry.corners_px, dtype=np.float64)
        if self._hits:
            reference = np.median(np.stack(list(self._hits)), axis=0)
            jitter = float(np.mean(np.linalg.norm(corners - reference, axis=1)))
            if jitter > self.max_corner_jitter_px:
                self._hits.clear()
                self.last_error = f"corner jitter {jitter:.1f} px; restarting vote"
        self._hits.append(corners)
        if len(self._hits) < self.required_hits:
            self.last_error = f"waiting for stable corners ({len(self._hits)}/{self.required_hits})"
            return None

        stable = np.median(np.stack(list(self._hits)), axis=0)
        try:
            calibration = CourtCalibration.from_corners(
                stable,
                court=self.court,
                intrinsics=self.intrinsics,
                name=self.name,
                source="court-segmentation",
                assume_ordered=True,
            )
        except Exception as exc:  # pragma: no cover - defensive
            self.last_error = f"calibration build failed: {exc}"
            return None
        calibration.metadata["image_size"] = [int(frame.shape[1]), int(frame.shape[0])]
        calibration.metadata["segmentation"] = geometry.as_dict()
        calibration.metadata["segmentation"]["attempts"] = self.attempts
        calibration.metadata["segmentation"]["inference_ms"] = round(
            float(self.last_inference_ms), 2
        )
        calibration.metadata["segmentation"]["model"] = str(self.segmenter.model_path)
        self.calibration = calibration
        self.last_error = ""
        return calibration

    def stats(self) -> dict:
        return {
            "attempts": self.attempts,
            "last_error": self.last_error,
            "inference_ms": round(float(self.last_inference_ms), 2),
            "geometry": None if self.last_geometry is None else self.last_geometry.as_dict(),
        }

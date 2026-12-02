"""Tests for segmentation-driven calibration and its configuration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from assisted_court_line_labels import court_line_model
from pickleball_ai.calibration.segmentation_calibration import SegmentationCourtCalibrator
from pickleball_ai.config import SystemConfig, load_config
from pickleball_ai.geometry.court_geometry import CourtSpec
from pickleball_ai.geometry.perspective_transform import apply_homography, homography_from_points
from pickleball_ai.processing.dual_camera_processor import CameraPipeline
from pickleball_ai.segmentation import (
    COURT_LINE_CLASSES,
    CourtLineSegmentation,
    LinePrediction,
)

FRAME = (540, 960)
CORNERS = np.array([[240, 60], [720, 60], [900, 520], [60, 520]], dtype=np.float64)
TRUE_H = homography_from_points(
    np.array([[0, 0], [20, 0], [20, 44], [0, 44]], dtype=np.float64), CORNERS
)


def synthetic_segmentation() -> CourtLineSegmentation:
    segmentation = CourtLineSegmentation(image_shape=FRAME)
    for class_id, band in court_line_model("end"):
        polygon = apply_homography(TRUE_H, band)
        mask = np.zeros(FRAME, dtype=np.uint8)
        cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
        segmentation.lines.append(
            LinePrediction(
                class_id=class_id,
                class_name=COURT_LINE_CLASSES[class_id],
                confidence=0.92,
                polygon=polygon,
                area_px=float(np.count_nonzero(mask)),
                bbox=(polygon[:, 0].min(), polygon[:, 1].min(), polygon[:, 0].max(), polygon[:, 1].max()),
            )
        )
        segmentation.class_masks[class_id] = mask
    segmentation.inference_ms = 12.5
    return segmentation


class FakeSegmenter:
    model_path = Path("fake_court_lines_best.pt")

    def predict(self, frame):
        return synthetic_segmentation()


def test_calibrator_requires_stable_votes_then_caches():
    calibrator = SegmentationCourtCalibrator(
        FakeSegmenter(),
        CourtSpec(),
        name="camera1",
        every_n_frames=1,
        min_interval_s=0.0,
        required_hits=2,
        max_corner_jitter_px=30.0,
    )
    frame = np.zeros((*FRAME, 3), dtype=np.uint8)
    assert calibrator.update(frame, 1) is None
    assert calibrator.attempts == 1
    calibration = calibrator.update(frame, 2)
    assert calibration is not None
    assert calibration.source == "court-segmentation"
    assert calibration.metadata["segmentation"]["reliable"] is True
    assert calibration.metadata["image_size"] == [960, 540]
    assert calibrator.done
    # Once calibrated no more inference happens.
    attempts = calibrator.attempts
    assert calibrator.update(frame, 3) is calibration
    assert calibrator.attempts == attempts

    for point in ((0.0, 0.0), (10.0, 22.0), (20.0, 44.0)):
        u, v = calibration.court_to_pixel(*point)
        expected = apply_homography(TRUE_H, [point])[0]
        np.testing.assert_allclose((u, v), (expected[0], expected[1]), atol=5.0)


def test_calibrator_honours_frame_throttle():
    calibrator = SegmentationCourtCalibrator(
        FakeSegmenter(),
        CourtSpec(),
        every_n_frames=10,
        min_interval_s=0.0,
        required_hits=2,
    )
    frame = np.zeros((*FRAME, 3), dtype=np.uint8)
    assert calibrator.update(frame, 1) is None
    assert calibrator.update(frame, 5) is None
    assert calibrator.attempts == 1
    assert calibrator.update(frame, 11) is not None
    assert calibrator.attempts == 2


def test_calibrator_stats_are_json_friendly():
    calibrator = SegmentationCourtCalibrator(FakeSegmenter(), CourtSpec(), every_n_frames=1)
    frame = np.zeros((*FRAME, 3), dtype=np.uint8)
    calibrator.update(frame, 1)
    calibrator.update(frame, 2)
    stats = calibrator.stats()
    assert set(stats) == {"attempts", "last_error", "inference_ms", "geometry"}
    assert stats["geometry"]["reliable"] is True


def test_config_defaults_and_parsing(tmp_path):
    default = load_config(_write_config(tmp_path / "a", {}), project_root=tmp_path)
    assert default.court_segmentation.enabled is False
    assert default.court_segmentation.segmenter_path(tmp_path).name == "court_lines_best.pt"

    raw = {
        "court_segmentation": {
            "enabled": True,
            "path": "weights/court.pt",
            "imgsz": 960,
            "every_n_frames": 15,
            "required_hits": 3,
        }
    }
    config = load_config(_write_config(tmp_path / "b", raw), project_root=tmp_path)
    assert config.court_segmentation.enabled is True
    assert config.court_segmentation.imgsz == 960
    assert config.court_segmentation.every_n_frames == 15
    assert config.court_segmentation.required_hits == 3
    assert config.court_segmentation.segmenter_path(tmp_path) == (tmp_path / "weights/court.pt").resolve()
    assert config.describe()["court_segmentation"]["enabled"] is True


def test_pipeline_adopts_segmentation_calibration():
    class StubDetector:
        def detect(self, frame):
            return []

    config = SystemConfig()
    config.court.auto_detect = False
    config.court_segmentation.every_n_frames = 1
    config.court_segmentation.min_interval_s = 0.0
    config.court_segmentation.required_hits = 1
    spec = config.camera_specs()[0]
    pipeline = CameraPipeline(
        "camera1",
        spec,
        config,
        calibration=None,
        detector=StubDetector(),
        segmenter=FakeSegmenter(),
    )
    frame = np.zeros((*FRAME, 3), dtype=np.uint8)
    assert pipeline.process_frame(frame, 1, 0.0) == []
    assert pipeline.calibration is not None
    assert pipeline.calibration.source == "court-segmentation"
    stats = pipeline.stats()
    assert stats["court_segmentation"]["attempts"] == 1


def _write_config(directory: Path, raw: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "settings.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path

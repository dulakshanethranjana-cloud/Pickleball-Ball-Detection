"""Geometry tests for court-line segmentation using a synthetic homography."""

from __future__ import annotations

import numpy as np
import pytest

from assisted_court_line_labels import court_line_model
from pickleball_ai.geometry.perspective_transform import apply_homography, homography_from_points
from pickleball_ai.segmentation import (
    COURT_LINE_CLASSES,
    CourtLineGeometryEstimator,
    CourtLineSegmentation,
    LinePrediction,
    draw_geometry,
    draw_segmentation,
)

FRAME = (540, 960)
CORNERS = np.array([[240, 60], [720, 60], [900, 520], [60, 520]], dtype=np.float64)
COURT_CORNERS = np.array([[0, 0], [20, 0], [20, 44], [0, 44]], dtype=np.float64)
TRUE_H = homography_from_points(COURT_CORNERS, CORNERS)


def build_segmentation(classes=(0, 1, 2, 3), confidence=0.9) -> CourtLineSegmentation:
    segmentation = CourtLineSegmentation(image_shape=FRAME)
    for class_id, band in court_line_model("end"):
        if class_id not in classes:
            continue
        polygon = apply_homography(TRUE_H, band)
        mask = np.zeros(FRAME, dtype=np.uint8)
        import cv2

        cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
        segmentation.lines.append(
            LinePrediction(
                class_id=class_id,
                class_name=COURT_LINE_CLASSES[class_id],
                confidence=confidence,
                polygon=polygon,
                area_px=float(np.count_nonzero(mask)),
                bbox=(polygon[:, 0].min(), polygon[:, 1].min(), polygon[:, 0].max(), polygon[:, 1].max()),
            )
        )
        segmentation.class_masks[class_id] = np.maximum(
            segmentation.class_masks.get(class_id, np.zeros(FRAME, dtype=np.uint8)), mask
        )
    return segmentation


def test_estimator_recovers_known_homography():
    segmentation = build_segmentation()
    geometry = CourtLineGeometryEstimator().estimate(segmentation)
    assert geometry.reliable, geometry.reasons
    assert geometry.corners_px is not None
    recovered = np.array(sorted(map(tuple, geometry.corners_px)), dtype=np.float64)
    expected = np.array(sorted(map(tuple, CORNERS)), dtype=np.float64)
    # Fitted lines run through the centre of the painted bands, so corners sit
    # about half a line width inside the outer boundary (a few pixels).
    assert np.allclose(recovered, expected, atol=5.0)
    assert geometry.internal_line_error_ft < 0.1
    assert geometry.class_counts["kitchen_line"] == 2
    assert geometry.class_counts["centerline"] == 2

    calibration = geometry.to_calibration(name="synthetic")
    for index, point in enumerate(((0.0, 0.0), (20.0, 0.0), (20.0, 44.0), (0.0, 44.0))):
        u, v = calibration.court_to_pixel(*point)
        assert (u, v) == pytest.approx(tuple(geometry.corners_px[index]), abs=1.0)
    for point in ((10.0, 22.0), (5.0, 10.0)):
        u, v = calibration.court_to_pixel(*point)
        expected_uv = apply_homography(TRUE_H, [point])[0]
        assert (u, v) == pytest.approx((expected_uv[0], expected_uv[1]), abs=5.0)


def test_estimator_flags_missing_internal_lines():
    segmentation = build_segmentation(classes=(0, 1))
    geometry = CourtLineGeometryEstimator(require_internal=True).estimate(segmentation)
    assert geometry.corners_px is not None
    assert geometry.reliable is False
    assert any("kitchen/centre" in reason for reason in geometry.reasons)


def test_missing_internal_lines_allowed_when_not_required():
    segmentation = build_segmentation(classes=(0, 1))
    geometry = CourtLineGeometryEstimator(require_internal=False).estimate(segmentation)
    assert geometry.reliable is True, geometry.reasons


def test_empty_segmentation_is_unreliable():
    geometry = CourtLineGeometryEstimator().estimate(CourtLineSegmentation(image_shape=FRAME))
    assert geometry.reliable is False
    assert geometry.corners_px is None
    assert any("no court lines" in reason for reason in geometry.reasons)


def test_partial_outer_lines_fall_back_and_are_unreliable():
    segmentation = build_segmentation()
    segmentation.lines = [line for line in segmentation.lines if line.class_id != 0]
    segmentation.class_masks.pop(0, None)
    geometry = CourtLineGeometryEstimator().estimate(segmentation)
    assert geometry.used_fallback is True
    assert geometry.reliable is False
    assert any("fallback" in reason for reason in geometry.reasons)


def test_draw_helpers_return_frame_copy():
    segmentation = build_segmentation()
    geometry = CourtLineGeometryEstimator().estimate(segmentation)
    frame = np.zeros((*FRAME, 3), dtype=np.uint8)
    mask_vis = draw_segmentation(frame, segmentation)
    geom_vis = draw_geometry(frame, geometry)
    assert mask_vis.shape == frame.shape and geom_vis.shape == frame.shape
    assert not np.array_equal(mask_vis, frame)
    assert not np.array_equal(geom_vis, frame)
    assert np.count_nonzero(frame) == 0

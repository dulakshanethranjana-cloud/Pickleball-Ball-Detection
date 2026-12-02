"""Classical court-boundary detector: rendered court, decoys and rejection."""

from __future__ import annotations

import numpy as np

from pickleball_ai.detection.court_boundary_detector import (
    CourtBoundaryDetector,
    CourtLineDetection,
    TemporalBoundaryTracker,
)
from pickleball_ai.geometry.perspective_transform import (
    apply_homography,
    homography_from_points,
    order_quad,
)

COURT_W, COURT_L = 20.0, 44.0
QUAD = np.array([[430.0, 110.0], [850.0, 110.0], [1150.0, 640.0], [150.0, 640.0]])
WORLD = np.array([[0.0, 0.0], [COURT_W, 0.0], [COURT_W, COURT_L], [0.0, COURT_L]])


def _draw(frame: np.ndarray, world_a, world_b, color=(245, 245, 245), thickness=4) -> None:
    homography = homography_from_points(WORLD, QUAD)
    points = apply_homography(homography, [world_a, world_b])
    p1 = tuple(int(round(value)) for value in points[0])
    p2 = tuple(int(round(value)) for value in points[1])
    import cv2

    cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)


def _rendered_court() -> np.ndarray:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:] = (95, 80, 60)
    import cv2

    cv2.fillPoly(frame, [QUAD.astype(np.int32)], (120, 90, 55))
    for segment in (
        ((0.0, 0.0), (COURT_W, 0.0)),
        ((COURT_W, 0.0), (COURT_W, COURT_L)),
        ((COURT_W, COURT_L), (0.0, COURT_L)),
        ((0.0, COURT_L), (0.0, 0.0)),
    ):
        _draw(frame, *segment)
    # Kitchen lines and the centre service line (the latter is the validator).
    for y in (15.0, 29.0):
        _draw(frame, (0.0, y), (COURT_W, y), thickness=3)
    _draw(frame, (10.0, 0.0), (10.0, 15.0), thickness=3)
    _draw(frame, (10.0, 29.0), (10.0, COURT_L), thickness=3)
    # Decoys: a scoreboard box and a long advertising banner line.
    cv2.rectangle(frame, (40, 15), (330, 95), (235, 235, 235), 2)
    for y in (32, 48, 64, 80):
        cv2.line(frame, (55, y), (310, y), (240, 240, 240), 2)
    cv2.line(frame, (300, 55), (900, 55), (240, 240, 240), 3)
    return frame


def test_detects_full_boundary_and_centerline() -> None:
    detection = CourtBoundaryDetector().detect(_rendered_court())
    assert detection.found, detection.method
    assert detection.method == "line-family"
    assert detection.score >= 0.5
    assert detection.centerline_alignment >= 0.65
    expected = order_quad(QUAD)
    actual = order_quad(detection.corners_px)
    assert np.max(np.linalg.norm(actual - expected, axis=1)) < 12.0


def test_half_court_is_not_returned() -> None:
    """The centre line splits the court; the half rectangles must lose."""
    detection = CourtBoundaryDetector().detect(_rendered_court())
    expected = order_quad(QUAD)
    actual = order_quad(detection.corners_px)
    width = np.linalg.norm(expected[1] - expected[0])
    actual_width = np.linalg.norm(actual[1] - actual[0])
    assert actual_width > 0.8 * width


def test_blank_frame_is_rejected() -> None:
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    detection = CourtBoundaryDetector().detect(frame)
    assert not detection.found


def test_scattered_clutter_is_rejected() -> None:
    import cv2

    rng = np.random.default_rng(7)
    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    for _ in range(40):
        x1, y1 = rng.integers(0, 1280), rng.integers(0, 720)
        angle = rng.uniform(0, np.pi)
        length = rng.uniform(40, 140)
        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))
        cv2.line(frame, (int(x1), int(y1)), (x2, y2), (245, 245, 245), 3)
    detection = CourtBoundaryDetector().detect(frame)
    assert not detection.found


def test_temporal_tracker_requires_stable_quads() -> None:
    tracker = TemporalBoundaryTracker(window=6, min_hits=4, max_jitter_px=20.0)
    detection = CourtLineDetection(corners_px=order_quad(QUAD))
    for _ in range(3):
        assert not tracker.update(detection).stable
    stability = tracker.update(detection)
    assert stability.stable
    jump = CourtLineDetection(corners_px=order_quad(QUAD + np.array([80.0, 25.0])))
    restarted = tracker.update(jump)
    assert not restarted.stable
    assert restarted.hits == 1
    repeated = tracker.update(jump)
    assert not repeated.stable
    assert repeated.hits == 2

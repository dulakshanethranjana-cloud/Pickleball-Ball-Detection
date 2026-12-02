"""Calibration mapping, pose recovery and persistence."""

from __future__ import annotations

import numpy as np
import pytest

from pickleball_ai.calibration.court_calibration import CourtCalibration
from pickleball_ai.geometry.court_geometry import CourtSpec
from helpers import (
    BALL_RADIUS_FT,
    make_camera,
    true_center_pixel,
    TRUTH,
)


@pytest.fixture(scope="module")
def camera1():
    return make_camera("camera1")


@pytest.fixture(scope="module")
def calibration(camera1) -> CourtCalibration:
    return CourtCalibration.from_pose(
        camera1.intrinsics,
        camera1.rotation,
        camera1.translation,
        name="camera1",
        ball_radius_ft=BALL_RADIUS_FT,
    )


def test_pose_calibration_has_pose(calibration: CourtCalibration) -> None:
    assert calibration.has_pose
    assert calibration.source == "pose"
    assert calibration.reprojection_error_ft == pytest.approx(0.0, abs=1e-6)


def test_contact_point_recovers_true_court_position(calibration: CourtCalibration) -> None:
    for _, point, _, _ in TRUTH:
        u, v = true_center_pixel("camera1", point)
        contact = calibration.contact_point(
            center_px=(u, v),
            bottom_px=(u, v + 10.0),
            ball_radius_ft=BALL_RADIUS_FT,
        )
        assert contact.court_point is not None
        error = np.hypot(
            contact.court_point[0] - point[0], contact.court_point[1] - point[1]
        )
        assert error < 1e-6, f"contact error {error} ft at {point}"


def test_corners_round_trip_with_pose(calibration: CourtCalibration) -> None:
    rebuilt = CourtCalibration.from_corners(
        calibration.corners_px,
        court=CourtSpec(),
        intrinsics=calibration.intrinsics,
        assume_ordered=True,
        ball_radius_ft=BALL_RADIUS_FT,
    )
    assert rebuilt.has_pose
    assert rebuilt.corner_pixel_rms < 1e-3
    u, v = true_center_pixel("camera1", (19.92, 26.0))
    contact = rebuilt.contact_point((u, v), (u, v + 8.0), BALL_RADIUS_FT)
    assert np.allclose(contact.court_point, (19.92, 26.0), atol=1e-3)


def test_save_load_round_trip(tmp_path, calibration: CourtCalibration) -> None:
    path = calibration.save(tmp_path / "cal.json")
    loaded = CourtCalibration.load(path)
    assert loaded.has_pose
    assert np.allclose(loaded.homography_img_to_court, calibration.homography_img_to_court)
    assert np.allclose(loaded.homography_court_to_img, calibration.homography_court_to_img)
    assert np.allclose(loaded.corners_px, calibration.corners_px)
    assert loaded.ball_radius_ft == pytest.approx(BALL_RADIUS_FT)


def test_scaled_calibration(camera1, calibration: CourtCalibration) -> None:
    scaled = calibration.scaled(2.0, 2.0)
    assert np.allclose(scaled.corners_px, calibration.corners_px * 2.0)
    assert scaled.intrinsics.fx == pytest.approx(calibration.intrinsics.fx * 2.0)
    assert scaled.intrinsics.cx == pytest.approx(calibration.intrinsics.cx * 2.0)
    # The same court point maps to twice the pixel coordinates.
    u, v = calibration.court_to_pixel(10.0, 22.0)
    assert scaled.court_to_pixel(10.0, 22.0)[0] == pytest.approx(u * 2.0, abs=0.1)
    assert scaled.court_to_pixel(10.0, 22.0)[1] == pytest.approx(v * 2.0, abs=0.1)


def test_homography_only_calibration(calibration: CourtCalibration) -> None:
    homography_only = CourtCalibration.from_corners(
        calibration.corners_px,
        court=CourtSpec(),
        intrinsics=None,
        assume_ordered=True,
        ball_radius_ft=BALL_RADIUS_FT,
    )
    assert not homography_only.has_pose
    assert homography_only.corner_pixel_rms < 1e-3
    assert homography_only.reprojection_error_ft < 1e-3
    # A homography has no camera pose, so it cannot remove the parallax of a
    # ball centre 0.2 ft above the ground; the ground-plane error stays under
    # a foot for this camera geometry.
    u, v = true_center_pixel("camera1", (10.0, 22.0))
    x, y = homography_only.pixel_to_court(u, v)
    assert abs(x - 10.0) + abs(y - 22.0) < 1.0
    uncertainty = homography_only.uncertainty_ft(u, v, BALL_RADIUS_FT, pose=False)
    assert uncertainty > 0.0

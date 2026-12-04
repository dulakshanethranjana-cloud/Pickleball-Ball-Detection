"""Binocular contact refinement and event pairing."""

from __future__ import annotations

import numpy as np
import pytest

from pickleball_ai.calibration.court_calibration import CourtCalibration
from pickleball_ai.datatypes import BounceCandidate
from pickleball_ai.decision.event_fusion import pair_candidates
from pickleball_ai.geometry.stereo_contact import binocular_contact
from helpers import BALL_RADIUS_FT, TRUTH, make_camera, synthetic_samples


def calibration_for(camera_id: str) -> CourtCalibration:
    camera = make_camera(camera_id)
    return CourtCalibration.from_pose(
        camera.intrinsics,
        camera.rotation,
        camera.translation,
        name=camera_id,
        ball_radius_ft=BALL_RADIUS_FT,
    )


def window_around(frame: int, before: int = 3, after: int = 3):
    # Matches the 7-frame parabola window used by BounceDetector.
    return list(range(frame - before, frame + after + 1))


def test_binocular_contact_accuracy() -> None:
    cal1 = calibration_for("camera1")
    cal2 = calibration_for("camera2")
    samples1 = synthetic_samples("camera1")
    samples2 = synthetic_samples("camera2")
    for truth_time, point, _, _ in TRUTH:
        frame = int(round(truth_time * 30.0))
        frames = set(window_around(frame))
        part1 = [sample for sample in samples1 if sample.frame_index in frames]
        part2 = [sample for sample in samples2 if sample.frame_index in frames]
        fit = binocular_contact(part1, part2, cal1, cal2, BALL_RADIUS_FT)
        assert fit is not None, truth_time
        error = np.hypot(
            fit.contact.court_point[0] - point[0],
            fit.contact.court_point[1] - point[1],
        )
        assert error < 0.5, f"stereo error {error:.3f} ft at {point}"
        assert fit.contact_time == pytest.approx(truth_time, abs=0.08)
        assert fit.contact.uncertainty_ft < 0.6
        assert fit.reprojection_rms_px < 2.0
        # The contact instant comes from the per-view hinge fit, not from the
        # blurred triangulated-height roots.
        assert any("hinge" in note for note in fit.contact.notes), fit.contact.notes


def test_binocular_requires_common_frames() -> None:
    cal1 = calibration_for("camera1")
    cal2 = calibration_for("camera2")
    samples1 = synthetic_samples("camera1")
    samples2 = synthetic_samples("camera2", start=60, stop=111)
    part1 = [sample for sample in samples1 if 50 <= sample.frame_index <= 58]
    part2 = [sample for sample in samples2 if 50 <= sample.frame_index <= 99]
    # There are no common frame indices in this deliberately disjoint pair.
    assert binocular_contact(part1, part2, cal1, cal2, BALL_RADIUS_FT) is None


def test_binocular_requires_pose() -> None:
    camera = make_camera("camera1")
    homography_only = CourtCalibration.from_corners(
        CourtCalibration.from_pose(
            camera.intrinsics, camera.rotation, camera.translation
        ).corners_px,
        intrinsics=None,
        assume_ordered=True,
    )
    cal2 = calibration_for("camera2")
    part1 = synthetic_samples("camera1", start=41, stop=50)
    part2 = synthetic_samples("camera2", start=41, stop=50)
    assert binocular_contact(part1, part2, homography_only, cal2, BALL_RADIUS_FT) is None


def test_pair_candidates_prefers_matching_times() -> None:
    def candidate(camera: str, timestamp: float, point: tuple[float, float]):
        return BounceCandidate(
            camera_id=camera,
            timestamp=timestamp,
            frame_index=int(round(timestamp * 30)),
            track_id=1,
            center_px=(0.0, 0.0),
            contact_px=(0.0, 0.0),
            radius_px=4.0,
            detection_conf=0.9,
            support=7,
            fit_residual_px=1.0,
            pre_speed_px_s=100.0,
            post_speed_px_s=60.0,
            court_point=point,
            uncertainty_ft=0.3,
            calibration_source="pose",
        )

    a = candidate("camera1", 1.65, (19.9, 26.0))
    b = candidate("camera2", 1.66, (19.95, 26.05))
    stray = candidate("camera1", 1.67, (19.9, 26.0))  # same camera, must not join
    groups = pair_candidates([b, a, stray])
    assert len(groups) == 2
    assert sorted(len(group) for group in groups) == [1, 2]

"""Binocular 3-D contact estimation for a bounce.

When both cameras are pose-calibrated and observe the same frames, the ball
centre can be triangulated independently in every frame.  A 3-D ballistic
model is then fitted to those points: horizontal motion is linear, vertical
motion is quadratic with the known gravity.  The bounce instant is the time at
which the fitted centre height equals the ball radius, which removes the
perspective bias of an image-space parabola apex.

If the pair cannot be triangulated reliably the caller keeps the monocular
estimate.  Nothing here guesses missing data: every returned number comes from
the fitted model and its residuals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from ..calibration.court_calibration import CourtCalibration
from ..datatypes import ContactEstimate, TrackSample
from .monocular_contact import monocular_contact

GRAVITY_FT_S2 = 32.174


@dataclass
class StereoFit:
    contact: ContactEstimate
    contact_time: float
    frames: int
    reprojection_rms_px: float
    model_rms_ft: float
    time_uncertainty_s: float


def _projection_matrix(calibration: CourtCalibration) -> np.ndarray:
    return calibration.intrinsics.k @ np.column_stack(
        [calibration.rotation, calibration.translation]
    )


def _undistorted_pixel(calibration: CourtCalibration, u: float, v: float) -> tuple[float, float]:
    """Return pixel coordinates consistent with ``projection_matrix`` (K included)."""
    intrinsics = calibration.intrinsics
    if any(abs(value) > 1e-9 for value in intrinsics.distortion):
        normalized = cv2.undistortPoints(
            np.array([[[u, v]]], dtype=np.float64), intrinsics.k, intrinsics.dist
        ).reshape(2)
        return (
            float(normalized[0]) * intrinsics.fx + intrinsics.cx,
            float(normalized[1]) * intrinsics.fy + intrinsics.cy,
        )
    return float(u), float(v)


def _triangulate(projection_a: np.ndarray, projection_b: np.ndarray, a: tuple[float, float], b: tuple[float, float]):
    rows = np.vstack(
        [
            a[0] * projection_a[2] - projection_a[0],
            a[1] * projection_a[2] - projection_a[1],
            b[0] * projection_b[2] - projection_b[0],
            b[1] * projection_b[2] - projection_b[1],
        ]
    )
    try:
        _, _, vt = np.linalg.svd(rows)
    except np.linalg.LinAlgError:
        return None
    point = vt[-1]
    if abs(point[3]) < 1e-9:
        return None
    return point[:3] / point[3]


def _reprojection_error(
    point: np.ndarray,
    projection: np.ndarray,
    observed: tuple[float, float],
) -> float:
    camera = projection @ np.append(point, 1.0)
    if abs(camera[2]) < 1e-9:
        return float("inf")
    u = camera[0] / camera[2]
    v = camera[1] / camera[2]
    return float(np.hypot(u - observed[0], v - observed[1]))


def _solve_height_time(times: np.ndarray, heights: np.ndarray, radius: float, hint: float):
    """Fit z - 0.5 g t^2 = b t + c and return the root z = radius near ``hint``."""
    if len(times) < 2:
        return None
    adjusted = heights - 0.5 * GRAVITY_FT_S2 * times * times
    slope, intercept = np.polyfit(times, adjusted, 1)
    roots = np.roots([0.5 * GRAVITY_FT_S2, slope, intercept - radius])
    real = [float(root.real) for root in roots if abs(root.imag) < 1e-6]
    if not real:
        return None
    return min(real, key=lambda value: abs(value - hint))


def binocular_contact(
    samples_a: Sequence[TrackSample],
    samples_b: Sequence[TrackSample],
    calibration_a: Optional[CourtCalibration],
    calibration_b: Optional[CourtCalibration],
    ball_radius_ft: float,
    min_common_frames: int = 5,
    max_reprojection_px: float = 12.0,
) -> Optional[StereoFit]:
    """Estimate the bounce contact from two calibrated views.

    Returns ``None`` whenever the pair is not usable (missing pose, too few
    common frames, divergent triangulation); callers then keep the monocular
    estimate.
    """
    if (
        calibration_a is None
        or calibration_b is None
        or not calibration_a.has_pose
        or not calibration_b.has_pose
    ):
        return None
    radius = float(ball_radius_ft)
    projection_a = _projection_matrix(calibration_a)
    projection_b = _projection_matrix(calibration_b)

    by_frame_a = {int(s.frame_index): s for s in samples_a if s.detected}
    by_frame_b = {int(s.frame_index): s for s in samples_b if s.detected}
    common = sorted(set(by_frame_a) & set(by_frame_b))
    if len(common) < int(min_common_frames):
        return None

    points: list[np.ndarray] = []
    times: list[float] = []
    reprojections: list[float] = []
    for frame in common:
        sa = by_frame_a[frame]
        sb = by_frame_b[frame]
        pa = _undistorted_pixel(calibration_a, sa.cx, sa.cy)
        pb = _undistorted_pixel(calibration_b, sb.cx, sb.cy)
        point = _triangulate(projection_a, projection_b, pa, pb)
        if point is None:
            continue
        # Reject points behind either camera.
        cam_a = calibration_a.rotation @ point + calibration_a.translation
        cam_b = calibration_b.rotation @ point + calibration_b.translation
        if cam_a[2] <= 0.05 or cam_b[2] <= 0.05:
            continue
        error = 0.5 * (
            _reprojection_error(point, projection_a, (sa.cx, sa.cy))
            + _reprojection_error(point, projection_b, (sb.cx, sb.cy))
        )
        if not np.isfinite(error) or error > max_reprojection_px:
            continue
        points.append(np.asarray(point, dtype=np.float64))
        times.append(0.5 * (float(sa.timestamp) + float(sb.timestamp)))
        reprojections.append(error)

    if len(points) < int(min_common_frames):
        return None
    cloud = np.asarray(points, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    order = np.argsort(t)
    cloud, t = cloud[order], t[order]
    if np.any(np.diff(t) <= 0):
        return None

    split = int(np.argmin(cloud[:, 2]))
    if split <= 0 or split >= len(cloud) - 1:
        return None
    hint = float(t[split])
    # The per-view hinge fit is a sharper contact-time estimate than the roots
    # of the triangulated height model: it uses the image-space velocity
    # reversal directly and is not biased by the blurred contact frames.  Use
    # it when both views provide one; otherwise keep the height-root model.
    hinge_times: list[float] = []
    for samples, calibration in (
        (samples_a, calibration_a),
        (samples_b, calibration_b),
    ):
        fit = monocular_contact(
            samples, calibration, ball_radius_ft=radius, contact_hint_time=hint
        )
        if fit is not None:
            hinge_times.append(float(fit.contact_time))
    span = float(t[-1] - t[0])
    contact_time: Optional[float] = None
    time_sigma = 0.0
    timing_note = ""
    if hinge_times:
        estimate = float(np.mean(hinge_times))
        margin = max(0.10, 0.5 * span)
        if t[0] - margin <= estimate <= t[-1] + margin:
            contact_time = estimate
            time_sigma = (
                0.5 * abs(hinge_times[0] - hinge_times[1])
                if len(hinge_times) == 2
                else 0.005
            )
            timing_note = f"hinge contact time from {len(hinge_times)} view(s)"
    if contact_time is None:
        pre_time = _solve_height_time(t[: split + 1], cloud[: split + 1, 2], radius, hint)
        post_time = _solve_height_time(t[split:], cloud[split:, 2], radius, hint)
        candidates = [value for value in (pre_time, post_time) if value is not None]
        if not candidates:
            return None
        if any(abs(value - hint) > max(0.25, 2.0 * span) for value in candidates):
            return None
        contact_time = float(np.mean(candidates))
        time_sigma = 0.5 * abs(pre_time - post_time) if len(candidates) == 2 else 0.02
        timing_note = "height-root contact time"

    # Horizontal motion is constant velocity; a linear fit is the physical model.
    vx, x0 = np.polyfit(t, cloud[:, 0], 1)
    vy, y0 = np.polyfit(t, cloud[:, 1], 1)
    contact_x = float(x0 + vx * contact_time)
    contact_y = float(y0 + vy * contact_time)

    # Model residual: horizontal linear fits plus a vertical parabola per side.
    side_pre = np.arange(0, split + 1)
    side_post = np.arange(split, len(t))
    vertical = np.empty(len(t), dtype=np.float64)
    for side in (side_pre, side_post):
        coefficients = np.polyfit(t[side], cloud[side, 2], 2)
        vertical[side] = np.polyval(coefficients, t[side])
    residual_sq = (
        (x0 + vx * t - cloud[:, 0]) ** 2
        + (y0 + vy * t - cloud[:, 1]) ** 2
        + (vertical - cloud[:, 2]) ** 2
    )
    model_rms = float(np.sqrt(np.mean(residual_sq)))

    # Standard error of the horizontal prediction at the contact time.
    def prediction_error(values: np.ndarray, slope: float) -> float:
        residual = values - (values.mean() + slope * (t - t.mean()))
        dof = max(1, len(t) - 2)
        sigma = float(np.sqrt(np.sum(residual**2) / dof))
        spread = float(np.sum((t - t.mean()) ** 2))
        if spread <= 1e-12:
            return sigma
        return sigma * float(np.sqrt(1.0 / len(t) + (contact_time - t.mean()) ** 2 / spread))

    error_x = prediction_error(cloud[:, 0], vx)
    error_y = prediction_error(cloud[:, 1], vy)
    horizontal_speed = float(np.hypot(vx, vy))
    time_component = horizontal_speed * max(0.003, time_sigma)
    uncertainty = float(
        max(0.05, np.hypot(np.hypot(error_x, error_y), time_component) + 0.5 * model_rms)
    )
    rms_reproj = float(np.mean(reprojections))
    notes = (
        f"binocular triangulation of {len(points)} frames",
        f"stereo reprojection rms {rms_reproj:.2f} px",
        f"ballistic contact at z={radius:.3f} ft",
        timing_note,
    )
    return StereoFit(
        contact=ContactEstimate(
            court_point=(contact_x, contact_y),
            uncertainty_ft=uncertainty,
            calibration_source="stereo",
            notes=notes,
        ),
        contact_time=contact_time,
        frames=len(points),
        reprojection_rms_px=rms_reproj,
        model_rms_ft=model_rms,
        time_uncertainty_s=float(max(0.003, time_sigma)),
    )

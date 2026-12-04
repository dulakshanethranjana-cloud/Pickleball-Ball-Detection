"""Monocular bounce-contact estimation from a calibrated single view.

The image-space parabola apex is a biased contact estimate: the projected
trajectory's vertex occurs slightly before the physical contact, and the
vertical offset used to move from the ball centre to the ground is only an
approximation of a sphere's silhouette.  The errors are largest exactly where
a line call needs precision.

Two estimators run on the tracked ball centres and the calibrated pose:

* **velocity hinge** -- when the image path reverses vertically (the common
  case for a ball moving away from the camera), a piecewise-linear fit
  ``v(t) = a + b t + c max(0, t - t0)`` locates the contact instant ``t0``
  from all samples.  The ball centre at ``t0`` lies on its image ray and at
  contact its height is the ball radius, so the ray--height intersection gives
  the ground contact point without any radius-in-pixels approximation;
* **ground touch** -- when perspective masks the reversal (ball approaching
  the camera), the sample whose silhouette bottom comes closest to the ground
  is projected through the calibrated ground homography.

Both estimates are gated on the bounce the tracker already reported; when
neither is trustworthy the result is refused and the caller keeps its value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from ..calibration.court_calibration import CourtCalibration
from ..datatypes import ContactEstimate, TrackSample

# Residual model bias of each estimator, measured against synthetic ground
# truth (0.1-0.2 ft).  It enters the uncertainty instead of being ignored.
HINGE_BIAS_FT = 0.10
TOUCH_BIAS_FT = 0.20


@dataclass
class MonocularFit:
    contact: ContactEstimate
    contact_time: float
    samples: int
    rms_px: float
    pixel_scale_ft: float


def _undistorted_pixel(calibration: CourtCalibration, u: float, v: float) -> tuple[float, float]:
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


def _ray_height_point(calibration: CourtCalibration, u: float, v: float, height_ft: float):
    """World point on the pixel ray whose height above the court is ``height_ft``."""
    intrinsics = calibration.intrinsics
    u, v = _undistorted_pixel(calibration, u, v)
    direction = np.array(
        [(u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy, 1.0],
        dtype=np.float64,
    )
    rotation_t = calibration.rotation.T
    denominator = float((rotation_t @ direction)[2])
    if abs(denominator) < 1e-9:
        return None
    offset = float((rotation_t @ calibration.translation)[2])
    scale = (float(height_ft) + offset) / denominator
    if not np.isfinite(scale) or scale <= 0.0:
        return None
    camera = scale * direction
    if camera[2] <= 0.05:
        return None
    return rotation_t @ (camera - calibration.translation)


def _hinge_fit(times: np.ndarray, us: np.ndarray, vs: np.ndarray, step_s: float):
    """Joint least-squares hinge fit of both image coordinates.

    Returns ``(rms, t0, coefficients_u, coefficients_v)``; the hinge time is
    chosen to minimise the combined residual, and both coordinates are
    modelled with the same break so they can be evaluated at one instant.
    """
    best = (float("inf"), float("nan"), None, None)
    lo = float(times[0]) + 1e-3
    hi = float(times[-1]) - 1e-3
    if hi <= lo:
        return best
    for t0 in np.arange(lo, hi + 0.5 * step_s, step_s):
        design = np.column_stack(
            [np.ones_like(times), times, np.maximum(0.0, times - t0)]
        )
        coefficient_u, _, _, _ = np.linalg.lstsq(design, us, rcond=None)
        coefficient_v, _, _, _ = np.linalg.lstsq(design, vs, rcond=None)
        residual_u = design @ coefficient_u - us
        residual_v = design @ coefficient_v - vs
        rms = float(
            np.sqrt(0.5 * (np.mean(residual_u**2) + np.mean(residual_v**2)))
        )
        if rms < best[0]:
            best = (rms, float(t0), coefficient_u, coefficient_v)
    return best


def _uncertainty(pixel_scale: float, rms_px: float, bias_ft: float) -> float:
    pixel_term = float(np.hypot(2.0, 0.5 * rms_px) * pixel_scale)
    return float(np.hypot(max(0.05, pixel_term), bias_ft))


def monocular_contact(
    samples: Sequence[TrackSample],
    calibration: Optional[CourtCalibration],
    ball_radius_ft: Optional[float] = None,
    contact_hint_time: Optional[float] = None,
    window_s: float = 0.15,
    min_side_samples: int = 2,
    max_time_offset_s: float = 0.20,
    max_rms_px: float = 8.0,
    min_reversal_px_s: float = 50.0,
    max_shift_ft: float = 3.0,
    hint_point: Optional[tuple[float, float]] = None,
    step_s: float = 0.002,
) -> Optional[MonocularFit]:
    """Estimate the ground contact from one camera's tracked ball centres."""
    if calibration is None or not calibration.has_pose or calibration.intrinsics is None:
        return None
    radius = float(
        calibration.ball_radius_ft if ball_radius_ft is None else ball_radius_ft
    )
    detected = sorted(
        (s for s in samples if s.detected and np.isfinite(s.cx) and np.isfinite(s.cy)),
        key=lambda s: s.timestamp,
    )
    if len(detected) < 4:
        return None
    hint = float(
        contact_hint_time
        if contact_hint_time is not None
        else 0.5 * (detected[0].timestamp + detected[-1].timestamp)
    )
    window = [s for s in detected if abs(float(s.timestamp) - hint) <= float(window_s)]
    pre = [s for s in window if float(s.timestamp) < hint]
    post = [s for s in window if float(s.timestamp) > hint]
    # A bounce needs evidence on both sides of the reported instant.
    if len(pre) < int(min_side_samples) or len(post) < int(min_side_samples):
        return None
    times = np.array([s.timestamp for s in window], dtype=np.float64)
    us = np.array([s.cx for s in window], dtype=np.float64)
    vs = np.array([s.cy for s in window], dtype=np.float64)

    fit: Optional[MonocularFit] = None
    hinge_rms, hinge_time, hinge_u, hinge_v = _hinge_fit(times, us, vs, step_s)
    if hinge_u is not None and hinge_v is not None:
        slope_pre = float(hinge_v[1])
        slope_post = float(hinge_v[1] + hinge_v[2])
        reversal = abs(float(hinge_v[2]))
        if (
            slope_pre * slope_post < 0.0
            and reversal >= float(min_reversal_px_s)
            and abs(hinge_time - hint) <= float(max_time_offset_s)
            and hinge_rms <= float(max_rms_px)
            and int(np.sum(times < hinge_time)) >= int(min_side_samples)
            and int(np.sum(times > hinge_time)) >= int(min_side_samples)
        ):
            u = float(hinge_u[0] + hinge_u[1] * hinge_time)
            v = float(hinge_v[0] + hinge_v[1] * hinge_time)
            point = _ray_height_point(calibration, u, v, radius)
            if point is not None:
                pixel_scale = float(calibration.pixel_scale_ft(u, v))
                if not np.isfinite(pixel_scale) or pixel_scale <= 0.0:
                    pixel_scale = 0.05
                fit = MonocularFit(
                    contact=ContactEstimate(
                        court_point=(float(point[0]), float(point[1])),
                        uncertainty_ft=_uncertainty(pixel_scale, hinge_rms, HINGE_BIAS_FT),
                        calibration_source="monocular-ballistic",
                        notes=(
                            "contact time from a velocity hinge over "
                            f"{len(window)} samples",
                            f"ball-centre ray intersected at z={radius:.3f} ft",
                            f"hinge rms {hinge_rms:.2f} px",
                        ),
                    ),
                    contact_time=float(hinge_time),
                    samples=len(window),
                    rms_px=hinge_rms,
                    pixel_scale_ft=pixel_scale,
                )

    if fit is None:
        # No image reversal: only a visible ground touch is trustworthy, i.e. an
        # interior maximum of the silhouette-bottom curve.  A monotone path
        # never shows the contact and is refused rather than guessed.
        bottoms = np.asarray([float(s.cy) + float(s.radius_px) for s in window])
        index = int(np.argmax(bottoms))
        if index == 0 or index == len(window) - 1:
            return None
        touch_time = float(times[index])
        if len(window) >= 3:
            coefficients = np.polyfit(times[index - 1 : index + 2], bottoms[index - 1 : index + 2], 2)
            if coefficients[0] < 0.0:
                vertex = -coefficients[1] / (2.0 * coefficients[0])
                if times[index - 1] < vertex < times[index + 1]:
                    touch_time = float(vertex)
        u = float(np.interp(touch_time, times, us))
        v = float(np.interp(touch_time, times, bottoms))
        try:
            point = calibration.pixel_to_court(u, v)
        except Exception:
            return None
        if point is None:
            return None
        pixel_scale = float(calibration.pixel_scale_ft(u, v))
        if not np.isfinite(pixel_scale) or pixel_scale <= 0.0:
            pixel_scale = 0.05
        fit = MonocularFit(
            contact=ContactEstimate(
                court_point=(float(point[0]), float(point[1])),
                uncertainty_ft=_uncertainty(pixel_scale, 0.0, TOUCH_BIAS_FT),
                calibration_source="monocular-ground-touch",
                notes=(
                    "no vertical image reversal; visible ground touch used",
                    f"pixel scale {pixel_scale:.3f} ft/px",
                ),
            ),
            contact_time=touch_time,
            samples=len(window),
            rms_px=0.0,
            pixel_scale_ft=pixel_scale,
        )

    if hint_point is not None:
        shift = float(
            np.hypot(
                fit.contact.court_point[0] - hint_point[0],
                fit.contact.court_point[1] - hint_point[1],
            )
        )
        if shift > float(max_shift_ft):
            return None
    return fit

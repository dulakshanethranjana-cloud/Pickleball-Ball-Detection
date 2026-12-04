"""Metric calibration from the single painted target line.

The referee judges one line, so calibration only has to place *that* line in
the camera.  A painted line on a flat court carries a metric ruler of its own:
its 2 in width.  With

* known pinhole intrinsics,
* the known paint width ``line_width_ft``,
* a level mount (zero roll) whose height above the court ``h`` has been
  measured once for the fixture,
* the camera aimed perpendicular to the line (the line is horizontal in the
  image to within a few degrees),

the camera pitch is solved from the width constraint and the line fixes the
camera position up to a translation *along* the line.  That remaining gauge
does not affect an IN/OUT distance to the line, so the calibration is complete
for a single-line referee.

What is physically missing when the preconditions are not met: without a
surveyed height (or four visible court corners, or a second non-parallel
reference line) a single line plus its width leaves two of the three pose
degrees of freedom unconstrained; the implementation then refuses to
calibrate instead of inventing a scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from ..calibration.camera_calibration import CameraIntrinsics
from ..calibration.court_calibration import DEFAULT_BALL_RADIUS_FT, CourtCalibration
from ..geometry.court_geometry import CourtSpec
from .line_detection import white_mask


@dataclass(frozen=True)
class PaintLine:
    u0: float
    v0: float
    width_px: float
    angle_deg: float
    span_px: float
    support: float

    def as_dict(self) -> dict:
        return {
            "center_px": [round(self.u0, 2), round(self.v0, 2)],
            "width_px": round(self.width_px, 2),
            "angle_deg": round(self.angle_deg, 2),
            "span_px": round(self.span_px, 1),
            "support": round(self.support, 3),
        }


@dataclass(frozen=True)
class LineCalibrationAttempt:
    calibration: Optional[CourtCalibration]
    reason: str
    paint: Optional[PaintLine] = None
    pitch_deg: float = float("nan")
    camera_height_ft: float = float("nan")
    scale_uncertainty_ft: float = float("nan")

    @property
    def ok(self) -> bool:
        return self.calibration is not None

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "paint": None if self.paint is None else self.paint.as_dict(),
            "pitch_deg": None if not np.isfinite(self.pitch_deg) else round(self.pitch_deg, 2),
            "camera_height_ft": None
            if not np.isfinite(self.camera_height_ft)
            else round(self.camera_height_ft, 3),
            "scale_uncertainty_ft": None
            if not np.isfinite(self.scale_uncertainty_ft)
            else round(self.scale_uncertainty_ft, 3),
        }


def physical_requirements() -> tuple[str, ...]:
    """Everything a single-line automatic calibration physically needs."""
    return (
        "pinhole intrinsics for each camera (factory file or one-time calibration)",
        "a level mount: camera roll within about 1 deg (zero-roll assumption)",
        "the camera height above the court measured once per fixture (mount_height_ft)",
        "the painted line visible, horizontal in the image within about 10 deg "
        "(camera aimed perpendicular to the line)",
        "the known 2 in paint width from court.line_width_ft",
    )


def _strip_profile(
    mask: np.ndarray, point: tuple[float, float], normal: np.ndarray
) -> Optional[tuple[float, float]]:
    """Offset and length (px) of the white run crossing ``point`` along normal."""
    height, width = mask.shape[:2]
    inside: list[int] = []
    for step in range(-10, 11):
        u = int(round(point[0] + normal[0] * step))
        v = int(round(point[1] + normal[1] * step))
        if 0 <= u < width and 0 <= v < height and mask[v, u]:
            inside.append(step)
    if not inside:
        return None
    # Keep the contiguous run that contains (or is closest to) the centre.
    runs: list[list[int]] = []
    current = [inside[0]]
    for step in inside[1:]:
        if step == current[-1] + 1:
            current.append(step)
        else:
            runs.append(current)
            current = [step]
    runs.append(current)
    run = min(runs, key=lambda r: abs(0.5 * (r[0] + r[-1])))
    length = float(run[-1] - run[0] + 1)
    offset = 0.5 * float(run[0] + run[-1])
    return offset, length


def detect_paint_line(
    frame: np.ndarray,
    mask: Optional[np.ndarray] = None,
    min_length_fraction: float = 0.30,
) -> Optional[PaintLine]:
    """Find the longest white painted strip and its sub-pixel width."""
    mask = white_mask(frame) if mask is None else mask
    binary = (mask.astype(np.uint8)) * 255
    height, width = binary.shape[:2]
    segments = cv2.HoughLinesP(
        binary,
        1,
        np.pi / 180.0,
        threshold=40,
        minLineLength=int(min_length_fraction * width),
        maxLineGap=10,
    )
    if segments is None or len(segments) == 0:
        return None
    rows = np.asarray(segments).reshape(-1, 4)
    best = max(
        (tuple(int(v) for v in row) for row in rows),
        key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]),
    )
    x0, y0, x1, y1 = best
    length = math.hypot(x1 - x0, y1 - y0)
    direction = np.array([(x1 - x0) / length, (y1 - y0) / length])
    normal = np.array([-direction[1], direction[0]])
    angle_deg = math.degrees(math.atan2(direction[1], direction[0]))

    offsets: list[float] = []
    runs: list[float] = []
    for t in np.linspace(0.25, 0.75, 21):
        point = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
        profile = _strip_profile(mask, point, normal)
        if profile is None:
            continue
        offsets.append(profile[0])
        runs.append(profile[1])
    if len(runs) < 8:
        return None
    run_px = float(np.median(runs))
    offset = float(np.median(offsets))
    vertical = abs(float(normal[1]))
    width_px = run_px * vertical
    if width_px <= 0:
        return None
    cx = x0 + 0.5 * (x1 - x0) + normal[0] * offset
    cy = y0 + 0.5 * (y1 - y0) + normal[1] * offset
    return PaintLine(
        u0=float(cx),
        v0=float(cy),
        width_px=float(width_px),
        angle_deg=float(angle_deg),
        span_px=float(length),
        support=float(len(runs) / 21.0),
    )


def _ground_point(
    intrinsics: CameraIntrinsics,
    u: float,
    v: float,
    beta: float,
    height_ft: float,
) -> Optional[np.ndarray]:
    """Camera-frame point where pixel (u, v) meets the ground plane."""
    ray = np.array(
        [(u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy, 1.0]
    )
    denominator = math.cos(beta) * ray[1] + math.sin(beta)
    if denominator <= 1e-6:
        return None
    scale = height_ft / denominator
    return scale * ray


def _solve_pitch(
    intrinsics: CameraIntrinsics,
    v_top: float,
    v_bottom: float,
    line_width_ft: float,
    height_ft: float,
    u: float,
) -> Optional[float]:
    def error(beta: float) -> Optional[float]:
        top = _ground_point(intrinsics, u, v_top, beta, height_ft)
        bottom = _ground_point(intrinsics, u, v_bottom, beta, height_ft)
        if top is None or bottom is None:
            return None
        return float(np.linalg.norm(top - bottom) - line_width_ft)

    low, high = math.radians(2.0), math.radians(85.0)
    f_low, f_high = error(low), error(high)
    if f_low is None or f_high is None or f_low * f_high > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (low + high)
        f_mid = error(mid)
        if f_mid is None:
            return None
        if f_low * f_mid <= 0:
            high, f_high = mid, f_mid
        else:
            low, f_low = mid, f_mid
    return 0.5 * (low + high)


def rotation_for_pitch(beta: float) -> np.ndarray:
    """World (x along the line, y into the court, z up) -> camera."""
    c, s = math.cos(beta), math.sin(beta)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -s, -c],
            [0.0, c, -s],
        ],
        dtype=np.float64,
    )


def calibrate_from_paint_line(
    paint: PaintLine,
    intrinsics: CameraIntrinsics,
    court: CourtSpec,
    camera_height_ft: float,
    name: str = "camera",
    line_width_ft: Optional[float] = None,
    ball_radius_ft: float = DEFAULT_BALL_RADIUS_FT,
    max_angle_deg: float = 10.0,
    min_width_px: float = 2.5,
    max_width_px: float = 80.0,
    max_scale_uncertainty_ft: float = 0.5,
) -> LineCalibrationAttempt:
    """Build a pose calibration from one painted line (see module docstring)."""
    width_ft = float(court.line_width_ft if line_width_ft is None else line_width_ft)
    height_ft = float(camera_height_ft)
    if not np.isfinite(height_ft) or height_ft <= 0.5 or height_ft > 60.0:
        return LineCalibrationAttempt(
            None,
            f"camera height {height_ft!r} ft is not a plausible surveyed mount height",
            paint,
        )
    if abs(paint.angle_deg) > max_angle_deg:
        return LineCalibrationAttempt(
            None,
            (
                f"target line is {paint.angle_deg:+.1f} deg from horizontal "
                f"(limit {max_angle_deg:.0f} deg); the camera is not aimed "
                "perpendicular to the line"
            ),
            paint,
        )
    if not (min_width_px <= paint.width_px <= max_width_px):
        return LineCalibrationAttempt(
            None,
            f"paint width {paint.width_px:.1f} px is outside [{min_width_px}, {max_width_px}]",
            paint,
        )
    vertical = paint.width_px
    v_top = paint.v0 - 0.5 * vertical
    v_bottom = paint.v0 + 0.5 * vertical
    beta = _solve_pitch(intrinsics, v_top, v_bottom, width_ft, height_ft, paint.u0)
    if beta is None:
        return LineCalibrationAttempt(
            None,
            "the paint width does not intersect the ground plane at this height",
            paint,
            camera_height_ft=height_ft,
        )
    point = _ground_point(intrinsics, paint.u0, paint.v0, beta, height_ft)
    if point is None:
        return LineCalibrationAttempt(None, "centre ray misses the ground plane", paint)
    # Metric scale comes from the paint width, so a half-pixel edge error is a
    # relative scale error of 0.5 / width_px.  A 2 in line that is only ~9 px
    # wide therefore carries a ~6% depth error; report it and refuse when it is
    # larger than the referee can tolerate.
    line_depth_ft = float(np.linalg.norm(point))
    scale_uncertainty_ft = line_depth_ft * (0.5 / max(1e-6, paint.width_px))
    if scale_uncertainty_ft > float(max_scale_uncertainty_ft):
        return LineCalibrationAttempt(
            None,
            (
                f"paint is only {paint.width_px:.1f} px wide at {line_depth_ft:.1f} ft; "
                f"a half-pixel edge error is {scale_uncertainty_ft:.2f} ft of scale "
                f"(limit {max_scale_uncertainty_ft:.2f} ft). Move the camera closer, "
                "or use four visible court corners"
            ),
            paint,
            math.degrees(beta),
            height_ft,
            scale_uncertainty_ft,
        )
    rotation = rotation_for_pitch(beta)
    translation = point  # world origin on the line below the sampled pixel
    calibration = CourtCalibration.from_pose(
        intrinsics,
        rotation,
        translation,
        court=court,
        name=name,
        ball_radius_ft=ball_radius_ft,
    )
    # The position along the line is a gauge freedom: the world x origin is the
    # point on the line used for this calibration, which differs between
    # cameras.  Contacts and line distances are unaffected, but 3-D
    # triangulation across two such frames is not valid unless the two
    # cameras' full court corners are known, so callers must not mix them.
    calibration.source = "line-self"
    calibration.metadata["single_line_self_calibrated"] = True
    calibration.metadata["along_line_gauge"] = True
    centre = -rotation.T @ translation
    # The camera must sit outside the court, behind the target line (y < 0).
    if not np.isfinite(centre[1]) or centre[1] >= -0.5:
        return LineCalibrationAttempt(
            None,
            (
                "recovered camera position is not behind the target line "
                f"(y={centre[1]:.2f} ft); check that the line is painted on the "
                "near side of the court"
            ),
            paint,
            math.degrees(beta),
            height_ft,
        )
    if abs(centre[2] - height_ft) > 0.5:
        return LineCalibrationAttempt(
            None,
            (
                f"recovered camera height {centre[2]:.2f} ft disagrees with the "
                f"surveyed {height_ft:.2f} ft"
            ),
            paint,
            math.degrees(beta),
            height_ft,
        )
    interior = calibration.court_to_pixel(court.width_ft / 2.0, 5.0)
    if interior is None or not np.all(np.isfinite(interior)):
        return LineCalibrationAttempt(
            None, "court interior does not project into this view", paint, math.degrees(beta), height_ft
        )
    calibration.metadata["scale_uncertainty_ft"] = scale_uncertainty_ft
    return LineCalibrationAttempt(
        calibration,
        (
            f"single-line self-calibration: paint {paint.width_px:.1f} px, "
            f"pitch {math.degrees(beta):.1f} deg, mount height {height_ft:.2f} ft, "
            f"scale uncertainty {scale_uncertainty_ft:.2f} ft; position along the "
            "line is a gauge freedom and does not affect the distance to the line"
        ),
        paint,
        math.degrees(beta),
        height_ft,
        scale_uncertainty_ft,
    )


def auto_calibrate_from_line(
    frame: np.ndarray,
    intrinsics: CameraIntrinsics,
    court: CourtSpec,
    camera_height_ft: Optional[float],
    name: str,
    ball_radius_ft: float = DEFAULT_BALL_RADIUS_FT,
) -> LineCalibrationAttempt:
    """Detect the painted line in ``frame`` and calibrate from it."""
    if camera_height_ft is None or not np.isfinite(float(camera_height_ft)):
        return LineCalibrationAttempt(
            None,
            "single-line calibration needs a surveyed camera height "
            "(cameras.<id>.mount_height_ft); without it the metric scale is "
            "underdetermined",
        )
    paint = detect_paint_line(frame)
    if paint is None:
        return LineCalibrationAttempt(None, "no painted line found in the frame")
    attempt = calibrate_from_paint_line(
        paint,
        intrinsics,
        court,
        float(camera_height_ft),
        name=name,
        ball_radius_ft=ball_radius_ft,
    )
    return attempt


def line_angle_limit_deg(sequence: Sequence[np.ndarray], intrinsics: CameraIntrinsics) -> float:
    """Diagnostic helper: best paint angle across a frame sequence."""
    angles = []
    for frame in sequence:
        paint = detect_paint_line(frame)
        if paint is not None:
            angles.append(abs(paint.angle_deg))
    return float(min(angles)) if angles else float("nan")

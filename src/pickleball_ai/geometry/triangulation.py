"""Camera projection, ray/plane intersection and optional two-view triangulation.

Conventions follow OpenCV: ``R``/``t`` map world points into camera
coordinates, ``X_cam = R @ X_world + t``.  The camera looks along +Z in
camera coordinates and the image origin is top-left.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def look_at(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)):
    """Build world->camera rotation and translation for a camera at ``eye``."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = target - eye
    norm = np.linalg.norm(forward)
    if norm < 1e-9:
        raise ValueError("eye and target must differ")
    forward /= norm
    right = np.cross(forward, up)
    rnorm = np.linalg.norm(right)
    if rnorm < 1e-9:
        # Camera looking straight down/up: choose another reference axis.
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        rnorm = np.linalg.norm(right)
    right /= rnorm
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    rotation = np.vstack([right, down, forward])
    translation = -rotation @ eye
    return rotation, translation


def camera_center(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return -np.asarray(rotation, dtype=np.float64).T @ np.asarray(translation, dtype=np.float64)


def project_point(point: Sequence[float], k: np.ndarray, rotation: np.ndarray, translation: np.ndarray):
    xw = np.asarray(point, dtype=np.float64)
    xc = np.asarray(rotation, dtype=np.float64) @ xw + np.asarray(translation, dtype=np.float64)
    if abs(xc[2]) < 1e-9:
        return None
    uv = k @ (xc / xc[2])
    return float(uv[0]), float(uv[1])


def project_points(points: Sequence[Sequence[float]], k: np.ndarray, rotation: np.ndarray, translation: np.ndarray):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    r = np.asarray(rotation, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64)
    cam = pts @ r.T + t
    z = cam[:, 2]
    uv = cam[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None]
    return uv @ np.asarray(k, dtype=np.float64)[:2, :2].T + np.asarray(k, dtype=np.float64)[:2, 2]


def pixel_ray_world(k: np.ndarray, rotation: np.ndarray, translation: np.ndarray, u: float, v: float):
    """Return (origin, unit_direction) of the ray through pixel (u, v)."""
    k_inv = np.linalg.inv(np.asarray(k, dtype=np.float64))
    ray_cam = k_inv @ np.array([u, v, 1.0])
    r = np.asarray(rotation, dtype=np.float64)
    direction = r.T @ ray_cam
    direction /= np.linalg.norm(direction)
    origin = camera_center(r, translation)
    return origin, direction


def intersect_ray_plane(
    k: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    u: float,
    v: float,
    height: float = 0.0,
):
    """Intersect the pixel ray with the horizontal world plane z = height."""
    origin, direction = pixel_ray_world(k, rotation, translation, u, v)
    if abs(direction[2]) < 1e-9:
        return None
    s = (height - origin[2]) / direction[2]
    if s <= 0:
        return None
    point = origin + s * direction
    return float(point[0]), float(point[1]), float(point[2])


def ground_contact_from_center_pixel(
    k: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    u: float,
    v: float,
    ball_radius_ft: float,
):
    """Ground contact for a ball whose *centre* projects to (u, v).

    At contact the ball centre is one radius above the court plane, so the
    intersection of the centre ray with z = radius is the ball centre; dropping
    it vertically gives the exact ground contact point.
    """
    center = intersect_ray_plane(k, rotation, translation, u, v, height=ball_radius_ft)
    if center is None:
        return None
    return float(center[0]), float(center[1])


def triangulate_point(
    k1: np.ndarray,
    r1: np.ndarray,
    t1: np.ndarray,
    uv1: Sequence[float],
    k2: np.ndarray,
    r2: np.ndarray,
    t2: np.ndarray,
    uv2: Sequence[float],
):
    """Linear (DLT) triangulation of one 3-D point from two views."""
    p1 = np.hstack([np.asarray(k1, dtype=np.float64), np.zeros((3, 1))]) @ np.hstack(
        [np.asarray(r1, dtype=np.float64), np.asarray(t1, dtype=np.float64).reshape(3, 1)]
    )
    p2 = np.hstack([np.asarray(k2, dtype=np.float64), np.zeros((3, 1))]) @ np.hstack(
        [np.asarray(r2, dtype=np.float64), np.asarray(t2, dtype=np.float64).reshape(3, 1)]
    )
    u1, v1 = float(uv1[0]), float(uv1[1])
    u2, v2 = float(uv2[0]), float(uv2[1])
    a = np.vstack(
        [
            u1 * p1[2] - p1[0],
            v1 * p1[2] - p1[1],
            u2 * p2[2] - p2[0],
            v2 * p2[2] - p2[1],
        ]
    )
    _, _, vt = np.linalg.svd(a)
    x = vt[-1]
    if abs(x[3]) < 1e-12:
        return None
    return tuple(float(v) for v in (x[:3] / x[3]))

"""Two-view triangulation with reprojection / epipolar quality metrics.

Uses the world-frame stereo calibration (X_cam_i = R_i @ X_world + t_i).
Detections are undistorted to pinhole pixel coordinates before the DLT.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

import cv2
import numpy as np

from calibration.stereo_calibration import StereoCalibration


@dataclass
class TriangulationResult:
    ok: bool
    X: tuple[float, float, float] | None
    reproj_error_px: float
    epipolar_error_px: float
    confidence: float
    depth1_m: float = 0.0
    depth2_m: float = 0.0
    message: str = ""

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["X"] = list(self.X) if self.X is not None else None
        return d


class Triangulator:
    def __init__(self, stereo: StereoCalibration, *, max_reproj_px: float = 8.0,
                 max_epipolar_px: float = 6.0, min_depth_m: float = 0.3,
                 max_depth_m: float = 45.0, min_height_m: float = -0.5,
                 max_height_m: float = 12.0) -> None:
        self.stereo = stereo
        self.P1 = stereo.projection_matrix(1)
        self.P2 = stereo.projection_matrix(2)
        self.K1, self.D1 = stereo.camera1.K(), stereo.camera1.D()
        self.K2, self.D2 = stereo.camera2.K(), stereo.camera2.D()
        self.max_reproj_px = float(max_reproj_px)
        self.max_epipolar_px = float(max_epipolar_px)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.min_height_m = float(min_height_m)
        self.max_height_m = float(max_height_m)
        R_rel, T_rel = stereo.relative_pose()
        Tx = np.array([[0, -T_rel[2], T_rel[1]], [T_rel[2], 0, -T_rel[0]], [-T_rel[1], T_rel[0], 0]])
        self.F = np.linalg.inv(self.K2).T @ Tx @ R_rel @ np.linalg.inv(self.K1)
        self.focal_avg = 0.5 * (stereo.camera1.fx + stereo.camera2.fx)

    def _undistort(self, cam: int, uv) -> np.ndarray:
        pts = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
        K, D = (self.K1, self.D1) if cam == 1 else (self.K2, self.D2)
        if not np.any(np.abs(D) > 1e-12):
            return pts.reshape(2)
        out = cv2.undistortPoints(pts, K, D, P=K)
        return out.reshape(2)

    def triangulate(self, uv1, uv2, *, sync_dt_s: float | None = None,
                    sync_tol_s: float = 0.05) -> TriangulationResult:
        u1 = self._undistort(1, uv1)
        u2 = self._undistort(2, uv2)
        P1, P2 = self.P1, self.P2
        A = np.vstack([
            u1[0] * P1[2] - P1[0],
            u1[1] * P1[2] - P1[1],
            u2[0] * P2[2] - P2[0],
            u2[1] * P2[2] - P2[1],
        ])
        try:
            _, _, Vt = np.linalg.svd(A)
        except np.linalg.LinAlgError:
            return TriangulationResult(False, None, float("inf"), float("inf"), 0.0,
                                       message="SVD failed")
        Xh = Vt[-1]
        if abs(Xh[3]) < 1e-12:
            return TriangulationResult(False, None, float("inf"), float("inf"), 0.0,
                                       message="point at infinity")
        X = Xh[:3] / Xh[3]

        # Depths / cheirality.
        Xc1 = self.stereo.R1 @ X + self.stereo.t1
        Xc2 = self.stereo.R2 @ X + self.stereo.t2
        d1, d2 = float(Xc1[2]), float(Xc2[2])
        if d1 <= 0 or d2 <= 0:
            return TriangulationResult(False, tuple(X.tolist()), float("inf"), float("inf"), 0.0, d1, d2,
                                       "point is behind a camera (negative depth)")
        if not (self.min_depth_m <= d1 <= self.max_depth_m and self.min_depth_m <= d2 <= self.max_depth_m):
            return TriangulationResult(False, tuple(X.tolist()), float("inf"), float("inf"), 0.0, d1, d2,
                                       f"depth out of range ({d1:.2f} m, {d2:.2f} m)")
        if X[2] < self.min_height_m or X[2] > self.max_height_m:
            return TriangulationResult(False, tuple(X.tolist()), float("inf"), float("inf"), 0.0, d1, d2,
                                       f"height {X[2]:.2f} m outside plausible range")

        # Reprojection error (undistorted pixel space).
        def reproj(cam: int, K, u):
            R, t = self.stereo.pose(cam)
            Xc = R @ X + t
            p = K @ (Xc / Xc[2])
            return float(math.hypot(p[0] - u[0], p[1] - u[1]))
        r1 = reproj(1, self.K1, u1)
        r2 = reproj(2, self.K2, u2)
        reproj_px = 0.5 * (r1 + r2)

        # Sampson distance in pixels (F already maps pixel homogeneous coordinates).
        x1 = np.array([u1[0], u1[1], 1.0])
        x2 = np.array([u2[0], u2[1], 1.0])
        Fx1 = self.F @ x1
        Ftx2 = self.F.T @ x2
        num = float(x2 @ Fx1) ** 2
        den = float(Fx1[0] ** 2 + Fx1[1] ** 2 + Ftx2[0] ** 2 + Ftx2[1] ** 2)
        sampson_px = math.sqrt(num / den) if den > 1e-15 else float("inf")

        conf = math.exp(-0.5 * (reproj_px / self.max_reproj_px) ** 2) * \
               math.exp(-0.5 * (sampson_px / self.max_epipolar_px) ** 2)
        if sync_dt_s is not None and sync_tol_s > 0:
            conf *= math.exp(-0.5 * (abs(sync_dt_s) / sync_tol_s) ** 2)
        conf = float(max(0.0, min(1.0, conf)))
        ok = reproj_px <= self.max_reproj_px and sampson_px <= self.max_epipolar_px
        msg = "ok" if ok else f"quality gate failed (reproj {reproj_px:.2f} px, epipolar {sampson_px:.2f} px)"
        if not ok:
            conf = min(conf, 0.2)
        return TriangulationResult(ok, tuple(float(v) for v in X), float(reproj_px), float(sampson_px),
                                   conf, d1, d2, msg)

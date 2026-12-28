"""Stereo calibration: camera poses in the world frame + rectification support.

Convention (matches OpenCV):
  X_cam_i = R_i @ X_world + t_i     (i = 1, 2)
  camera looks along +Z, +X right, +Y down
  relative pose (camera 2 w.r.t. camera 1): X_cam_2 = R_rel @ X_cam_1 + T_rel
  projection matrix P_i = K_i @ [R_i | t_i]
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np

from calibration.camera_calibration import Intrinsics


def extrinsics_from_look_at(eye, target, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """World->camera rotation R and translation t for a camera at ``eye`` looking at ``target``."""
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = np.asarray(up, dtype=np.float64).reshape(3)
    z = target - eye
    nz = np.linalg.norm(z)
    if nz < 1e-9:
        raise ValueError("eye and target must differ")
    z = z / nz
    x = np.cross(z, up)
    nx = np.linalg.norm(x)
    if nx < 1e-9:  # looking straight up/down: pick an arbitrary perpendicular axis
        alt = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = np.cross(z, alt)
        nx = np.linalg.norm(x)
    x = x / nx
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    t = -R @ eye
    return R, t


def _orthonormalize(R: np.ndarray) -> tuple[np.ndarray, float]:
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    err = float(np.linalg.norm(R - Rn))
    return Rn, err


@dataclass
class StereoCalibration:
    camera1: Intrinsics
    camera2: Intrinsics
    R1: np.ndarray = field(default_factory=lambda: np.eye(3))
    t1: np.ndarray = field(default_factory=lambda: np.zeros(3))
    R2: np.ndarray = field(default_factory=lambda: np.eye(3))
    t2: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rms: float | None = None
    source: str = "unknown"
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_relative(cls, camera1: Intrinsics, camera2: Intrinsics, R_rel, T_rel,
                      rms: float | None = None, source: str = "relative",
                      metadata: dict | None = None) -> "StereoCalibration":
        return cls(camera1=camera1, camera2=camera2,
                   R1=np.eye(3), t1=np.zeros(3),
                   R2=np.asarray(R_rel, dtype=np.float64).reshape(3, 3),
                   t2=np.asarray(T_rel, dtype=np.float64).reshape(3),
                   rms=rms, source=source, metadata=dict(metadata or {}))

    # ------------------------------------------------------------------ geometry
    def intrinsics(self, cam: int) -> Intrinsics:
        return self.camera1 if int(cam) == 1 else self.camera2

    def pose(self, cam: int) -> tuple[np.ndarray, np.ndarray]:
        return (self.R1, self.t1) if int(cam) == 1 else (self.R2, self.t2)

    def relative_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """R_rel, T_rel with X_cam2 = R_rel @ X_cam1 + T_rel."""
        R_rel = self.R2 @ self.R1.T
        T_rel = self.t2 - R_rel @ self.t1
        return R_rel, T_rel

    def projection_matrix(self, cam: int) -> np.ndarray:
        R, t = self.pose(cam)
        K = self.intrinsics(cam).K()
        return K @ np.hstack([R, t.reshape(3, 1)])

    def camera_center(self, cam: int) -> np.ndarray:
        R, t = self.pose(cam)
        return -R.T @ t

    def baseline_m(self) -> float:
        return float(np.linalg.norm(self.camera_center(2) - self.camera_center(1)))

    def project(self, cam: int, X: np.ndarray) -> np.ndarray:
        """Project world points (N,3) into camera ``cam`` (N,2) pixels, no distortion."""
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        R, t = self.pose(cam)
        Xc = X @ R.T + t
        z = np.where(np.abs(Xc[:, 2]) < 1e-9, 1e-9, Xc[:, 2])
        u = self.intrinsics(cam).fx * Xc[:, 0] / z + self.intrinsics(cam).cx
        v = self.intrinsics(cam).fy * Xc[:, 1] / z + self.intrinsics(cam).cy
        return np.stack([u, v], axis=1)

    def depth(self, cam: int, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        R, t = self.pose(cam)
        return (X @ R.T + t)[:, 2]

    def validate(self) -> dict:
        issues: list[str] = []
        for idx, intr in ((1, self.camera1), (2, self.camera2)):
            if intr.fx <= 0 or intr.fy <= 0:
                issues.append(f"camera{idx}: focal length must be positive")
            if not (intr.width and intr.height):
                issues.append(f"camera{idx}: image size unknown")
        for idx, R in ((1, self.R1), (2, self.R2)):
            if abs(float(np.linalg.det(R)) - 1.0) > 1e-3:
                issues.append(f"camera{idx}: rotation determinant {np.linalg.det(R):.4f} != 1")
        if self.baseline_m() < 0.05:
            issues.append(f"baseline {self.baseline_m():.3f} m is too small for reliable 3D")
        if any("assumed" in str(self.intrinsics(i).source) or "court" in str(self.intrinsics(i).source)
               for i in (1, 2)):
            issues.append("intrinsics were assumed (not measured) - 3D accuracy is not guaranteed")
        if self.rms is None:
            issues.append("no calibration RMS available (calibration not verified against a known 3D target)")
        return {"ok": len(issues) == 0, "issues": issues, "baseline_m": self.baseline_m(),
                "source": self.source}

    def rectify(self, width: int, height: int | None = None, alpha: float = 0.0) -> dict:
        """Relative stereo rectification maps (camera1 at identity in the rectified pair)."""
        if height is None:
            height = max(self.camera1.height, self.camera2.height) or 720
        if not width:
            width = max(self.camera1.width, self.camera2.width) or 1280
        K1, D1 = self.camera1.K(), self.camera1.D()
        K2, D2 = self.camera2.K(), self.camera2.D()
        # stereoRectify expects camera1 at [I|0]; scale intrinsics if the capture size differs.
        if self.camera1.width and self.camera1.height:
            K1 = self.camera1.scale(width, height).K()
        if self.camera2.width and self.camera2.height:
            K2 = self.camera2.scale(width, height).K()
        R_rel, T_rel = self.relative_pose()
        # cv2.stereoRectify requires T as a 3x1 matrix.
        R1r, R2r, P1r, P2r, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (width, height), R_rel,
                                                        T_rel.reshape(3, 1),
                                                        flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
        m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1r, P1r, (width, height), cv2.CV_32FC1)
        m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2r, P2r, (width, height), cv2.CV_32FC1)
        return {"R1": R1r, "R2": R2r, "P1": P1r, "P2": P2r, "Q": Q,
                "map1x": m1x, "map1y": m1y, "map2x": m2x, "map2y": m2y}

    # ------------------------------------------------------------------ IO
    def to_dict(self) -> dict:
        return {
            "format": "pickleball_ai_stereo_calibration", "version": 1,
            "camera1": self.camera1.to_dict(), "camera2": self.camera2.to_dict(),
            "R1": np.asarray(self.R1).tolist(), "t1": np.asarray(self.t1).reshape(3).tolist(),
            "R2": np.asarray(self.R2).tolist(), "t2": np.asarray(self.t2).reshape(3).tolist(),
            "rms": self.rms, "source": self.source, "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StereoCalibration":
        if d.get("format") not in (None, "pickleball_ai_stereo_calibration"):
            raise ValueError("not a Pickleball-AI stereo calibration file")
        return cls(camera1=Intrinsics.from_dict(d["camera1"]), camera2=Intrinsics.from_dict(d["camera2"]),
                   R1=np.array(d.get("R1", np.eye(3)), dtype=np.float64).reshape(3, 3),
                   t1=np.array(d.get("t1", np.zeros(3)), dtype=np.float64).reshape(3),
                   R2=np.array(d.get("R2", np.eye(3)), dtype=np.float64).reshape(3, 3),
                   t2=np.array(d.get("t2", np.zeros(3)), dtype=np.float64).reshape(3),
                   rms=d.get("rms"), source=str(d.get("source", "unknown")),
                   metadata=dict(d.get("metadata", {})))

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path) -> "StereoCalibration":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def calibrate_stereo(images1: list[np.ndarray], images2: list[np.ndarray],
                     pattern_size: tuple[int, int] = (9, 6), square_size_m: float = 0.025) -> StereoCalibration:
    """Chessboard stereo calibration from synchronised image pairs."""
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_m
    obj_points, pts1, pts2 = [], [], []
    size = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for im1, im2 in zip(images1, images2):
        g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY) if im1.ndim == 3 else im1
        g2 = cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY) if im2.ndim == 3 else im2
        ok1, c1 = cv2.findChessboardCorners(g1, pattern_size, None)
        ok2, c2 = cv2.findChessboardCorners(g2, pattern_size, None)
        if not (ok1 and ok2):
            continue
        c1 = cv2.cornerSubPix(g1, c1, (11, 11), (-1, -1), criteria)
        c2 = cv2.cornerSubPix(g2, c2, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        pts1.append(c1)
        pts2.append(c2)
        size = (g1.shape[1], g1.shape[0])
    if len(obj_points) < 5:
        raise ValueError(f"Stereo calibration needs >= 5 synchronised valid pairs, got {len(obj_points)}")
    rms1, K1, D1, _, _ = cv2.calibrateCamera(obj_points, pts1, size, None, None)
    rms2, K2, D2, _, _ = cv2.calibrateCamera(obj_points, pts2, size, None, None)
    flags = cv2.CALIB_FIX_INTRINSIC
    rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_points, pts1, pts2, K1, D1, K2, D2, size, flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-5))
    R, ortho_err = _orthonormalize(np.asarray(R, dtype=np.float64))
    intr1 = Intrinsics(fx=float(K1[0, 0]), fy=float(K1[1, 1]), cx=float(K1[0, 2]), cy=float(K1[1, 2]),
                       distortion=[float(v) for v in D1.ravel()[:5]], width=size[0], height=size[1],
                       rms=float(rms1), source="chessboard")
    intr2 = Intrinsics(fx=float(K2[0, 0]), fy=float(K2[1, 1]), cx=float(K2[0, 2]), cy=float(K2[1, 2]),
                       distortion=[float(v) for v in D2.ravel()[:5]], width=size[0], height=size[1],
                       rms=float(rms2), source="chessboard")
    return StereoCalibration.from_relative(
        intr1, intr2, R, np.asarray(T, dtype=np.float64).ravel(), rms=float(rms),
        source="chessboard_stereo",
        metadata={"views": len(obj_points), "pattern": list(pattern_size),
                  "square_size_m": float(square_size_m), "rotation_orthonormality_error": ortho_err})

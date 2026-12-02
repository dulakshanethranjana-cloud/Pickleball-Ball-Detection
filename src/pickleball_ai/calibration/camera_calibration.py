"""Camera intrinsic calibration (pinhole + radial distortion)."""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 0
    height: int = 0
    distortion: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    rms: float = 0.0

    @property
    def k(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def dist(self) -> np.ndarray:
        return np.asarray(self.distortion, dtype=np.float64).reshape(1, -1)

    @classmethod
    def from_fov(cls, width: int, height: int, fov_deg: float = 60.0) -> "CameraIntrinsics":
        f = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2.0)
        return cls(fx=f, fy=f, cx=width / 2.0 - 0.5, cy=height / 2.0 - 0.5, width=width, height=height)

    def to_dict(self) -> dict:
        return {
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "width": int(self.width),
            "height": int(self.height),
            "distortion": [float(v) for v in self.distortion],
            "rms": float(self.rms),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CameraIntrinsics":
        return cls(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            distortion=tuple(float(v) for v in data.get("distortion", (0, 0, 0, 0, 0))),
            rms=float(data.get("rms", 0.0)),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CameraIntrinsics":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        if not any(abs(v) > 1e-9 for v in self.distortion) and self.fx > 0:
            # Still apply the intrinsic matrix-free identity; return quickly.
            return frame
        return cv2.undistort(frame, self.k, self.dist)


def _chessboard_object_points(cols: int, rows: int, square_size: float) -> np.ndarray:
    points = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points[:, :2] = grid * float(square_size)
    return points


def calibrate_from_images(
    image_paths: Iterable[str | Path],
    cols: int,
    rows: int,
    square_size: float,
    image_size: tuple[int, int] | None = None,
    show_progress: bool = False,
) -> tuple[CameraIntrinsics, list[float]]:
    """Calibrate from chessboard photos.

    ``cols``/``rows`` are the number of *inner* corners.  Returns the
    intrinsics and the per-image reprojection RMS in pixels.
    """
    if cols < 3 or rows < 3:
        raise ValueError("a chessboard needs at least 3x3 inner corners")
    objp = _chessboard_object_points(cols, rows, square_size)
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    size = image_size
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        if size is None:
            size = (image.shape[1], image.shape[0])
        if (image.shape[1], image.shape[0]) != size:
            image = cv2.resize(image, size)
        found, corners = cv2.findChessboardCorners(
            image,
            (cols, rows),
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK,
        )
        if not found:
            continue
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
        corners = cv2.cornerSubPix(image, corners, (11, 11), (-1, -1), criteria)
        object_points.append(objp.copy())
        image_points.append(corners)
        if show_progress:
            print(f"[calibration] usable image: {path}")
    if len(image_points) < 3:
        raise RuntimeError(
            f"only {len(image_points)} usable chessboard image(s); need at least 3"
        )
    if size is None:
        raise RuntimeError("could not determine image size")
    rms, k, dist, _, _ = cv2.calibrateCamera(object_points, image_points, size, None, None)
    intrinsics = CameraIntrinsics(
        fx=float(k[0, 0]),
        fy=float(k[1, 1]),
        cx=float(k[0, 2]),
        cy=float(k[1, 2]),
        width=int(size[0]),
        height=int(size[1]),
        distortion=tuple(float(v) for v in np.ravel(dist)),
        rms=float(rms),
    )
    per_image: list[float] = []
    for obj, img in zip(object_points, image_points):
        rvec, tvec = cv2.solvePnP(obj, img, k, dist)[1:3]
        projected, _ = cv2.projectPoints(obj, rvec, tvec, k, dist)
        err = float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - img.reshape(-1, 2), axis=1)))
        per_image.append(err)
    return intrinsics, per_image


def calibrate_from_directory(
    directory: str | Path,
    cols: int,
    rows: int,
    square_size: float,
    patterns: Sequence[str] = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"),
) -> tuple[CameraIntrinsics, list[float]]:
    directory = Path(directory)
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(sorted(directory.glob(pattern)))
    if not paths:
        raise FileNotFoundError(f"no chessboard images found in {directory}")
    return calibrate_from_images(paths, cols, rows, square_size, show_progress=True)


def solve_court_pose(
    corners_px: Sequence[Sequence[float]],
    world_corners_ft: Sequence[Sequence[float]],
    intrinsics: CameraIntrinsics,
):
    """Estimate camera pose from coplanar court corners using solvePnP.

    Returns ``(rotation, translation, reprojection_rms_px, rvec, tvec)`` with
    ``X_cam = R @ X_world + t``.  Requires at least four world/image pairs.
    """
    image = np.asarray(corners_px, dtype=np.float64).reshape(-1, 1, 2)
    world = np.zeros((len(world_corners_ft), 3), dtype=np.float64)
    world[:, :2] = np.asarray(world_corners_ft, dtype=np.float64).reshape(-1, 2)
    if len(image) < 4:
        raise ValueError("solvePnP needs at least four court corners")
    flags = cv2.SOLVEPNP_IPPE if len(image) == 4 else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(
        world, image, intrinsics.k, intrinsics.dist, flags=flags
    )
    if not ok:
        raise RuntimeError("solvePnP failed for the court corners")
    rotation, _ = cv2.Rodrigues(rvec)
    projected, _ = cv2.projectPoints(world, rvec, tvec, intrinsics.k, intrinsics.dist)
    rms = float(
        np.sqrt(
            np.mean(
                np.sum((projected.reshape(-1, 2) - image.reshape(-1, 2)) ** 2, axis=1)
            )
        )
    )
    return rotation, tvec.reshape(3), rms, rvec.reshape(3), tvec.reshape(3)

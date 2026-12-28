"""Pinhole camera intrinsics + chessboard calibration helpers.

Convention: OpenCV pinhole model, X_cam = R @ X_world + t, camera looks along
+Z with +X right and +Y down, pixel coordinates (u, v) with origin top-left.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    width: int = 0
    height: int = 0
    rms: float | None = None
    source: str = "unknown"
    metadata: dict = field(default_factory=dict)

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def D(self) -> np.ndarray:
        d = list(self.distortion) + [0.0] * (5 - len(self.distortion))
        return np.array(d[:5], dtype=np.float64)

    def scale(self, width: int, height: int) -> "Intrinsics":
        """Return intrinsics scaled to a different capture resolution."""
        if not self.width or not self.height or (width == self.width and height == self.height):
            return self
        sx, sy = width / self.width, height / self.height
        return Intrinsics(fx=self.fx * sx, fy=self.fy * sy,
                          cx=self.cx * sx, cy=self.cy * sy,
                          distortion=list(self.distortion), width=width, height=height,
                          rms=self.rms, source=self.source, metadata=dict(self.metadata))

    def to_dict(self) -> dict:
        return {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
                "distortion": list(self.distortion), "width": int(self.width), "height": int(self.height),
                "rms": self.rms, "source": self.source, "metadata": dict(self.metadata)}

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        return cls(fx=float(d["fx"]), fy=float(d["fy"]), cx=float(d["cx"]), cy=float(d["cy"]),
                   distortion=[float(v) for v in d.get("distortion", [0, 0, 0, 0, 0])],
                   width=int(d.get("width", 0)), height=int(d.get("height", 0)),
                   rms=d.get("rms"), source=str(d.get("source", "unknown")),
                   metadata=dict(d.get("metadata", {})))

    def save(self, path) -> None:
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path) -> "Intrinsics":
        import json
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def default_intrinsics(width: int, height: int, hfov_deg: float = 70.0, source: str = "assumed_hfov") -> Intrinsics:
    """Assumed pinhole intrinsics from a horizontal field of view (zero distortion)."""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return Intrinsics(fx=fx, fy=fx, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0,
                      distortion=[0.0, 0.0, 0.0, 0.0, 0.0], width=int(width), height=int(height),
                      rms=None, source=source, metadata={"hfov_deg": float(hfov_deg)})


def calibrate_intrinsics(images: list[np.ndarray], pattern_size: tuple[int, int] = (9, 6),
                         square_size_m: float = 0.025) -> Intrinsics:
    """Chessboard intrinsics calibration from a list of BGR/gray images."""
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_m
    obj_points, img_points = [], []
    gray = None
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        ok, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not ok:
            continue
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners)
    if len(obj_points) < 3:
        raise ValueError(f"Chessboard calibration needs >= 3 valid views, got {len(obj_points)}")
    h, w = gray.shape[:2]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, (w, h), None, None)
    d = dist.ravel()
    return Intrinsics(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                      distortion=[float(v) for v in d[:5]], width=int(w), height=int(h),
                      rms=float(rms), source="chessboard",
                      metadata={"views": len(obj_points), "pattern": list(pattern_size),
                                "square_size_m": float(square_size_m)})

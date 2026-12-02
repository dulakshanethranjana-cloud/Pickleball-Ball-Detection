"""Court calibration: image <-> court-feet mapping for one camera.

Two levels of calibration are supported:

* **Homography only** (four court corners): enough to map a ground pixel to
  court coordinates.  Ground contact is approximated from the ball's lowest
  pixel; the small parallax bias is reported and inflates the uncertainty.
* **Homography + intrinsics + pose** (four corners plus a calibrated camera,
  solved with ``solvePnP``): the ball centre pixel is back-projected to the
  known ball-centre height, which removes that parallax bias.

Both use the same saved JSON format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from ..datatypes import ContactEstimate
from ..geometry.court_geometry import CourtSpec
from ..geometry.perspective_transform import (
    apply_homography,
    homography_from_points,
    homography_local_scale,
    normalize_homography,
    order_quad,
)
from ..geometry.triangulation import ground_contact_from_center_pixel
from .camera_calibration import CameraIntrinsics, solve_court_pose

DEFAULT_BALL_RADIUS_FT = 0.12  # 2.87 in diameter pickleball


@dataclass
class CourtCalibration:
    name: str
    court: CourtSpec
    corners_px: np.ndarray
    homography_img_to_court: np.ndarray
    homography_court_to_img: np.ndarray
    intrinsics: Optional[CameraIntrinsics] = None
    rotation: Optional[np.ndarray] = None  # world -> camera
    translation: Optional[np.ndarray] = None
    reprojection_error_ft: float = 0.0
    corner_pixel_rms: float = 0.0
    source: str = "manual-corners"
    ball_radius_ft: float = DEFAULT_BALL_RADIUS_FT
    metadata: dict = field(default_factory=dict)

    # -- construction ------------------------------------------------------
    @classmethod
    def from_corners(
        cls,
        corners_px: Sequence[Sequence[float]],
        court: CourtSpec | None = None,
        intrinsics: CameraIntrinsics | None = None,
        name: str = "camera",
        source: str = "manual-corners",
        ball_radius_ft: float = DEFAULT_BALL_RADIUS_FT,
        assume_ordered: bool = False,
    ) -> "CourtCalibration":
        """Build a calibration from four court corners.

        By default the pixels are re-ordered top-left / top-right /
        bottom-right / bottom-left, which assumes the image top-left corner is
        the court origin.  Set ``assume_ordered=True`` when the caller already
        supplied the corners in the same order as ``court.corners`` (this is
        required when two cameras view the court from different ends and must
        share one physical corner labelling).
        """
        court = court or CourtSpec()
        if assume_ordered:
            ordered = np.asarray(corners_px, dtype=np.float64).reshape(-1, 2)
            if ordered.shape[0] != 4:
                raise ValueError("court calibration needs exactly four corners")
        else:
            ordered = order_quad(corners_px)
        world = np.asarray(court.corners, dtype=np.float64)
        h = homography_from_points(ordered, world)
        h_inv = np.linalg.inv(h)
        h_inv = normalize_homography(h_inv)

        mapped = apply_homography(h, ordered)
        reproj_ft = float(np.sqrt(np.mean(np.sum((mapped - world) ** 2, axis=1))))
        back = apply_homography(h_inv, world)
        pixel_rms = float(np.sqrt(np.mean(np.sum((back - ordered) ** 2, axis=1))))

        rotation = translation = None
        if intrinsics is not None:
            try:
                rotation, translation, pnp_rms, _, _ = solve_court_pose(
                    ordered, world, intrinsics
                )
                pixel_rms = max(pixel_rms, float(pnp_rms))
                source = source + "+pose"
            except Exception:  # keep the homography-only calibration
                rotation = translation = None

        return cls(
            name=name,
            court=court,
            corners_px=ordered,
            homography_img_to_court=h,
            homography_court_to_img=h_inv,
            intrinsics=intrinsics,
            rotation=None if rotation is None else np.asarray(rotation, dtype=np.float64),
            translation=None if translation is None else np.asarray(translation, dtype=np.float64),
            reprojection_error_ft=reproj_ft,
            corner_pixel_rms=pixel_rms,
            source=source,
            ball_radius_ft=float(ball_radius_ft),
        )

    @classmethod
    def from_pose(
        cls,
        intrinsics: CameraIntrinsics,
        rotation: Sequence[Sequence[float]],
        translation: Sequence[float],
        court: CourtSpec | None = None,
        name: str = "camera",
        ball_radius_ft: float = DEFAULT_BALL_RADIUS_FT,
    ) -> "CourtCalibration":
        """Build a calibration from a known camera pose (world -> camera)."""
        court = court or CourtSpec()
        r = np.asarray(rotation, dtype=np.float64)
        t = np.asarray(translation, dtype=np.float64).reshape(3)
        # K [r1 r2 t] maps world (x, y) -> image (u, v).
        court_to_image = normalize_homography(
            intrinsics.k @ np.column_stack([r[:, 0], r[:, 1], t])
        )
        image_to_court = normalize_homography(np.linalg.inv(court_to_image))
        world = np.asarray(court.corners, dtype=np.float64)
        projected = apply_homography(court_to_image, world)
        mapped = apply_homography(image_to_court, projected)
        reproj_ft = float(np.sqrt(np.mean(np.sum((mapped - world) ** 2, axis=1))))
        return cls(
            name=name,
            court=court,
            corners_px=projected,
            homography_img_to_court=image_to_court,
            homography_court_to_img=court_to_image,
            intrinsics=intrinsics,
            rotation=r,
            translation=t,
            reprojection_error_ft=reproj_ft,
            corner_pixel_rms=0.0,
            source="pose",
            ball_radius_ft=float(ball_radius_ft),
        )

    # -- mapping -----------------------------------------------------------
    @property
    def has_pose(self) -> bool:
        return (
            self.intrinsics is not None
            and self.rotation is not None
            and self.translation is not None
        )

    def pixel_to_court(self, u: float, v: float) -> tuple[float, float]:
        pt = apply_homography(self.homography_img_to_court, [(u, v)])[0]
        return float(pt[0]), float(pt[1])

    def court_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        pt = apply_homography(self.homography_court_to_img, [(x, y)])[0]
        return float(pt[0]), float(pt[1])

    def boundary_polygon_px(self) -> np.ndarray:
        return apply_homography(self.homography_court_to_img, list(self.court.corners))

    def contact_point(
        self,
        center_px: tuple[float, float],
        bottom_px: tuple[float, float],
        ball_radius_ft: float | None = None,
    ) -> ContactEstimate:
        """Estimate the physical ground contact point in court feet."""
        radius = self.ball_radius_ft if ball_radius_ft is None else float(ball_radius_ft)
        if self.has_pose:
            point = ground_contact_from_center_pixel(
                self.intrinsics.k,
                self.rotation,
                self.translation,
                center_px[0],
                center_px[1],
                radius,
            )
            if point is not None:
                return ContactEstimate(
                    court_point=point,
                    uncertainty_ft=self.uncertainty_ft(center_px[0], center_px[1], radius, pose=True),
                    calibration_source="pose",
                    notes=(),
                )
        # Homography-only approximation: the lowest visible ball pixel is
        # mapped through the ground plane homography.  It is biased away from
        # the camera by roughly one ball radius; the caller is told so.
        point = self.pixel_to_court(bottom_px[0], bottom_px[1])
        return ContactEstimate(
            court_point=point,
            uncertainty_ft=self.uncertainty_ft(bottom_px[0], bottom_px[1], radius, pose=False),
            calibration_source="homography",
            notes=(
                "no camera pose: contact estimated from lowest ball pixel "
                "(parallax bias up to about one ball radius)",
            ),
        )

    def _contact_from_pixel(self, u: float, v: float, radius: float, pose: bool):
        if pose and self.has_pose:
            return ground_contact_from_center_pixel(
                self.intrinsics.k, self.rotation, self.translation, u, v, radius
            )
        pt = apply_homography(self.homography_img_to_court, [(u, v)])[0]
        return float(pt[0]), float(pt[1])

    def uncertainty_ft(
        self,
        u: float,
        v: float,
        ball_radius_ft: float | None = None,
        pixel_sigma_px: float = 2.0,
        pose: bool | None = None,
    ) -> float:
        """Convert pixel measurement noise into a court-feet uncertainty.

        The local Jacobian of the contact mapping gives feet per pixel.  The
        calibration reprojection error is added, and the homography-only path
        adds a ball-radius parallax allowance.
        """
        radius = self.ball_radius_ft if ball_radius_ft is None else float(ball_radius_ft)
        use_pose = self.has_pose if pose is None else bool(pose and self.has_pose)
        base = self._contact_from_pixel(u, v, radius, use_pose)
        if base is None:
            return float("inf")
        step = 0.5
        jac = np.zeros((2, 2), dtype=np.float64)
        for idx, (du, dv) in enumerate(((step, 0.0), (0.0, step))):
            shifted = self._contact_from_pixel(u + du, v + dv, radius, use_pose)
            if shifted is None:
                return float("inf")
            jac[:, idx] = (np.asarray(shifted) - np.asarray(base)) / step
        scale = float(np.linalg.svd(jac, compute_uv=False)[0])
        uncertainty = scale * float(pixel_sigma_px) + max(0.0, self.reprojection_error_ft)
        if not use_pose:
            uncertainty += 0.35 * radius
        return float(uncertainty)

    def pixel_scale_ft(self, u: float, v: float) -> float:
        return homography_local_scale(self.homography_img_to_court, u, v)

    # -- adaptation --------------------------------------------------------
    def with_intrinsics(self, intrinsics: Optional[CameraIntrinsics]) -> "CourtCalibration":
        if intrinsics is None or self.has_pose:
            return self
        return CourtCalibration.from_corners(
            self.corners_px,
            court=self.court,
            intrinsics=intrinsics,
            name=self.name,
            source=self.source,
            ball_radius_ft=self.ball_radius_ft,
            assume_ordered=True,
        )

    def scaled(self, scale_x: float, scale_y: float) -> "CourtCalibration":
        """Rescale a calibration after a change of capture resolution."""
        if abs(scale_x - 1.0) < 1e-6 and abs(scale_y - 1.0) < 1e-6:
            return self
        intrinsics = None
        if self.intrinsics is not None:
            base = self.intrinsics
            intrinsics = CameraIntrinsics(
                fx=base.fx * scale_x,
                fy=base.fy * scale_y,
                cx=base.cx * scale_x,
                cy=base.cy * scale_y,
                width=int(round(base.width * scale_x)),
                height=int(round(base.height * scale_y)),
                distortion=base.distortion,
                rms=base.rms,
            )
        scaled_corners = np.asarray(self.corners_px, dtype=np.float64) * np.array(
            [scale_x, scale_y]
        )
        result = CourtCalibration.from_corners(
            scaled_corners,
            court=self.court,
            intrinsics=intrinsics,
            name=self.name,
            source=self.source,
            ball_radius_ft=self.ball_radius_ft,
            assume_ordered=True,
        )
        result.metadata = dict(self.metadata)
        return result

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "source": self.source,
            "court": {
                "length_ft": self.court.length_ft,
                "width_ft": self.court.width_ft,
                "line_width_ft": self.court.line_width_ft,
            },
            "corners_px": [[float(x), float(y)] for x, y in self.corners_px],
            "homography_img_to_court": np.asarray(self.homography_img_to_court).tolist(),
            "homography_court_to_img": np.asarray(self.homography_court_to_img).tolist(),
            "reprojection_error_ft": float(self.reprojection_error_ft),
            "corner_pixel_rms": float(self.corner_pixel_rms),
            "ball_radius_ft": float(self.ball_radius_ft),
            "intrinsics": None if self.intrinsics is None else self.intrinsics.to_dict(),
            "rotation": None if self.rotation is None else np.asarray(self.rotation).tolist(),
            "translation": None if self.translation is None else np.asarray(self.translation).tolist(),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CourtCalibration":
        court_data = data.get("court", {})
        court = CourtSpec(
            length_ft=float(court_data.get("length_ft", 44.0)),
            width_ft=float(court_data.get("width_ft", 20.0)),
            line_width_ft=float(court_data.get("line_width_ft", 2.0 / 12.0)),
        )
        intrinsics = (
            None if data.get("intrinsics") is None else CameraIntrinsics.from_dict(data["intrinsics"])
        )
        rotation = None if data.get("rotation") is None else np.asarray(data["rotation"], dtype=np.float64)
        translation = (
            None if data.get("translation") is None else np.asarray(data["translation"], dtype=np.float64)
        )
        calibration = cls(
            name=str(data.get("name", "camera")),
            court=court,
            corners_px=np.asarray(data["corners_px"], dtype=np.float64),
            homography_img_to_court=np.asarray(data["homography_img_to_court"], dtype=np.float64),
            homography_court_to_img=np.asarray(data["homography_court_to_img"], dtype=np.float64),
            intrinsics=intrinsics,
            rotation=rotation,
            translation=translation,
            reprojection_error_ft=float(data.get("reprojection_error_ft", 0.0)),
            corner_pixel_rms=float(data.get("corner_pixel_rms", 0.0)),
            source=str(data.get("source", "manual-corners")),
            ball_radius_ft=float(data.get("ball_radius_ft", DEFAULT_BALL_RADIUS_FT)),
            metadata=dict(data.get("metadata", {})),
        )
        return calibration

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CourtCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # -- diagnostics -------------------------------------------------------
    def project_court_polygon(self) -> np.ndarray:
        return self.boundary_polygon_px()

    def __str__(self) -> str:  # pragma: no cover - cosmetics
        return (
            f"CourtCalibration({self.name}, source={self.source}, "
            f"reproj={self.reprojection_error_ft:.3f} ft, pose={self.has_pose})"
        )

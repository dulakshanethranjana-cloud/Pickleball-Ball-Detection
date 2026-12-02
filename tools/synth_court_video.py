"""Render a synthetic two-camera pickleball session with known ground truth.

This is a development / automated-testing aid, not a claim of real-world
accuracy.  Two virtual pinhole cameras view a 20 x 44 ft court; a ball follows
piecewise-ballistic arcs and bounces at known court coordinates.  The script
also writes the exact intrinsics, court calibrations and bounce annotations so
the full pipeline can be validated deterministically.

Example:
    python tools/synth_court_video.py --out data/synthetic/dual --duration 4.2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.calibration.camera_calibration import CameraIntrinsics  # noqa: E402
from pickleball_ai.calibration.court_calibration import CourtCalibration  # noqa: E402
from pickleball_ai.geometry.court_geometry import CourtSpec  # noqa: E402
from pickleball_ai.geometry.triangulation import look_at  # noqa: E402

GRAVITY = 32.174  # ft / s^2


@dataclass
class VirtualCamera:
    name: str
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    intrinsics: CameraIntrinsics
    rotation: np.ndarray
    translation: np.ndarray

    def project(self, points: Sequence[Sequence[float]]):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        cam = pts @ self.rotation.T + self.translation
        z = cam[:, 2]
        if np.any(z <= 0.05):
            return None, z
        uv = cam[:, :2] / z[:, None]
        uv = uv * np.array([self.intrinsics.fx, self.intrinsics.fy]) + np.array(
            [self.intrinsics.cx, self.intrinsics.cy]
        )
        return uv, z


def make_camera(
    name: str,
    eye: Sequence[float],
    target: Sequence[float],
    width: int,
    height: int,
    fov_deg: float,
) -> VirtualCamera:
    intrinsics = CameraIntrinsics.from_fov(width, height, fov_deg)
    rotation, translation = look_at(eye, target, (0.0, 0.0, 1.0))
    return VirtualCamera(
        name=name,
        eye=tuple(float(v) for v in eye),
        target=tuple(float(v) for v in target),
        intrinsics=intrinsics,
        rotation=rotation,
        translation=translation,
    )


# ---------------------------------------------------------------------------
# trajectory
# ---------------------------------------------------------------------------
@dataclass
class BounceArc:
    t0: float
    t1: float
    p0: tuple[float, float]
    p1: tuple[float, float]
    radius: float
    kind: str  # "first" or "bounce"
    contact_speed: float = 0.0

    def position(self, t: float) -> tuple[float, float, float]:
        if self.kind == "first":
            tau = max(0.0, self.t1 - t)
            z = self.radius + self.contact_speed * tau + 0.5 * GRAVITY * tau * tau
        else:
            tau = min(max(0.0, t - self.t0), self.t1 - self.t0)
            v_up = 0.5 * GRAVITY * (self.t1 - self.t0)
            z = self.radius + v_up * tau - 0.5 * GRAVITY * tau * tau
        span = max(1e-9, self.t1 - self.t0)
        f = min(1.0, max(0.0, (t - self.t0) / span))
        x = self.p0[0] + (self.p1[0] - self.p0[0]) * f
        y = self.p0[1] + (self.p1[1] - self.p0[1]) * f
        return float(x), float(y), float(max(self.radius, z))


def build_arcs(
    times: Sequence[float],
    points: Sequence[Sequence[float]],
    start_point: Sequence[float],
    radius: float,
    first_contact_speed: float = 7.0,
) -> list[BounceArc]:
    arcs: list[BounceArc] = []
    t1 = float(times[0])
    arcs.append(
        BounceArc(
            t0=0.0,
            t1=t1,
            p0=(float(start_point[0]), float(start_point[1])),
            p1=(float(points[0][0]), float(points[0][1])),
            radius=radius,
            kind="first",
            contact_speed=float(first_contact_speed),
        )
    )
    for i in range(1, len(times)):
        arcs.append(
            BounceArc(
                t0=float(times[i - 1]),
                t1=float(times[i]),
                p0=(float(points[i - 1][0]), float(points[i - 1][1])),
                p1=(float(points[i][0]), float(points[i][1])),
                radius=radius,
                kind="bounce",
            )
        )
    return arcs


def position_at(t: float, arcs: Sequence[BounceArc], end_point: Sequence[float]) -> tuple[float, float, float]:
    if t <= arcs[0].t1:
        return arcs[0].position(t)
    for arc in arcs[1:]:
        if t <= arc.t1:
            return arc.position(t)
    last = arcs[-1]
    # Continue the final arc from the last bounce toward an off-court point.
    T = last.t1 - last.t0
    tau = max(0.0, t - last.t1)
    v_up = 0.5 * GRAVITY * T
    z = last.radius + v_up * tau - 0.5 * GRAVITY * tau * tau
    f = min(1.0, tau / max(1e-9, T))
    x = last.p1[0] + (end_point[0] - last.p1[0]) * f
    y = last.p1[1] + (end_point[1] - last.p1[1]) * f
    return float(x), float(y), float(max(last.radius, z))


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def draw_court(frame: np.ndarray, camera: VirtualCamera, court: CourtSpec, extra_lines: bool) -> None:
    h, w = frame.shape[:2]
    frame[:] = (26, 72, 38)
    corners = np.asarray(court.corners, dtype=np.float64)
    world = np.column_stack([corners, np.zeros(4)])
    uv, z = camera.project(world)
    if uv is None:
        return
    polygon = np.round(uv).astype(np.int32)
    cv2.fillPoly(frame, [polygon], (150, 92, 40), cv2.LINE_AA)
    thickness = max(2, int(round(h / 190)))
    for i in range(4):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % 4]
        cv2.line(frame, tuple(p1), tuple(p2), (245, 245, 245), thickness, cv2.LINE_AA)

    if extra_lines:
        # Kitchen lines 7 ft from the net (y=22) and the centre service line.
        segments = []
        for y in (15.0, 29.0):
            segments.append(([0.0, y, 0.0], [20.0, y, 0.0]))
        segments.append(([10.0, 15.0, 0.0], [10.0, 29.0, 0.0]))
        for a, b in segments:
            suv, _ = camera.project([a, b])
            if suv is not None:
                cv2.line(
                    frame,
                    tuple(np.round(suv[0]).astype(int)),
                    tuple(np.round(suv[1]).astype(int)),
                    (225, 225, 225),
                    max(1, thickness - 1),
                    cv2.LINE_AA,
                )

    # Net at mid-court, deliberately dark grey so it is never white-line paint.
    net_y = 22.0
    net = [
        ([0.0, net_y, 0.0], [0.0, net_y, 3.0]),
        ([20.0, net_y, 0.0], [20.0, net_y, 3.0]),
        ([0.0, net_y, 3.0], [20.0, net_y, 3.0]),
    ]
    for a, b in net:
        suv, _ = camera.project([a, b])
        if suv is not None:
            cv2.line(
                frame,
                tuple(np.round(suv[0]).astype(int)),
                tuple(np.round(suv[1]).astype(int)),
                (70, 70, 70),
                max(2, thickness),
                cv2.LINE_AA,
            )
    for x in np.linspace(0.0, 20.0, 11)[1:-1]:
        suv, _ = camera.project([[x, net_y, 0.0], [x, net_y, 3.0]])
        if suv is not None:
            cv2.line(
                frame,
                tuple(np.round(suv[0]).astype(int)),
                tuple(np.round(suv[1]).astype(int)),
                (90, 90, 90),
                1,
                cv2.LINE_AA,
            )


def draw_ball(frame: np.ndarray, camera: VirtualCamera, position: Sequence[float], radius_ft: float) -> bool:
    uv, z = camera.project([position])
    if uv is None:
        return False
    u, v = float(uv[0, 0]), float(uv[0, 1])
    if not (-200 <= u <= frame.shape[1] + 200 and -200 <= v <= frame.shape[0] + 200):
        return False
    depth = float(z[0])
    radius_px = camera.intrinsics.fx * radius_ft / max(1e-6, depth)
    radius_px = max(2.0, radius_px)
    center = (int(round(u)), int(round(v)))
    cv2.circle(frame, center, int(round(radius_px)), (0, 230, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, center, int(round(radius_px)), (0, 120, 150), 1, cv2.LINE_AA)
    return True


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a synthetic dual-camera pickleball session")
    parser.add_argument("--out", default=str(ROOT / "data" / "synthetic" / "dual"), help="Output directory")
    parser.add_argument("--duration", type=float, default=3.7)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fov", type=float, default=50.0)
    parser.add_argument("--ball-radius", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--extra-lines",
        action="store_true",
        default=True,
        help="Draw kitchen / service lines in addition to the boundary (default: true)",
    )
    parser.add_argument("--no-extra-lines", dest="extra_lines", action="store_false")
    args = parser.parse_args(argv)
    if args.duration <= 0 or args.fps <= 0:
        parser.error("duration and fps must be positive")
    np.random.seed(args.seed)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    court = CourtSpec()
    radius = float(args.ball_radius)

    cameras = [
        make_camera("camera1", (-16.0, -14.0, 17.0), (10.0, 21.0, 1.0), args.width, args.height, args.fov),
        make_camera("camera2", (36.0, 58.0, 16.0), (10.0, 23.0, 1.0), args.width, args.height, args.fov),
    ]

    times = [0.55, 1.65, 2.75]
    points = [(10.0, 22.0), (19.92, 26.0), (22.2, 34.0)]
    start_point = (8.0, 14.0)
    end_point = (24.0, 41.0)
    arcs = build_arcs(times, points, start_point, radius=radius)

    expected = []
    for t, pt in zip(times, points):
        classification = court.classify(pt, 0.0)
        expected.append(
            {
                "timestamp": round(float(t), 4),
                "court_point_ft": [round(pt[0], 4), round(pt[1], 4)],
                "technical": classification.technical,
                "official": classification.official,
            }
        )

    camera_meta = {}
    for camera in cameras:
        intrinsics_path = out / f"intrinsics_{camera.name}.json"
        camera.intrinsics.save(intrinsics_path)
        calibration = CourtCalibration.from_pose(
            camera.intrinsics,
            camera.rotation,
            camera.translation,
            court=court,
            name=camera.name,
            ball_radius_ft=radius,
        )
        calibration.metadata["image_size"] = [args.width, args.height]
        calibration.metadata["synthetic"] = True
        calibration_path = out / f"calibration_{camera.name}.json"
        calibration.save(calibration_path)
        camera_meta[camera.name] = {
            "eye_ft": list(camera.eye),
            "target_ft": list(camera.target),
            "intrinsics": intrinsics_path.name,
            "calibration": calibration_path.name,
            "video": f"{camera.name}.mp4",
        }
        print(
            f"{camera.name}: corners px={np.round(calibration.corners_px, 1).tolist()} "
            f"reproj={calibration.reprojection_error_ft:.4f} ft"
        )

    frames = int(round(args.duration * args.fps))
    writers = []
    for camera in cameras:
        path = out / f"{camera.name}.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (args.width, args.height)
        )
        if not writer.isOpened():
            parser.error(f"could not create video writer for {path}")
        writers.append(writer)

    visible = {camera.name: 0 for camera in cameras}
    try:
        for index in range(frames):
            t = index / float(args.fps)
            position = position_at(t, arcs, end_point)
            for camera, writer in zip(cameras, writers):
                frame = np.zeros((args.height, args.width, 3), dtype=np.uint8)
                draw_court(frame, camera, court, args.extra_lines)
                if draw_ball(frame, camera, position, radius):
                    visible[camera.name] += 1
                writer.write(frame)
    finally:
        for writer in writers:
            writer.release()

    ground_truth = {
        "synthetic": True,
        "note": "Generated court and ball; timestamps and court points are exact.",
        "fps": float(args.fps),
        "width": int(args.width),
        "height": int(args.height),
        "duration_s": float(args.duration),
        "ball_radius_ft": radius,
        "court": {
            "length_ft": court.length_ft,
            "width_ft": court.width_ft,
            "line_width_ft": court.line_width_ft,
        },
        "cameras": camera_meta,
        "ball_visible_frames": visible,
        "bounces": expected,
    }
    (out / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    print(f"Wrote {frames} frames per camera to {out}")
    for camera in cameras:
        print(f"  {camera.name}: ball visible in {visible[camera.name]} frames")
    print("Ground truth:", json.dumps(expected, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

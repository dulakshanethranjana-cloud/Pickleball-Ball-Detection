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
@dataclass
class SceneEffects:
    """Optional adversities for target-line detection evaluation.

    Everything is expressed in court feet so the effects stay physically
    consistent across camera angles.  Defaults reproduce the clean scene the
    original generator has always produced.
    """

    extra_lines: bool = True
    line_value: int = 245
    gain: float = 1.0
    shadows: tuple[tuple[tuple[float, float], ...], ...] = ()
    occluders: tuple[tuple[tuple[tuple[float, float], ...], tuple[int, int, int]], ...] = ()
    distractors: tuple[tuple[tuple[tuple[float, float], ...], tuple[int, int, int]], ...] = ()
    gaps: tuple[tuple[tuple[float, float], tuple[float, float], float], ...] = ()


def _project_polygon(camera: VirtualCamera, polygon: Sequence[Sequence[float]]):
    world = np.column_stack([np.asarray(polygon, dtype=np.float64), np.zeros(len(polygon))])
    uv, _ = camera.project(world)
    if uv is None:
        return None
    return np.round(uv).astype(np.int32)


def _fill_court_polygon(
    frame: np.ndarray, camera: VirtualCamera, polygon, colour: tuple[int, int, int]
) -> None:
    projected = _project_polygon(camera, polygon)
    if projected is not None:
        cv2.fillPoly(frame, [projected], colour, cv2.LINE_AA)


def _erase_segment(
    frame: np.ndarray,
    camera: VirtualCamera,
    a: Sequence[float],
    b: Sequence[float],
    half_width_ft: float,
) -> None:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    norm = math.hypot(dx, dy)
    if norm < 1e-9:
        return
    nx, ny = -dy / norm * half_width_ft, dx / norm * half_width_ft
    polygon = [
        (ax + nx, ay + ny),
        (bx + nx, by + ny),
        (bx - nx, by - ny),
        (ax - nx, ay - ny),
    ]
    _fill_court_polygon(frame, camera, polygon, (150, 92, 40))


def draw_court(
    frame: np.ndarray,
    camera: VirtualCamera,
    court: CourtSpec,
    extra_lines: bool,
    effects: "SceneEffects | None" = None,
) -> None:
    effects = effects or SceneEffects(extra_lines=extra_lines)
    extra_lines = bool(effects.extra_lines)
    line_value = int(max(0, min(255, effects.line_value)))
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
    paint = (line_value, line_value, line_value)
    for i in range(4):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % 4]
        cv2.line(frame, tuple(p1), tuple(p2), paint, thickness, cv2.LINE_AA)

    if extra_lines:
        # Kitchen lines 7 ft from the net (y=22) and the centre service line.
        segments = []
        for y in (15.0, 29.0):
            segments.append(([0.0, y, 0.0], [20.0, y, 0.0]))
        segments.append(([10.0, 15.0, 0.0], [10.0, 29.0, 0.0]))
        interior = max(150, line_value - 20)
        for a, b in segments:
            suv, _ = camera.project([a, b])
            if suv is not None:
                cv2.line(
                    frame,
                    tuple(np.round(suv[0]).astype(int)),
                    tuple(np.round(suv[1]).astype(int)),
                    (interior, interior, interior),
                    max(1, thickness - 1),
                    cv2.LINE_AA,
                )

    # Broken / faded paint: remove paint inside court-space bands.
    for a, b, half_width_ft in effects.gaps:
        _erase_segment(frame, camera, a, b, float(half_width_ft))

    # Soft shadows: darken paint and court alike (they must never read as paint).
    for shadow in effects.shadows:
        projected = _project_polygon(camera, shadow)
        if projected is None:
            continue
        overlay = frame.copy()
        cv2.fillPoly(overlay, [projected], (0, 0, 0), cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, dst=frame)

    # Non-court white objects and court occluders.
    for polygon_ft, colour in effects.distractors:
        _fill_court_polygon(frame, camera, polygon_ft, colour)
    for polygon_ft, colour in effects.occluders:
        _fill_court_polygon(frame, camera, polygon_ft, colour)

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


def apply_gain(frame: np.ndarray, gain: float) -> np.ndarray:
    """Simulate exposure changes (low light / over-exposure)."""
    if abs(float(gain) - 1.0) < 1e-9:
        return frame
    scaled = frame.astype(np.float32) * float(gain)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def render_scene(
    camera: VirtualCamera,
    court: CourtSpec,
    width: int,
    height: int,
    effects: "SceneEffects | None" = None,
) -> np.ndarray:
    """Render one still frame of the court under the requested effects."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    draw_court(frame, camera, court, True, effects)
    if effects is not None:
        frame = apply_gain(frame, effects.gain)
    return frame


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
def _parse_vec(text: str, dim: int) -> tuple[float, ...]:
    values = [float(part) for part in str(text).replace(" ", "").split(",")]
    if len(values) != dim:
        raise argparse.ArgumentTypeError(f"expected {dim} comma-separated values, got {text!r}")
    return tuple(values)


def _parse_points(text: str) -> list[tuple[float, float]]:
    points = []
    for chunk in str(text).split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        values = [float(part) for part in chunk.replace(" ", "").split(",")]
        if len(values) != 2:
            raise argparse.ArgumentTypeError(f"expected x,y point, got {chunk!r}")
        points.append((values[0], values[1]))
    if not points:
        raise argparse.ArgumentTypeError("no bounce points given")
    return points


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
    parser.add_argument("--eye1", default="-16,-14,17", help="camera 1 position: x,y,z")
    parser.add_argument("--eye2", default="36,58,16", help="camera 2 position: x,y,z")
    parser.add_argument("--target1", default="10,21,1", help="camera 1 look-at point: x,y,z")
    parser.add_argument("--target2", default="10,23,1", help="camera 2 look-at point: x,y,z")
    parser.add_argument(
        "--bounce-times", default="0.55,1.65,2.75", help="comma-separated contact times"
    )
    parser.add_argument(
        "--bounce-points",
        default="10,22;19.92,26;22.2,34",
        help="semicolon-separated contact points in court feet",
    )
    parser.add_argument("--start-point", default="8,14", help="ball start x,y")
    parser.add_argument("--end-point", default="24,41", help="exit point x,y")
    parser.add_argument(
        "--extra-lines",
        action="store_true",
        default=True,
        help="Draw kitchen / service lines in addition to the boundary (default: true)",
    )
    parser.add_argument("--no-extra-lines", dest="extra_lines", action="store_false")
    # -- scene effects for target-line robustness scenes -------------------
    parser.add_argument(
        "--target-line",
        default="",
        help="ground-truth label of the intended line (written to ground_truth.json only)",
    )
    parser.add_argument("--line-value", type=int, default=245, help="paint brightness 0-255")
    parser.add_argument("--gain", type=float, default=1.0, help="exposure gain (e.g. 0.65 low light)")
    parser.add_argument(
        "--shadow",
        action="append",
        help="court-feet polygon 'x0,y0;x1,y1;...' darkened as a soft shadow",
    )
    parser.add_argument(
        "--occluder",
        action="append",
        help="court-feet box 'x0,y0,x1,y1' drawn as a dark object over the court",
    )
    parser.add_argument(
        "--distractor",
        action="append",
        help="court-feet box 'x0,y0,x1,y1' drawn as a white non-court object",
    )
    parser.add_argument(
        "--gap",
        action="append",
        help="court-feet segment 'x0,y0,x1,y1,half_width_ft' with paint removed",
    )
    parser.add_argument("--no-ball", action="store_true", help="draw the court only")
    args = parser.parse_args(argv)
    if args.duration <= 0 or args.fps <= 0:
        parser.error("duration and fps must be positive")
    np.random.seed(args.seed)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    court = CourtSpec()
    radius = float(args.ball_radius)

    def parse_polygon(text: str) -> tuple[tuple[float, float], ...]:
        points = []
        for chunk in str(text).split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            values = [float(part) for part in chunk.replace(" ", "").split(",")]
            if len(values) != 2:
                parser.error(f"shadow polygon needs x,y pairs, got {chunk!r}")
            points.append((values[0], values[1]))
        if len(points) < 3:
            parser.error(f"shadow polygon needs at least 3 points, got {text!r}")
        return tuple(points)

    def parse_box(text: str) -> tuple[tuple[float, float], ...]:
        values = [float(part) for part in str(text).replace(" ", "").split(",")]
        if len(values) != 4:
            parser.error(f"box needs x0,y0,x1,y1, got {text!r}")
        x0, y0, x1, y1 = values
        return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))

    def parse_gap(text: str):
        values = [float(part) for part in str(text).replace(" ", "").split(",")]
        if len(values) != 5:
            parser.error(f"gap needs x0,y0,x1,y1,half_width, got {text!r}")
        return ((values[0], values[1]), (values[2], values[3]), values[4])

    effects = SceneEffects(
        extra_lines=bool(args.extra_lines),
        line_value=int(args.line_value),
        gain=float(args.gain),
        shadows=tuple(parse_polygon(text) for text in (args.shadow or [])),
        occluders=tuple((parse_box(text), (35, 35, 40)) for text in (args.occluder or [])),
        distractors=tuple((parse_box(text), (242, 242, 242)) for text in (args.distractor or [])),
        gaps=tuple(parse_gap(text) for text in (args.gap or [])),
    )

    cameras = [
        make_camera(
            "camera1",
            _parse_vec(args.eye1, 3),
            _parse_vec(args.target1, 3),
            args.width,
            args.height,
            args.fov,
        ),
        make_camera(
            "camera2",
            _parse_vec(args.eye2, 3),
            _parse_vec(args.target2, 3),
            args.width,
            args.height,
            args.fov,
        ),
    ]

    times = [float(part) for part in str(args.bounce_times).split(",") if part.strip()]
    points = _parse_points(args.bounce_points)
    if len(times) != len(points):
        parser.error("--bounce-times and --bounce-points must have the same length")
    start_point = _parse_vec(args.start_point, 2)
    end_point = _parse_vec(args.end_point, 2)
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
                draw_court(frame, camera, court, args.extra_lines, effects)
                if not args.no_ball and draw_ball(frame, camera, position, radius):
                    visible[camera.name] += 1
                writer.write(apply_gain(frame, effects.gain))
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
        "scene": {
            "target_line": args.target_line or None,
            "line_value": int(args.line_value),
            "gain": float(args.gain),
            "shadows": len(effects.shadows),
            "occluders": len(effects.occluders),
            "distractors": len(effects.distractors),
            "paint_gaps": len(effects.gaps),
        },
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

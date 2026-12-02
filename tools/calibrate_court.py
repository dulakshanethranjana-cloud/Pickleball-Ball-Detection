"""Calibrate one camera's court mapping from four court corners.

This is a standalone calibration helper.  The application itself has no GUI;
the optional ``--pick`` flag opens an OpenCV window only for this tool.

Corner convention (use the same physical corners in the same order for both
cameras, otherwise the two court coordinate systems will be mirrored or
rotated relative to each other):

    C0 = origin corner (choose it once for both cameras)
    C1 = the corner 20 ft from C0 along the width (baseline)
    C2 = the diagonally opposite corner
    C3 = the corner 44 ft from C0 along the length (sideline)

Examples:
    python tools/calibrate_court.py --image cal1.jpg --camera camera1 \
        --corners "412,301; 902,318; 875,690; 351,705" \
        --intrinsics config/intrinsics_camera1.json \
        --output config/calibration_camera1.json --overlay cal1_overlay.png

    python tools/calibrate_court.py --video session.mp4 --frame-index 90 \
        --camera camera2 --pick --intrinsics config/intrinsics_camera2.json \
        --output config/calibration_camera2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.calibration.camera_calibration import CameraIntrinsics  # noqa: E402
from pickleball_ai.calibration.court_calibration import CourtCalibration  # noqa: E402
from pickleball_ai.geometry.court_geometry import CourtSpec  # noqa: E402


def parse_corners(value: str) -> list[tuple[float, float]]:
    points = []
    for chunk in value.replace(";", " ").split():
        if not chunk:
            continue
        x_text, y_text = chunk.split(",")
        points.append((float(x_text), float(y_text)))
    if len(points) != 4:
        raise argparse.ArgumentTypeError("expected four x,y pairs")
    return points


def load_frame(image: str | None, video: str | None, frame_index: int) -> np.ndarray:
    if image:
        frame = cv2.imread(str(image))
        if frame is None:
            raise SystemExit(f"could not read image: {image}")
        return frame
    if video:
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise SystemExit(f"could not open video: {video}")
        try:
            if frame_index > 0:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok or frame is None:
                raise SystemExit(f"could not read frame {frame_index} from {video}")
            return frame
        finally:
            capture.release()
    raise SystemExit("provide --image or --video")


def pick_corners(frame: np.ndarray) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    window = "pick four court corners: C0 origin, C1 width, C2 diagonal, C3 length"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((float(x), float(y)))

    cv2.setMouseCallback(window, on_mouse)
    print("Click C0 (origin), C1 (+width), C2 (diagonal), C3 (+length); Esc cancels.")
    while True:
        preview = frame.copy()
        for index, point in enumerate(points):
            cv2.circle(preview, (int(point[0]), int(point[1])), 6, (0, 220, 255), -1)
            cv2.putText(
                preview,
                str(index),
                (int(point[0]) + 8, int(point[1]) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )
        if len(points) >= 2:
            for index in range(len(points) - 1):
                cv2.line(
                    preview,
                    tuple(np.round(points[index]).astype(int)),
                    tuple(np.round(points[index + 1]).astype(int)),
                    (0, 220, 255),
                    2,
                    cv2.LINE_AA,
                )
        cv2.imshow(window, preview)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow(window)
            raise SystemExit("calibration cancelled")
        if len(points) == 4 and key in (13, 32):
            break
    cv2.destroyWindow(window)
    return points


def draw_overlay(
    frame: np.ndarray,
    calibration: CourtCalibration,
    corners: Sequence[Sequence[float]],
) -> np.ndarray:
    overlay = frame.copy()
    polygon = calibration.boundary_polygon_px()
    if polygon is not None and len(polygon) == 4:
        cv2.polylines(
            overlay,
            [np.round(polygon).astype(np.int32)],
            True,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
    for index, (x, y) in enumerate(corners):
        cv2.circle(overlay, (int(round(x)), int(round(y))), 6, (0, 0, 255), -1)
        cv2.putText(
            overlay,
            f"C{index}",
            (int(round(x)) + 8, int(round(y)) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    text = (
        f"{calibration.name}  reproj {calibration.reprojection_error_ft:.3f} ft  "
        f"pixel rms {calibration.corner_pixel_rms:.2f} px  "
        f"pose={'yes' if calibration.has_pose else 'no'}"
    )
    cv2.putText(
        overlay,
        text,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Court corner calibration for one camera")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Still frame of the court")
    source.add_argument("--video", help="Video containing the court")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--camera", default="camera1", help="Camera label for the JSON")
    parser.add_argument("--corners", type=parse_corners, default=None, help='"x,y; x,y; x,y; x,y"')
    parser.add_argument("--corners-file", default=None, help="JSON file with four [x, y] points")
    parser.add_argument("--pick", action="store_true", help="Interactively click the four corners")
    parser.add_argument("--intrinsics", default=None, help="Intrinsics JSON (enables pose calibration)")
    parser.add_argument("--ball-radius", type=float, default=0.12)
    parser.add_argument("--length", type=float, default=44.0)
    parser.add_argument("--width", type=float, default=20.0)
    parser.add_argument("--line-width", type=float, default=2.0 / 12.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overlay", default=None, help="Optional annotated image path")
    args = parser.parse_args(argv)

    frame = load_frame(args.image, args.video, args.frame_index)
    if args.corners is not None:
        corners = [tuple(point) for point in args.corners]
    elif args.corners_file:
        corners = [tuple(point) for point in json.loads(Path(args.corners_file).read_text())]
        if len(corners) != 4:
            parser.error("corner file must contain four points")
    elif args.pick:
        corners = pick_corners(frame)
    else:
        parser.error("provide --corners, --corners-file or --pick")

    intrinsics = None if args.intrinsics is None else CameraIntrinsics.load(args.intrinsics)
    court = CourtSpec(
        length_ft=args.length, width_ft=args.width, line_width_ft=args.line_width
    )
    calibration = CourtCalibration.from_corners(
        corners,
        court=court,
        intrinsics=intrinsics,
        name=args.camera,
        source="manual-corners",
        ball_radius_ft=args.ball_radius,
        assume_ordered=True,
    )
    if intrinsics is not None:
        calibration.metadata["image_size"] = [int(frame.shape[1]), int(frame.shape[0])]
    output = calibration.save(args.output)
    print(
        f"Saved {output}\n"
        f"  reprojection error: {calibration.reprojection_error_ft:.4f} ft\n"
        f"  corner pixel RMS:   {calibration.corner_pixel_rms:.3f} px\n"
        f"  camera pose:        {'solved' if calibration.has_pose else 'homography only'}"
    )
    if calibration.has_pose:
        height = float(-(calibration.rotation.T @ calibration.translation)[2])
        print(f"  camera height:      {height:.2f} ft (if court units are feet)")
    if args.overlay:
        overlay = draw_overlay(frame, calibration, corners)
        cv2.imwrite(str(args.overlay), overlay)
        print(f"  overlay:            {args.overlay}")
    print(
        "Reminder: use the same physical C0..C3 corner order for both cameras; "
        "inspect the overlay to confirm the court frame is not mirrored."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

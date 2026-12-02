"""Command line entry point for the live Pickleball detector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .app import LiveApp
from .camera import list_cameras
from .config import AppConfig, DEFAULT_CONF, DEFAULT_IMGSZ, parse_resolution
from .detector import PickleballDetector, resolve_device

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "pickleball_yolov8n.pt"


def _source(value: str) -> int | str:
    text = value.strip()
    if text.lstrip("-").isdigit():
        index = int(text)
        if index < 0:
            raise argparse.ArgumentTypeError("camera index must be >= 0")
        return index
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pickleball-live",
        description="Real-time Pickleball detection from a webcam, USB camera or video file.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"trained YOLO weights (default: {DEFAULT_MODEL.name})",
    )
    parser.add_argument(
        "--camera",
        type=_source,
        default=0,
        help="camera index (0, 1, ...) or a path to a video/image file",
    )
    parser.add_argument(
        "--resolution",
        default="1280x720",
        help="requested capture resolution, e.g. 640x480 (default: 1280x720)",
    )
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="inference image size")
    parser.add_argument(
        "--device",
        default="auto",
        help="inference device: auto, cpu, cuda, 0, ... (default: auto)",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        help="capture backend: auto, dshow, msmf, any, ... (default: auto)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="no window: process the source and write --out-video (validation mode)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="stop after N processed frames (0 = until the source ends)",
    )
    parser.add_argument("--out-video", type=Path, default=None, help="record annotated output")
    parser.add_argument(
        "--record-fps",
        type=float,
        default=30.0,
        help="frames per second written to --out-video (default: 30)",
    )
    parser.add_argument("--loop", action="store_true", help="loop video-file sources")
    parser.add_argument(
        "--no-auto-start",
        action="store_true",
        help="open the window without starting the camera",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="probe camera indexes 0..N and exit",
    )
    parser.add_argument(
        "--max-camera-index",
        type=int,
        default=6,
        help="highest camera index offered by the camera selector (default: 6)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_cameras:
        print("Probing camera indexes 0..%d ..." % args.max_camera_index)
        probes = list_cameras(args.max_camera_index, args.backend)
        if not probes:
            print("No working cameras found.")
            return 1
        for probe in probes:
            print(f"  [{probe.index}] {probe.width}x{probe.height} backend={probe.backend}")
        return 0

    try:
        width, height = parse_resolution(args.resolution)
    except ValueError as exc:
        parser.error(str(exc))

    if not isinstance(args.camera, int) and not Path(args.camera).exists():
        print(f"error: video/image source not found: {args.camera}", file=sys.stderr)
        return 2

    model_path: Path = args.model
    if not model_path.exists():
        print(f"error: model weights not found: {model_path}", file=sys.stderr)
        print(
            "Train or download the model first (see README) and pass --model PATH.",
            file=sys.stderr,
        )
        return 2

    config = AppConfig(
        model_path=model_path,
        source=args.camera,
        width=width,
        height=height,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        backend=args.backend,
        max_frames=max(0, args.max_frames),
        headless=args.headless,
        out_video=args.out_video,
        max_camera_index=max(0, args.max_camera_index),
        loop_source=args.loop,
        record_fps=max(1.0, args.record_fps),
        auto_start=not args.no_auto_start,
    )

    print(f"Loading model {model_path} ...")
    detector = PickleballDetector(
        model_path,
        imgsz=config.imgsz,
        conf=config.conf,
        iou=config.iou,
        device=config.device,
    )
    print(f"Classes: {detector.names} -> detecting {detector.classes} ({detector.display_name})")
    print(f"Device: {resolve_device(config.device)}  imgsz: {config.imgsz}")
    detector.warmup()

    if config.headless:
        print(
            f"Headless validation: source={config.source} "
            f"{config.width}x{config.height} conf={config.conf:.2f}"
        )
    else:
        print(
            "Controls: SPACE start/stop | C next camera | O camera list | R resolution | "
            "+/- confidence | P snapshot | H help | F fullscreen | Q/ESC exit"
        )

    app = LiveApp(config, detector, auto_start=config.auto_start)
    return app.run()


__all__ = ["main", "build_parser"]

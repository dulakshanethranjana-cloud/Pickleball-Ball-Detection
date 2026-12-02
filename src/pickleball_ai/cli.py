"""Command line interface for the two-camera pickleball AI system."""

from __future__ import annotations

import argparse
import hashlib
import sys
import traceback
from pathlib import Path
from typing import Optional

from .config import default_config, load_config
from .camera.video_capture import list_cameras


def _build_parser(project_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pickleball-ai",
        description=(
            "Two-camera pickleball bounce detection and IN / OUT / ON "
            "decision system.  Reuses the trained YOLO ball model."
        ),
    )
    parser.add_argument(
        "--config",
        default=str(project_root / "config" / "settings.yaml"),
        help="YAML settings file (default: config/settings.yaml)",
    )
    parser.add_argument("--camera1", type=int, help="Camera 1 device index (USB/CSI)")
    parser.add_argument("--camera2", type=int, help="Camera 2 device index (USB/CSI)")
    parser.add_argument("--video1", help="Camera 1 video file or RTSP URL")
    parser.add_argument("--video2", help="Camera 2 video file or RTSP URL")
    parser.add_argument("--model", help="Path to the trained YOLO weights")
    parser.add_argument("--imgsz", type=int, help="YOLO inference size (default from config)")
    parser.add_argument("--conf", type=float, help="YOLO confidence threshold")
    parser.add_argument("--device", help="Inference device: auto, cpu, cuda:0, mps")
    parser.add_argument("--cal1", help="Court calibration JSON for camera 1")
    parser.add_argument("--cal2", help="Court calibration JSON for camera 2")
    parser.add_argument("--intrinsics1", help="Camera 1 intrinsics JSON")
    parser.add_argument("--intrinsics2", help="Camera 2 intrinsics JSON")
    parser.add_argument("--width", type=int, help="Capture width for both cameras")
    parser.add_argument("--height", type=int, help="Capture height for both cameras")
    parser.add_argument("--fps", type=int, help="Requested capture frame rate")
    parser.add_argument("--backend", help="Capture backend for both cameras (auto/dshow/msmf/gstreamer)")
    parser.add_argument("--loop", action="store_true", help="Loop video files")
    parser.add_argument(
        "--auto-calibrate",
        dest="auto_calibrate",
        action="store_true",
        default=None,
        help="Detect the court boundary from the video (default: on)",
    )
    parser.add_argument(
        "--no-auto-calibrate",
        dest="auto_calibrate",
        action="store_false",
        help="Do not attempt automatic court calibration",
    )
    parser.add_argument("--output-dir", help="Directory for sessions, JSON and evidence")
    parser.add_argument("--max-frames", type=int, help="Stop after N processed frames per camera")
    parser.add_argument("--max-seconds", type=float, help="Stop a live run after N seconds")
    parser.add_argument("--stride", type=int, help="Run inference on every Nth frame")
    parser.add_argument("--max-fps", type=float, help="Cap processed frames per second")
    parser.add_argument(
        "--ball-radius",
        dest="ball_radius",
        type=float,
        help="Ball radius in feet (default 0.12; synthetic data may differ)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-frame progress output")
    parser.add_argument("--threaded", dest="threaded", action="store_true", default=None)
    parser.add_argument("--no-threaded", dest="threaded", action="store_false")
    parser.add_argument("--list-cameras", action="store_true", help="Probe and print camera devices")
    parser.add_argument(
        "--validate-model",
        action="store_true",
        help="Load the YOLO weights, print class names and run one warm-up inference",
    )
    parser.add_argument("--debug", action="store_true", help="Print full tracebacks on error")
    return parser


def _override_camera(config, camera_id: str, args, device_index: Optional[int], video: Optional[str]) -> None:
    cam = config.cameras[camera_id]
    if device_index is not None and video is not None:
        raise SystemExit(f"give either the device index or a video for {camera_id}, not both")
    if device_index is not None:
        cam.source = int(device_index)
    if video is not None:
        path = Path(video)
        if not path.exists() and not video.lower().startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://")):
            raise SystemExit(f"{camera_id} video does not exist: {video}")
        cam.source = str(path.resolve()) if path.exists() else video
    if args.width is not None:
        cam.width = int(args.width)
    if args.height is not None:
        cam.height = int(args.height)
    if args.fps is not None:
        cam.fps = int(args.fps)
    if args.backend is not None:
        cam.backend = str(args.backend)
    if args.loop:
        cam.loop = True


def _hash_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_model(config) -> int:
    from .detection.ball_detector import BallDetector

    path = config.model_path
    if not path.exists():
        print(f"[error] model weights not found: {path}")
        return 2
    print(f"Model: {path}")
    print(f"MD5:   {_hash_file(path)}")
    try:
        detector = BallDetector(
            path,
            imgsz=config.model.imgsz,
            conf=config.model.conf,
            iou=config.model.iou,
            device=config.model.device,
            max_det=config.model.max_det,
        )
    except Exception as exc:
        print(f"[error] could not load model: {exc}")
        return 3
    print(f"Device: {detector.device}")
    print(f"Class names: {detector.names}")
    print(f"Ball class ids: {detector.classes}")
    detector.warmup()
    print(f"Warm-up inference: {detector.last_inference_ms:.1f} ms")
    return 0


def main(argv: Optional[list[str]] = None, project_root: Optional[Path] = None) -> int:
    root = Path(project_root or Path.cwd()).resolve()
    parser = _build_parser(root)
    args = parser.parse_args(argv)

    if args.list_cameras:
        probes = list_cameras()
        if not probes:
            print("No camera devices responded.")
            return 1
        for index, width, height, backend in probes:
            print(f"camera {index}: {width}x{height} backend={backend}")
        return 0

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (root / config_path).resolve() if not config_path.exists() else config_path.resolve()
    overrides_given = any(
        value is not None
        for value in (
            args.camera1,
            args.camera2,
            args.video1,
            args.video2,
            args.model,
            args.cal1,
            args.cal2,
            args.intrinsics1,
            args.intrinsics2,
            args.output_dir,
        )
    )
    if config_path.exists():
        config = load_config(config_path, project_root=root)
    elif overrides_given:
        config = default_config(root)
        print(f"[warn] settings file not found ({config_path}); using defaults plus CLI overrides")
    else:
        parser.error(f"settings file not found: {config_path} (pass --camera1/--video1 or --config)")

    if args.model:
        config.model.path = str(Path(args.model).resolve()) if Path(args.model).is_absolute() else args.model
    if args.imgsz is not None:
        config.model.imgsz = int(args.imgsz)
    if args.conf is not None:
        config.model.conf = float(args.conf)
    if args.device is not None:
        config.model.device = str(args.device)

    try:
        _override_camera(config, "camera1", args, args.camera1, args.video1)
        _override_camera(config, "camera2", args, args.camera2, args.video2)
    except SystemExit as exc:
        print(exc)
        return 2

    if args.cal1:
        config.cameras["camera1"].calibration = str(Path(args.cal1).resolve())
    if args.cal2:
        config.cameras["camera2"].calibration = str(Path(args.cal2).resolve())
    if args.intrinsics1:
        config.cameras["camera1"].intrinsics = str(Path(args.intrinsics1).resolve())
    if args.intrinsics2:
        config.cameras["camera2"].intrinsics = str(Path(args.intrinsics2).resolve())
    if args.auto_calibrate is not None:
        config.court.auto_detect = bool(args.auto_calibrate)
    if args.output_dir:
        config.evidence.output_dir = str(Path(args.output_dir).resolve())
    if args.max_frames is not None:
        config.processing.max_frames = int(args.max_frames)
    if args.stride is not None:
        config.processing.process_stride = max(1, int(args.stride))
    if args.max_fps is not None:
        config.processing.max_process_fps = float(args.max_fps)
    if args.ball_radius is not None:
        config.court.ball_radius_ft = float(args.ball_radius)
    if args.quiet:
        config.processing.quiet = True
    if args.threaded is not None:
        config.processing.threaded = bool(args.threaded)

    if args.validate_model:
        return _validate_model(config)

    if not config.model_path.exists():
        print(f"[error] model weights not found: {config.model_path}")
        return 2

    if config.court.auto_detect and any(
        cfg.calibration is None for cfg in config.cameras.values()
    ):
        print(
            "[info] no court calibration file supplied; automatic boundary detection "
            "will run during the session"
        )

    from .processing.dual_camera_processor import DualCameraProcessor

    print("Configuration:")
    for key, value in config.describe().items():
        print(f"  {key}: {value}")
    try:
        processor = DualCameraProcessor(config, verbose=not config.processing.quiet)
        return processor.run(max_seconds=args.max_seconds or 0.0)
    except Exception as exc:
        print(f"[error] {exc}")
        if args.debug:
            traceback.print_exc()
        return 1

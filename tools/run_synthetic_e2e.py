"""End-to-end synthetic validation: render, process, evaluate.

The synthetic renderer is a development aid, not a real-world accuracy claim.
It produces two calibrated views of known bounces so the complete pipeline can
be checked deterministically with the colour detector (the trained YOLO model
is trained on real ball imagery and would not see a painted synthetic ball).

Example:
    python tools/run_synthetic_e2e.py
    python tools/run_synthetic_e2e.py --regenerate --duration 3.7
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from pickleball_ai.config import load_config  # noqa: E402
from pickleball_ai.detection.ball_detector import ColourThresholdBallDetector  # noqa: E402
from pickleball_ai.evaluation.evaluate_system import (  # noqa: E402
    evaluate_session,
    format_report,
)
from pickleball_ai.processing.dual_camera_processor import DualCameraProcessor  # noqa: E402
import synth_court_video  # noqa: E402


def generate(data_dir: Path, args: argparse.Namespace) -> None:
    synth_court_video.main(
        [
            "--out",
            str(data_dir),
            "--duration",
            str(args.duration),
            "--fps",
            str(args.fps),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--fov",
            str(args.fov),
            "--ball-radius",
            str(args.ball_radius),
            "--seed",
            str(args.seed),
        ]
    )


def build_config(data_dir: Path, args: argparse.Namespace):
    config = load_config(ROOT / "config" / "settings.yaml", ROOT)
    for camera_id in ("camera1", "camera2"):
        camera = config.cameras[camera_id]
        camera.source = str(data_dir / f"{camera_id}.mp4")
        camera.calibration = str(data_dir / f"calibration_{camera_id}.json")
        camera.intrinsics = str(data_dir / f"intrinsics_{camera_id}.json")
        camera.loop = False
    config.processing.threaded = False
    config.processing.max_frames = int(args.max_frames)
    config.processing.quiet = bool(args.quiet)
    return config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic dual-camera end-to-end validation")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "synthetic" / "dual"))
    parser.add_argument("--output-dir", default=str(ROOT / "output"))
    parser.add_argument("--session-id", default="synth_e2e")
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--duration", type=float, default=3.7)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fov", type=float, default=50.0)
    parser.add_argument("--ball-radius", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--min-area", type=int, default=8, help="Colour-detector blob area")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--time-tolerance", type=float, default=0.35)
    parser.add_argument("--position-tolerance", type=float, default=1.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).resolve()
    ground_truth = data_dir / "ground_truth.json"
    if args.regenerate or not ground_truth.exists():
        generate(data_dir, args)

    config = build_config(data_dir, args)
    processor = DualCameraProcessor(
        config,
        detector_factory=lambda _cid: ColourThresholdBallDetector(min_area=args.min_area),
        output_dir=args.output_dir,
        session_id=args.session_id,
        verbose=not args.quiet,
    )
    code = processor.run()
    report = evaluate_session(
        processor.session_dir,
        ground_truth,
        time_tolerance_s=args.time_tolerance,
        position_tolerance_ft=args.position_tolerance,
    )
    print(format_report(report))
    report_path = processor.session_dir / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Evaluation report: {report_path}")
    return 0 if code == 0 and report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

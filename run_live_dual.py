"""Run the dual-camera live line caller without installing the package.

Examples:
    python run_live_dual.py                       # USB cameras 0 and 1
    python run_live_dual.py --camera1 1 --camera2 2
    python run_live_dual.py --video1 a.mp4 --video2 b.mp4 --headless
    python run_live_dual.py --list-cameras
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.camera.video_capture import list_cameras  # noqa: E402
from pickleball_ai.live_dual_cli import main  # noqa: E402


def _run() -> int:
    if "--list-cameras" in sys.argv:
        probes = list_cameras()
        if not probes:
            print("No camera devices responded.")
            return 1
        for index, width, height, backend in probes:
            print(f"camera {index}: {width}x{height} backend={backend}")
        return 0
    return main(project_root=ROOT)


if __name__ == "__main__":
    raise SystemExit(_run())

#!/usr/bin/env python3
"""Single startup entry point for the automatic two-camera line referee.

Usage:
    python main.py

Connect two USB cameras, aim both at the same painted line and launch.  The
application discovers the cameras, measures software sync, detects the target
line, calibrates each camera, then runs the existing bounce pipeline and
reports IN / OUT / ON LINE (ON LINE = IN).

Recorded debugging mode:
    python main.py --video1 a.mp4 --video2 b.mp4 --cal1 a.json --cal2 b.json

The previous single-camera processor is still reachable with ``--legacy``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _run() -> int:
    argv = sys.argv[1:]
    if "--legacy" in argv:
        from pickleball_ai.cli import main as legacy_main

        return legacy_main([arg for arg in argv if arg != "--legacy"], project_root=ROOT)
    from pickleball_ai.automation.app import main

    return main(argv, project_root=ROOT)


if __name__ == "__main__":
    raise SystemExit(_run())

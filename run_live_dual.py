"""Run the dual-camera live line caller without installing the package.

Examples:
    python run_live_dual.py                       # validated automatic selection
    python run_live_dual.py --camera1 0 --camera2 1   # force indexes
    python run_live_dual.py --video1 a.mp4 --video2 b.mp4 --headless
    python run_live_dual.py --list-cameras
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.live_dual_cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(project_root=ROOT))

"""Run the live detector without installing the package.

Examples:
    python run_live.py                        # camera 0, 1280x720
    python run_live.py --camera 1             # USB camera index 1
    python run_live.py --list-cameras
    python run_live.py --camera clip.mp4 --out-video out.mp4 --max-frames 300
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pickleball_live.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

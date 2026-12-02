"""Entry point for the two-camera pickleball AI system.

Examples:
    python main.py --camera1 0 --camera2 1
    python main.py --video1 camera1.mp4 --video2 camera2.mp4
    python main.py --config config/settings.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(project_root=ROOT))

#!/usr/bin/env python3
"""Automatic PC-side dependency installer for Pickleball AI.

Called by run.bat / check_cameras.bat on first launch (and safe to run again at
any time). It checks the runtime imports and runs
``python -m pip install -r requirements.txt`` when anything is missing.

What this installs automatically: the Python libraries in requirements.txt
(OpenCV, NumPy, PyYAML, SciPy, psutil, PyTorch, Ultralytics, and the optional
Windows pygrabber name helper). Phone apps and vendor virtual-webcam installers
(DroidCam/Iriun Windows clients) are NOT installed by this script: they are
third-party packages that must be installed manually from the official links in
phone_setup/PHONE_CAMERA_SETUP.md. No GPU driver is ever installed.

Usage:
    python tools/install_dependencies.py            # check + install if missing
    python tools/install_dependencies.py --force    # always run pip install
    python tools/install_dependencies.py --extras   # also install requirements-extras.txt (DEIMv2)
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# import module -> pip package
REQUIRED = [
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("yaml", "PyYAML"),
    ("scipy", "scipy"),
    ("psutil", "psutil"),
    ("torch", "torch"),
    ("ultralytics", "ultralytics"),
]


def missing_packages() -> list[str]:
    missing = []
    for mod, pkg in REQUIRED:
        if importlib.util.find_spec(mod) is None:
            missing.append(pkg)
    return missing


def run_pip(req_file: Path) -> int:
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(req_file)]
    print("[setup] " + " ".join(cmd))
    try:
        return subprocess.call(cmd)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] could not run pip: {exc}")
        return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Install Pickleball AI Python dependencies")
    ap.add_argument("--force", action="store_true", help="run pip install even if imports work")
    ap.add_argument("--extras", action="store_true", help="also install requirements-extras.txt (DEIMv2)")
    args = ap.parse_args(argv)

    missing = missing_packages()
    if missing or args.force:
        if missing:
            print("[setup] missing Python packages: " + ", ".join(missing))
        rc = run_pip(ROOT / "requirements.txt")
        if rc != 0:
            print("[error] dependency installation failed.")
            return rc
        missing = missing_packages()
        if missing:
            print("[error] still missing after install: " + ", ".join(missing))
            return 1
    else:
        print("[ok] Python runtime dependencies are present")

    if args.extras:
        rc = run_pip(ROOT / "requirements-extras.txt")
        if rc != 0:
            print("[error] optional extras installation failed.")
            return rc

    # Windows-only ordered DirectShow name helper is optional; report truthfully.
    try:
        import pygrabber  # noqa: F401
        print("[ok] pygrabber available (ordered DirectShow device names)")
    except Exception:
        if sys.platform.startswith("win"):
            print("[info] pygrabber not available - device names fall back to Windows PnP names "
                  "(built-in webcams are still always excluded)")
        else:
            print("[info] pygrabber is Windows-only; not required on this platform")
    print("[ok] PC-side dependencies ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

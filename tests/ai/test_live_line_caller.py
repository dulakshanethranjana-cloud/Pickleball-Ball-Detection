"""Headless integration test for the live single-camera line caller."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_live_line_caller_headless(tmp_path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "live"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    generated = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "run_synthetic_e2e.py"),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(tmp_path / "batch"),
            "--session-id",
            "prepare",
            "--regenerate",
            "--quiet",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert generated.returncode == 0, generated.stdout + "\n" + generated.stderr

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pickleball_ai.live_cli",
            "--source",
            str(data_dir / "camera1.mp4"),
            "--calibration",
            str(data_dir / "calibration_camera1.json"),
            "--detector",
            "color",
            "--headless",
            "--session-id",
            "pytest_live",
            "--output-dir",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    session = out_dir / "pytest_live"
    decisions = json.loads((session / "bounce_decisions.json").read_text(encoding="utf-8"))
    assert len(decisions["bounces"]) == 3
    assert [b["technical_classification"] for b in decisions["bounces"]] == [
        "IN",
        "UNCERTAIN",
        "OUT",
    ]
    assert [b["official_ruling"] for b in decisions["bounces"]] == [
        "IN",
        "UNDETERMINED",
        "OUT",
    ]
    for bounce in decisions["bounces"]:
        assert bounce["observations"][0]["phase"] == "first_contact"
        assert bounce["stills"]["camera1"]
        assert bounce["replays"]["camera1"]
        assert Path(bounce["stills"]["camera1"]).exists()
        assert Path(bounce["replays"]["camera1"]).stat().st_size > 0

    summary = json.loads((session / "session_summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "live-monocular"
    assert summary["decisions"]["technical"] == {"IN": 1, "OUT": 1, "ON": 0, "UNCERTAIN": 1}
    assert summary["camera"]["bounce_phases"] == {"first_contact": 3}

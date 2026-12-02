"""Synthetic dual-camera end-to-end validation (deterministic ground truth)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_synthetic_end_to_end(tmp_path) -> None:
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "output"
    command = [
        sys.executable,
        str(ROOT / "tools" / "run_synthetic_e2e.py"),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        "--session-id",
        "pytest_e2e",
        "--regenerate",
        "--quiet",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    session = output_dir / "pytest_e2e"
    report = json.loads((session / "evaluation.json").read_text(encoding="utf-8"))
    assert report["synthetic"] is True
    assert report["counts"] == {
        "ground_truth": 3,
        "predictions": 3,
        "matched": 3,
        "missed": 0,
        "false_positives": 0,
        "duplicates": 0,
    }
    assert report["detection"]["precision"] == 1.0
    assert report["detection"]["recall"] == 1.0
    assert report["landing_error_ft"]["max"] < 1.0
    assert report["classification"]["technical_correct"] == 3
    assert report["classification"]["official_correct"] == 3
    assert report["passed"] is True

    decisions = json.loads((session / "bounce_decisions.json").read_text(encoding="utf-8"))
    labels = [item["technical_classification"] for item in decisions["bounces"]]
    assert labels == ["IN", "ON", "OUT"]
    for bounce in decisions["bounces"]:
        assert bounce["refinement"] == "binocular-stereo"
        assert bounce["observations"][0]["phase"] == "first_contact"
        assert len(bounce["replays"]) == 2
        assert len(bounce["stills"]) == 2
        for replay in bounce["replays"].values():
            assert Path(replay).exists() and Path(replay).stat().st_size > 0
        for still in bounce["stills"].values():
            assert Path(still).exists() and Path(still).stat().st_size > 0

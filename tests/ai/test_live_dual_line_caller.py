"""Headless integration test for the unified dual-camera live caller."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _generate_synthetic(data_dir: Path, batch_dir: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "run_synthetic_e2e.py"),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(batch_dir),
            "--session-id",
            "prepare_dual",
            "--regenerate",
            "--quiet",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr


def test_dual_live_line_caller_headless(tmp_path) -> None:
    data_dir = tmp_path / "data"
    _generate_synthetic(data_dir, tmp_path / "batch")
    out_dir = tmp_path / "live_dual"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pickleball_ai.live_dual_cli",
            "--video1",
            str(data_dir / "camera1.mp4"),
            "--video2",
            str(data_dir / "camera2.mp4"),
            "--cal1",
            str(data_dir / "calibration_camera1.json"),
            "--cal2",
            str(data_dir / "calibration_camera2.json"),
            "--intrinsics1",
            str(data_dir / "intrinsics_camera1.json"),
            "--intrinsics2",
            str(data_dir / "intrinsics_camera2.json"),
            "--detector",
            "color",
            "--headless",
            "--session-id",
            "pytest_dual",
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

    session = out_dir / "pytest_dual"
    decisions = json.loads(
        (session / "bounce_decisions.json").read_text(encoding="utf-8")
    )
    bounces = decisions["bounces"]
    assert len(bounces) == 3
    # ON is kept as the technical classification but officially counts as IN.
    assert [b["technical_classification"] for b in bounces] == ["IN", "ON", "OUT"]
    assert [b["official_ruling"] for b in bounces] == ["IN", "IN", "OUT"]
    for bounce in bounces:
        assert {o["camera_id"] for o in bounce["observations"]} == {
            "camera1",
            "camera2",
        }
        assert bounce["refinement"] == "binocular-stereo"
        assert bounce["cameras"] == ["camera1", "camera2"]
        for camera_id in ("camera1", "camera2"):
            assert Path(bounce["stills"][camera_id]).exists()
            assert Path(bounce["replays"][camera_id]).stat().st_size > 0

    summary = json.loads((session / "session_summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "file-dual"
    assert summary["gui"]["mode"] == "file-dual"
    assert summary["gui"]["headless"] is True
    assert summary["decisions"]["technical"] == {
        "IN": 1,
        "OUT": 1,
        "ON": 1,
        "UNCERTAIN": 0,
    }
    assert summary["decisions"]["official"] == {
        "IN": 2,
        "OUT": 1,
        "UNDETERMINED": 0,
    }
    assert summary["cameras"]["camera1"]["frames_seen"] == 111
    assert summary["cameras"]["camera2"]["frames_seen"] == 111


def test_dual_view_composition(tmp_path) -> None:
    from pickleball_ai.config import load_config
    from pickleball_ai.live_dual_cli import DualLiveLineCaller

    config = load_config(ROOT / "config" / "settings.yaml", ROOT)
    config.processing.quiet = True

    class NullDetector:
        def detect(self, frame):  # noqa: ANN001, D401 - test double
            return []

        def warmup(self) -> None:
            pass

    caller = DualLiveLineCaller(
        config,
        detector_factory=lambda _cid: NullDetector(),
        output_dir=tmp_path / "compose",
        session_id="compose",
        headless=True,
        display_width=1000,
        verbose=False,
    )
    frame = np.full((540, 960, 3), 60, dtype=np.uint8)
    caller._latest_frames["camera1"] = (frame.copy(), 1, 0.0)
    caller._latest_frames["camera2"] = (frame.copy(), 1, 0.0)

    canvas = caller.compose_display(time.monotonic())
    assert canvas is not None
    assert canvas.shape[1] == 1000
    assert canvas.shape[0] > 400
    assert canvas.dtype == np.uint8
    # The bottom panel must contain the unified-result text, not only feeds.
    panel = canvas[-196:, :, :]
    assert int(panel.max()) > 0

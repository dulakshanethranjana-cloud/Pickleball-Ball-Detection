"""Headless integration test for the unified dual-camera live caller."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
FRAMES = 111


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


@pytest.fixture(scope="module")
def synthetic_data(tmp_path_factory) -> Path:
    """Generate the deterministic two-camera fixture once per test module."""
    base = tmp_path_factory.mktemp("dual_fixture")
    data_dir = base / "data"
    _generate_synthetic(data_dir, base / "batch")
    return data_dir


def _make_caller(
    data_dir: Path,
    output_dir: Path,
    *,
    loop: bool = False,
    max_frames: int = 0,
):
    from pickleball_ai.config import load_config
    from pickleball_ai.detection.ball_detector import ColourThresholdBallDetector
    from pickleball_ai.live_dual_cli import DualLiveLineCaller

    config = load_config(ROOT / "config" / "settings.yaml", ROOT)
    for camera_id in ("camera1", "camera2"):
        camera = config.cameras[camera_id]
        camera.source = str(data_dir / f"{camera_id}.mp4")
        camera.calibration = str(data_dir / f"calibration_{camera_id}.json")
        camera.intrinsics = str(data_dir / f"intrinsics_{camera_id}.json")
        camera.loop = loop
    config.court.ball_radius_ft = 0.2
    config.court.auto_detect = False
    config.processing.quiet = True
    config.processing.max_frames = max_frames
    return DualLiveLineCaller(
        config,
        detector_factory=lambda _cid: ColourThresholdBallDetector(),
        output_dir=output_dir,
        session_id="pytest_dual_gui",
        headless=True,
        record_path=output_dir / "view.mp4",
        verbose=False,
    )


def test_dual_live_line_caller_headless(tmp_path, synthetic_data) -> None:
    data_dir = synthetic_data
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


def test_gui_decision_history_and_replay_navigation(tmp_path, synthetic_data) -> None:
    caller = _make_caller(synthetic_data, tmp_path / "history")
    assert caller.run() == 0

    history = caller._decision_history
    assert [decision.event_id for decision in history] == [1, 2, 3]
    assert [decision.display_technical for decision in history] == ["IN", "ON", "OUT"]
    # ON is the technical call; the official ruling must be IN.
    assert [decision.official for decision in history] == ["IN", "IN", "OUT"]

    summary = json.loads(
        (caller.session_dir / "session_summary.json").read_text(encoding="utf-8")
    )
    gui = summary["gui"]
    assert gui["decision_count"] == 3
    assert [item["event_id"] for item in gui["decisions"]] == [1, 2, 3]
    assert [item["technical_classification"] for item in gui["decisions"]] == [
        "IN",
        "ON",
        "OUT",
    ]
    assert [item["official_ruling"] for item in gui["decisions"]] == [
        "IN",
        "IN",
        "OUT",
    ]
    # Backward compatibility: the latest decision is still present on its own.
    assert gui["latest_decision"]["event_id"] == 3
    assert gui["latest_decision"]["technical_classification"] == "OUT"

    # Navigation clamps at both ends and follows the selected replay.
    assert caller.selected_decision.event_id == 3
    caller._handle_key(ord("["), time.monotonic())
    assert caller.selected_decision.event_id == 2
    caller._handle_key(ord("["), time.monotonic())
    assert caller.selected_decision.event_id == 1
    caller._handle_key(ord("["), time.monotonic())
    assert caller.selected_decision.event_id == 1
    caller._handle_key(ord("]"), time.monotonic())
    assert caller.selected_decision.event_id == 2
    caller._handle_key(ord("."), time.monotonic())
    assert caller.selected_decision.event_id == 3

    messages: list[str] = []
    caller._print = messages.append  # type: ignore[method-assign]
    caller._select_previous_decision()
    caller._handle_key(ord("2"), time.monotonic())
    caller._handle_key(ord("r"), time.monotonic())
    assert "bounce_002" in messages[-1]
    assert "camera2_replay.mp4" in messages[-1]

    # The history panel renders all three calls without dropping earlier ones.
    canvas = caller.compose_display(time.monotonic())
    assert canvas is not None
    assert canvas.shape[0] > 400
    assert int(canvas[-40:, :, :].max()) > 0


def test_looped_playback_starts_new_sequence(tmp_path, synthetic_data) -> None:
    caller = _make_caller(
        synthetic_data,
        tmp_path / "looped",
        loop=True,
        max_frames=2 * FRAMES,
    )
    assert caller.run() == 0

    assert caller._loop_files is True
    assert caller._playback_passes == 2
    history = caller._decision_history
    assert [decision.event_id for decision in history] == [1, 2, 3, 4, 5, 6]
    # The second pass is processed as a fresh sequence, so it emits again.
    assert [decision.display_technical for decision in history] == [
        "IN",
        "ON",
        "OUT",
    ] * 2
    assert [decision.official for decision in history] == ["IN", "IN", "OUT"] * 2

    # No decision is duplicated inside a pass, and every event has its own
    # evidence directory, stills and replays from both cameras.
    assert len({decision.event_id for decision in history}) == 6
    for decision in history:
        assert decision.evidence_dir is not None
        assert Path(decision.evidence_dir).is_dir()
        assert set(decision.still_paths) == {"camera1", "camera2"}
        assert set(decision.replay_paths) == {"camera1", "camera2"}
        for path in list(decision.still_paths.values()) + list(
            decision.replay_paths.values()
        ):
            assert Path(path).is_file()
            assert Path(path).stat().st_size > 0

    summary = json.loads(
        (caller.session_dir / "session_summary.json").read_text(encoding="utf-8")
    )
    assert summary["gui"]["playback_passes"] == 2
    assert summary["gui"]["loop_files"] is True
    assert summary["gui"]["decision_count"] == 6
    assert len(summary["gui"]["decisions"]) == 6
    assert summary["decisions"]["bounces"] == 6
    assert summary["cameras"]["camera1"]["frames_seen"] == 2 * FRAMES
    assert summary["cameras"]["camera2"]["frames_seen"] == 2 * FRAMES
    # Detector and phase summaries stay cumulative across the two passes.
    assert summary["cameras"]["camera1"]["bounce_phases"] == {"first_contact": 6}
    assert summary["cameras"]["camera2"]["bounce_phases"] == {"first_contact": 6}
    assert summary["cameras"]["camera1"]["bounce_detector"]["accepted"] == 6
    assert summary["cameras"]["camera2"]["bounce_detector"]["accepted"] == 6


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

"""Dual live-window camera resolution tests (mocked devices)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.automation.camera_selection import (  # noqa: E402
    CameraPlan,
    SelectedCamera,
)
from pickleball_ai.automation.cameras import CameraDevice  # noqa: E402
from pickleball_ai.camera.feed_validation import FeedCheck, PairCheck  # noqa: E402
from pickleball_ai.live_dual_cli import _resolve_live_sources  # noqa: E402


def _plan(*indexes: int, single: bool = False) -> CameraPlan:
    selected = [
        SelectedCamera(
            role=f"camera{position + 1}",
            device=CameraDevice(index, 1280, 720, "msmf"),
            name=f"iVCam camera (index {index})",
            kind="ivcam",
        )
        for position, index in enumerate(indexes)
    ]
    return CameraPlan(
        mode="single" if single else "dual",
        case="ivcam",
        selected=selected,
        reason="3 iVCam cameras: using both iPhones, built-in webcam excluded",
    )


def _pair(first_ok: bool = True, second_ok: bool = True, duplicate: bool = False) -> PairCheck:
    return PairCheck(
        first=FeedCheck(0, first_ok, "" if first_ok else "feed is black"),
        second=FeedCheck(1, second_ok, "" if second_ok else "feed is frozen"),
        duplicate=duplicate,
        duplicate_reason="two indexes delivered the same view" if duplicate else "",
    )


class FakeDiscover:
    def __init__(self, plans):
        self.plans = list(plans)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.plans[min(len(self.calls) - 1, len(self.plans) - 1)]


class FakeValidate:
    def __init__(self, pairs):
        self.pairs = list(pairs)
        self.calls: list[tuple[int, int]] = []

    def __call__(self, first, second, **_kwargs):
        self.calls.append((first, second))
        return self.pairs[min(len(self.calls) - 1, len(self.pairs) - 1)]


def test_auto_selection_uses_the_validated_plan(tmp_path: Path) -> None:
    discover = FakeDiscover([_plan(0, 1)])
    validate = FakeValidate([_pair()])
    indexes, names, error = _resolve_live_sources(
        tmp_path,
        forced=(None, None),
        fps=30,
        backend="auto",
        discover=discover,
        validate=validate,
        log=lambda _message: None,
    )
    assert error is None
    assert indexes == {"camera1": 0, "camera2": 1}
    assert names and names["camera1"].startswith("iVCam camera")
    assert validate.calls == [(0, 1)]
    assert discover.calls[0]["exclude_indexes"] == ()
    assert discover.calls[0]["wait_seconds"] == 0.0


def test_auto_selection_rejects_a_black_feed_and_reselects(tmp_path: Path) -> None:
    logs: list[str] = []
    discover = FakeDiscover([_plan(1, 2), _plan(0, 1)])
    validate = FakeValidate([_pair(first_ok=False, second_ok=False), _pair()])
    indexes, _names, error = _resolve_live_sources(
        tmp_path,
        forced=(None, None),
        fps=30,
        backend="auto",
        discover=discover,
        validate=validate,
        log=logs.append,
    )
    assert error is None
    assert indexes == {"camera1": 0, "camera2": 1}
    assert discover.calls[1]["exclude_indexes"] == (1, 2)
    assert any("rejected camera1 index 1" in line for line in logs)
    assert not any("warning" in line for line in logs)


def test_duplicate_feeds_are_rejected_then_reselected(tmp_path: Path) -> None:
    discover = FakeDiscover([_plan(1, 2), _plan(0, 1)])
    validate = FakeValidate([_pair(duplicate=True), _pair()])
    indexes, _names, error = _resolve_live_sources(
        tmp_path,
        forced=(None, None),
        fps=30,
        backend="auto",
        discover=discover,
        validate=validate,
        log=lambda _message: None,
    )
    assert error is None
    assert indexes == {"camera1": 0, "camera2": 1}


def test_forced_indexes_are_validated_and_warn_when_they_lose_mapping(
    tmp_path: Path,
) -> None:
    logs: list[str] = []
    discover = FakeDiscover([_plan(0, 1)])
    validate = FakeValidate([_pair()])
    indexes, names, error = _resolve_live_sources(
        tmp_path,
        forced=(1, 2),
        fps=30,
        backend="auto",
        discover=discover,
        validate=validate,
        log=logs.append,
    )
    assert error is None
    assert indexes == {"camera1": 1, "camera2": 2}
    assert names is None
    assert any("differ from the validated selection 0/1" in line for line in logs)


def test_forced_indexes_fail_without_substitution(tmp_path: Path) -> None:
    validate = FakeValidate([_pair(second_ok=False)])
    indexes, _names, error = _resolve_live_sources(
        tmp_path,
        forced=(1, 2),
        fps=30,
        backend="auto",
        discover=FakeDiscover([_plan(0, 1)]),
        validate=validate,
        log=lambda _message: None,
    )
    assert indexes is None
    assert error and "failed feed validation" in error
    assert "Remove --camera1/--camera2" in error


def test_single_camera_plan_reports_the_blocker(tmp_path: Path) -> None:
    indexes, _names, error = _resolve_live_sources(
        tmp_path,
        forced=(None, None),
        fps=30,
        backend="auto",
        discover=FakeDiscover([_plan(0, single=True)]),
        validate=FakeValidate([_pair()]),
        log=lambda _message: None,
    )
    assert indexes is None
    assert error and "single-camera window" in error

"""Feed validation, duplicate detection and reconnect tests.

All devices here are simulated with numpy frames and fake capture objects;
no physical camera is required.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.camera import video_capture  # noqa: E402
from pickleball_ai.camera.feed_validation import (  # noqa: E402
    StreamWatchdog,
    evaluate_frames,
    validate_feed,
    validate_pair,
)
from pickleball_ai.camera.video_capture import CameraStream, VideoSource  # noqa: E402


class FakeStatus:
    def __init__(self) -> None:
        self.connected = True
        self.eof = False
        self.error = ""
        self.reconnects = 0
        self.frames_read = 0
        self.failed_reads = 0


class FakeSource:
    """VideoSource-shaped object that replays prepared frames."""

    def __init__(self, frames, *, open_ok: bool = True) -> None:
        self.frames = list(frames)
        self.open_ok = open_ok
        self.status = FakeStatus()
        self.i = 0
        self.closed = False

    def open(self) -> bool:
        self.status.connected = self.open_ok
        if not self.open_ok:
            self.status.error = "device busy"
        return self.open_ok

    def read(self):
        if self.i >= len(self.frames):
            self.status.failed_reads += 1
            return False, None, self.i, 0.0
        frame = self.frames[self.i]
        index = self.i
        self.i += 1
        self.status.frames_read += 1
        return True, frame, index, index / 30.0

    def close(self) -> None:
        self.closed = True
        self.status.connected = False


def _noisy(seed: int, size=(120, 160)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size + (3,), dtype=np.uint8)


def _dark(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((120, 160, 3), 18, dtype=np.int16)
    noise = rng.integers(-5, 6, base.shape, dtype=np.int16)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _black() -> np.ndarray:
    return np.zeros((120, 160, 3), dtype=np.uint8)


def _black_with_sparse_logo(seed: int = 0) -> np.ndarray:
    """Black screen with a tiny flickering logo, as a virtual camera shows."""
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    if seed % 2:
        frame[0:2, 0:2] = 230
    return frame


# -- frame evaluation ------------------------------------------------------
def test_all_black_frames_are_rejected() -> None:
    check = evaluate_frames([_black() for _ in range(12)], min_frames=8)
    assert not check.ok
    assert "black" in check.reason


def test_flickering_black_screen_with_logo_is_rejected() -> None:
    frames = [_black_with_sparse_logo(seed) for seed in range(12)]
    check = evaluate_frames(frames, min_frames=8)
    assert not check.ok
    assert "black" in check.reason


def test_dark_but_noisy_frames_are_accepted() -> None:
    frames = [_dark(seed) for seed in range(12)]
    check = evaluate_frames(frames, min_frames=8)
    assert check.ok, check.reason
    assert check.mean_luma < 30


def test_frozen_frames_are_rejected() -> None:
    frozen = _noisy(0)
    check = evaluate_frames([frozen.copy() for _ in range(12)], min_frames=8)
    assert not check.ok
    assert "frozen" in check.reason


def test_too_few_frames_are_rejected() -> None:
    check = evaluate_frames([_noisy(0) for _ in range(3)], min_frames=8)
    assert not check.ok
    assert "required frames" in check.reason


def test_inconsistent_frame_size_is_rejected() -> None:
    frames = [_noisy(0), _noisy(1, size=(240, 320)), _noisy(2)]
    check = evaluate_frames(frames, min_frames=3)
    assert not check.ok
    assert "size" in check.reason


# -- single feed -----------------------------------------------------------
def test_black_camera_is_rejected_even_though_it_opens() -> None:
    check = validate_feed(
        3,
        frames=10,
        min_frames=6,
        source_factory=lambda index: FakeSource([_black()] * 20),
    )
    assert not check.ok
    assert "black" in check.reason


def test_valid_camera_passes_validation() -> None:
    check = validate_feed(
        0,
        frames=10,
        min_frames=6,
        source_factory=lambda index: FakeSource([_noisy(seed) for seed in range(20)]),
    )
    assert check.ok, check.reason
    assert check.frames >= 6


def test_camera_that_never_opens_is_rejected() -> None:
    check = validate_feed(
        2,
        frames=6,
        min_frames=3,
        source_factory=lambda index: FakeSource([], open_ok=False),
    )
    assert not check.ok
    assert "busy" in check.reason


# -- two simultaneous feeds ------------------------------------------------
def test_two_independent_feeds_pass_pair_validation() -> None:
    pair = validate_pair(
        0,
        1,
        frames=8,
        min_frames=5,
        source_factory=lambda index: FakeSource(
            [_noisy(seed + 100 * index) for seed in range(12)]
        ),
    )
    assert pair.first.ok and pair.second.ok
    assert not pair.duplicate
    assert pair.ok


def test_duplicated_feeds_are_rejected() -> None:
    shared = [_noisy(seed) for seed in range(12)]
    pair = validate_pair(
        0,
        1,
        frames=8,
        min_frames=5,
        source_factory=lambda index: FakeSource(shared),
    )
    assert pair.first.ok and pair.second.ok
    assert pair.duplicate
    assert not pair.ok
    assert "identical" in pair.duplicate_reason


def test_same_index_pair_is_never_accepted() -> None:
    pair = validate_pair(
        1,
        1,
        source_factory=lambda index: FakeSource([_noisy(seed) for seed in range(12)]),
    )
    assert pair.duplicate
    assert not pair.ok


def test_one_black_feed_breaks_the_pair() -> None:
    pair = validate_pair(
        0,
        1,
        frames=8,
        min_frames=5,
        source_factory=lambda index: FakeSource(
            [_noisy(seed) for seed in range(12)]
            if index == 0
            else [_black() for _ in range(12)]
        ),
    )
    assert pair.first.ok
    assert not pair.second.ok
    assert not pair.ok


# -- runtime watchdog ------------------------------------------------------
def test_watchdog_rejects_black_camera_after_connect() -> None:
    watchdog = StreamWatchdog()
    watchdog.begin_probe(6)
    reasons = [
        watchdog.observe(_black_with_sparse_logo(seed)) for seed in range(6)
    ]
    assert reasons[-1] == "feed is black after (re)connect"


def test_watchdog_accepts_moving_frames_then_flags_black_streak() -> None:
    watchdog = StreamWatchdog(black_frames=4)
    watchdog.begin_probe(4)
    for seed in range(4):
        assert watchdog.observe(_noisy(seed)) is None
    reasons = [watchdog.observe(_black()) for _ in range(4)]
    assert reasons[-1] == "feed went black"


def test_watchdog_flags_frozen_feed() -> None:
    watchdog = StreamWatchdog(static_frames=5)
    watchdog.begin_probe(4)
    for seed in range(4):
        assert watchdog.observe(_noisy(seed)) is None
    frozen = _noisy(50)
    reasons = []
    for _ in range(6):
        reasons.append(watchdog.observe(frozen.copy()))
    assert any(reason is not None for reason in reasons)


# -- stream-level revalidation with a fake live source ---------------------
class FakeLiveSource:
    is_live = True
    is_file = False

    def __init__(self, frames) -> None:
        self.frames = list(frames)
        self.status = FakeStatus()
        self.on_reconnect = None
        self.frame_index = 0
        self._i = 0

    def open(self) -> bool:
        self.status.connected = True
        return True

    def read_next(self):
        frame = self.frames[self._i % len(self.frames)]
        index = self._i
        self._i += 1
        self.frame_index += 1
        return frame, index, time.monotonic()

    def close_capture(self) -> None:
        self.status.connected = False

    def close(self) -> None:
        self.status.connected = False

    @property
    def resolution(self):
        return (160, 120)


def test_stream_watchdog_marks_black_feed_disconnected() -> None:
    stream = CameraStream(
        0,
        watchdog_probe_frames=4,
        source_factory=lambda: FakeLiveSource([_black() for _ in range(4)]),
    )
    assert stream.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not stream.error:
            time.sleep(0.02)
        assert "black" in stream.error
        assert not stream.connected
        assert stream.reconnects >= 1
    finally:
        stream.stop()


def test_stream_watchdog_keeps_valid_feed_connected() -> None:
    frames = [_noisy(seed) for seed in range(30)]
    stream = CameraStream(
        0,
        watchdog_probe_frames=4,
        source_factory=lambda: FakeLiveSource(frames),
    )
    assert stream.start()
    try:
        time.sleep(0.2)
        assert stream.error == ""
        assert stream.connected
    finally:
        stream.stop()


# -- VideoSource disconnect / reconnect ------------------------------------
class FakeCapture:
    instances: list["FakeCapture"] = []

    def __init__(self, source, backend=0) -> None:
        self.source = source
        self.reads = 0
        FakeCapture.instances.append(self)

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV API
        return True

    def set(self, *args) -> bool:  # noqa: N802
        return True

    def get(self, prop) -> float:  # noqa: N802
        import cv2

        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def read(self):
        self.reads += 1
        first_handle = FakeCapture.instances[0] is self
        if first_handle and self.reads > 3:
            return False, None
        return True, _noisy(self.reads + 1000 * len(FakeCapture.instances))

    def release(self) -> None:  # noqa: N802
        return None


def test_video_source_reconnects_after_disconnect(monkeypatch) -> None:
    FakeCapture.instances.clear()
    monkeypatch.setattr(video_capture.cv2, "VideoCapture", FakeCapture)
    reconnects: list[int] = []
    source = VideoSource(0, backend="auto", reconnect_interval=0.001, warmup_reads=1)
    source.on_reconnect = lambda: reconnects.append(1)
    assert source.open()
    frames_after = 0
    try:
        for _ in range(40):
            item = source.read_next()
            if item is not None and source.status.frames_read > 4:
                frames_after += 1
            if reconnects and frames_after >= 3:
                break
        assert reconnects, "disconnect was not detected"
        assert source.status.reconnects >= 1 or reconnects
        assert frames_after >= 3, "frames did not resume after reconnection"
    finally:
        source.close()

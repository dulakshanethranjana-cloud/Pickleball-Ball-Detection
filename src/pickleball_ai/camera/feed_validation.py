"""Frame-level validation for live capture devices.

``VideoCapture.isOpened()`` only proves that a driver accepted the request.
A virtual camera such as an iVCam feed can open and still deliver an all-black
or frozen image.  The checks here are deliberately conservative: a dark but
noisy real scene must pass, so a feed is rejected only when *every* sampled
frame is black or when every consecutive pair is pixel-identical.  The same
rules run at startup (``validate_feed`` / ``validate_pair``) and continuously
on each live stream (``StreamWatchdog``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

import cv2
import numpy as np

MIN_DIMENSION = 64
SAMPLE_SCALE = 4


@dataclass(frozen=True)
class FeedCheck:
    index: int
    ok: bool
    reason: str = ""
    frames: int = 0
    width: int = 0
    height: int = 0
    mean_luma: float = 0.0
    static: bool = False


@dataclass(frozen=True)
class PairCheck:
    first: FeedCheck
    second: FeedCheck
    duplicate: bool = False
    duplicate_reason: str = ""

    @property
    def ok(self) -> bool:
        return self.first.ok and self.second.ok and not self.duplicate


def _gray_sample(frame: np.ndarray, scale: int = SAMPLE_SCALE) -> Optional[np.ndarray]:
    if frame is None:
        return None
    shape = getattr(frame, "shape", ())
    if len(shape) < 2 or shape[0] < 2 or shape[1] < 2:
        return None
    small = frame[:: max(1, scale), :: max(1, scale)]
    if small.ndim == 3:
        channels = small.shape[2]
        if channels == 4:
            small = cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY)
        elif channels >= 3:
            small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        elif channels == 1:
            small = small[:, :, 0]
        else:
            return None
    return small.astype(np.float32)


def evaluate_frames(
    frames: Sequence[Optional[np.ndarray]],
    *,
    index: int = -1,
    min_frames: int = 8,
    black_level: float = 8.0,
    static_epsilon: float = 0.05,
) -> FeedCheck:
    """Judge a batch of frames from one live device."""
    clean = [frame for frame in frames if frame is not None and getattr(frame, "size", 0) > 0]
    if not clean:
        return FeedCheck(index, False, "no frames retrieved")
    if len(clean) < min_frames:
        return FeedCheck(
            index,
            False,
            f"only {len(clean)} of {min_frames} required frames retrieved",
            frames=len(clean),
        )
    shapes = {(int(frame.shape[0]), int(frame.shape[1])) for frame in clean}
    if len(shapes) != 1:
        return FeedCheck(index, False, "frame size changed mid-stream", frames=len(clean))
    height, width = next(iter(shapes))
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        return FeedCheck(
            index,
            False,
            f"frame size {width}x{height} is below {MIN_DIMENSION}x{MIN_DIMENSION}",
            frames=len(clean),
            width=width,
            height=height,
        )
    samples = [_gray_sample(frame) for frame in clean]
    samples = [sample for sample in samples if sample is not None]
    if not samples:
        return FeedCheck(index, False, "frames could not be decoded", frames=len(clean))
    means = [float(sample.mean()) for sample in samples]
    # 99th-percentile brightness stays ~0 for a black screen even when the
    # placeholder has a sparse bright logo; a genuinely dark scene with any
    # visible structure (or noise) exceeds the level.
    levels = [float(np.percentile(sample, 99)) for sample in samples]
    if all(level <= black_level for level in levels):
        return FeedCheck(
            index,
            False,
            f"every frame is black (brightest 1% at {max(levels):.1f}/255)",
            frames=len(clean),
            width=width,
            height=height,
            mean_luma=max(means),
        )
    static = False
    if len(samples) >= 3:
        moved = False
        for previous, current in zip(samples, samples[1:]):
            if previous.shape != current.shape:
                moved = True
                break
            if float(np.abs(previous - current).mean()) > static_epsilon:
                moved = True
                break
        static = not moved
        if static:
            return FeedCheck(
                index,
                False,
                "frames are frozen (consecutive frames are identical)",
                frames=len(clean),
                width=width,
                height=height,
                mean_luma=float(np.mean(means)),
                static=True,
            )
    return FeedCheck(
        index,
        True,
        "",
        frames=len(clean),
        width=width,
        height=height,
        mean_luma=float(np.mean(means)),
    )


def _collect(source, target: int, min_frames: int, timeout_s: float) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    deadline = time.monotonic() + max(0.1, timeout_s)
    while len(frames) < target and time.monotonic() < deadline:
        ok, frame, _, _ = source.read()
        if ok and frame is not None:
            frames.append(frame)
        else:
            time.sleep(0.05)
    return frames


def _make_source(
    factory: Optional[Callable[[int], object]],
    index: int,
    width: int,
    height: int,
    fps: int,
    backend: str,
):
    if factory is not None:
        return factory(index)
    from .video_capture import VideoSource

    return VideoSource(index, width, height, fps, backend, warmup_reads=1)


def validate_feed(
    index: int,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    backend: str = "auto",
    frames: int = 12,
    min_frames: int = 8,
    timeout_s: float = 5.0,
    source_factory: Optional[Callable[[int], object]] = None,
) -> FeedCheck:
    """Open one device, read several frames and judge them (conservatively)."""
    source = _make_source(source_factory, index, width, height, fps, backend)
    try:
        if not source.open():
            error = getattr(getattr(source, "status", None), "error", "")
            return FeedCheck(index, False, error or "could not be opened")
        collected = _collect(source, frames, min_frames, timeout_s)
    finally:
        try:
            source.close()
        except Exception:
            pass
    return evaluate_frames(
        collected,
        index=index,
        min_frames=min(min_frames, max(3, frames // 2)),
    )


def validate_pair(
    first_index: int,
    second_index: int,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    backend: str = "auto",
    frames: int = 10,
    min_frames: int = 6,
    timeout_s: float = 6.0,
    duplicate_threshold: float = 1.0,
    duplicate_min: int = 3,
    source_factory: Optional[Callable[[int], object]] = None,
) -> PairCheck:
    """Open both devices together and check each feed plus cross-duplication."""
    if first_index == second_index:
        same = FeedCheck(first_index, False, "camera1 and camera2 resolved to the same index")
        return PairCheck(same, same, duplicate=True, duplicate_reason="same capture index")
    first = _make_source(source_factory, first_index, width, height, fps, backend)
    second = _make_source(source_factory, second_index, width, height, fps, backend)
    first_frames: list[np.ndarray] = []
    second_frames: list[np.ndarray] = []
    try:
        opened_first = first.open()
        opened_second = second.open()
        if opened_first and opened_second:
            deadline = time.monotonic() + max(0.5, timeout_s)
            while (
                (len(first_frames) < frames or len(second_frames) < frames)
                and time.monotonic() < deadline
            ):
                progressed = False
                if len(first_frames) < frames:
                    ok, frame, _, _ = first.read()
                    if ok and frame is not None:
                        first_frames.append(frame)
                        progressed = True
                if len(second_frames) < frames:
                    ok, frame, _, _ = second.read()
                    if ok and frame is not None:
                        second_frames.append(frame)
                        progressed = True
                if not progressed:
                    time.sleep(0.02)
    finally:
        for source in (first, second):
            try:
                source.close()
            except Exception:
                pass
    first_check = (
        evaluate_frames(first_frames, index=first_index, min_frames=min(min_frames, frames))
        if first_frames or opened_first
        else FeedCheck(first_index, False, "could not be opened")
    )
    second_check = (
        evaluate_frames(second_frames, index=second_index, min_frames=min(min_frames, frames))
        if second_frames or opened_second
        else FeedCheck(second_index, False, "could not be opened")
    )
    duplicate = False
    reason = ""
    if first_check.ok and second_check.ok:
        duplicate, reason = _duplicate_feed(first_frames, second_frames, duplicate_threshold, duplicate_min)
    return PairCheck(first_check, second_check, duplicate=duplicate, duplicate_reason=reason)


def _duplicate_feed(
    first_frames: Sequence[np.ndarray],
    second_frames: Sequence[np.ndarray],
    threshold: float,
    minimum: int,
) -> tuple[bool, str]:
    pairs = list(zip(first_frames, second_frames))
    samples = []
    for left, right in pairs[-8:]:
        if left is None or right is None:
            continue
        left_sample = _gray_sample(left)
        right_sample = _gray_sample(right)
        if left_sample is None or right_sample is None:
            continue
        if left_sample.shape != right_sample.shape:
            return False, ""
        samples.append(float(np.abs(left_sample - right_sample).mean()))
    if len(samples) < minimum:
        return False, ""
    matching = sum(1 for diff in samples if diff <= threshold)
    if matching >= max(minimum, len(samples) - 1):
        return (
            True,
            "both capture indexes delivered the same frames "
            f"({matching}/{len(samples)} pairs identical)",
        )
    return False, ""


class StreamWatchdog:
    """Incremental runtime check applied after every live (re)connect.

    ``begin_probe`` requires the first frames of a fresh connection to include
    a non-black, updating image.  Afterwards the watchdog only fails on a long
    all-black streak or a long run of pixel-identical frames, so a dark or
    static real scene is not rejected for a few transient frames.
    """

    def __init__(
        self,
        *,
        sample_scale: int = SAMPLE_SCALE,
        black_level: float = 8.0,
        black_frames: int = 150,
        static_frames: int = 300,
        diff_epsilon: float = 0.05,
    ) -> None:
        self.sample_scale = max(1, int(sample_scale))
        self.black_level = float(black_level)
        self.black_frames = max(1, int(black_frames))
        self.static_frames = max(1, int(static_frames))
        self.diff_epsilon = float(diff_epsilon)
        self.reset()

    def reset(self) -> None:
        self._prev: Optional[np.ndarray] = None
        self._black_run = 0
        self._static_run = 0
        self._probe_total = 0
        self._probe_left = 0
        self._probe_black = 0
        self._probe_moved = False
        self._muted = False

    def begin_probe(self, frames: int = 8) -> None:
        self._prev = None
        self._black_run = 0
        self._static_run = 0
        self._probe_total = max(2, int(frames))
        self._probe_left = self._probe_total
        self._probe_black = 0
        self._probe_moved = False
        self._muted = False

    @property
    def probing(self) -> bool:
        return self._probe_left > 0

    def observe(self, frame: Optional[np.ndarray]) -> Optional[str]:
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        sample = _gray_sample(frame, self.sample_scale)
        if sample is None:
            return None
        is_black = float(np.percentile(sample, 99)) <= self.black_level
        changed = None
        if self._prev is not None and self._prev.shape == sample.shape:
            changed = bool(np.abs(sample - self._prev).mean() > self.diff_epsilon)
        self._prev = sample
        if self._probe_left > 0:
            self._probe_left -= 1
            if is_black:
                self._probe_black += 1
            if changed:
                self._probe_moved = True
            if self._probe_left == 0 and not self._muted:
                if self._probe_black >= self._probe_total:
                    self._muted = True
                    return "feed is black after (re)connect"
                if not self._probe_moved:
                    self._muted = True
                    return "feed is frozen after (re)connect"
            return None
        if self._muted:
            return None
        self._black_run = self._black_run + 1 if is_black else 0
        self._static_run = 0 if changed is not False else self._static_run + 1
        if self._black_run >= self.black_frames:
            self._muted = True
            self._black_run = 0
            return "feed went black"
        if self._static_run >= self.static_frames:
            self._muted = True
            self._static_run = 0
            return "feed froze"
        return None

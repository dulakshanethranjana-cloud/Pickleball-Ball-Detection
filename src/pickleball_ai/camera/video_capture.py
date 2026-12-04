"""USB / RTSP / video-file capture with timestamps and reconnection."""

from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

import cv2

from .feed_validation import StreamWatchdog

SourceType = Union[int, str]
NetworkPrefixes = ("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://")


def resolve_backend(name: str) -> int:
    key = (name or "auto").strip().upper()
    if key in ("", "AUTO"):
        return cv2.CAP_ANY
    attr = f"CAP_{key}"
    if hasattr(cv2, attr):
        return int(getattr(cv2, attr))
    raise ValueError(f"unknown capture backend {name!r}")


def backend_candidates(name: str, source: SourceType) -> list[int]:
    if not isinstance(source, int):
        return [resolve_backend(name) if (name or "auto").upper() != "AUTO" else cv2.CAP_ANY]
    if (name or "auto").upper() != "AUTO":
        return [resolve_backend(name)]
    candidates: list[Optional[int]] = [cv2.CAP_ANY]
    if platform.system() == "Windows":
        candidates = [
            getattr(cv2, "CAP_DSHOW", None),
            getattr(cv2, "CAP_MSMF", None),
            cv2.CAP_ANY,
        ]
    return [c for c in candidates if c is not None]


def is_network_source(source: SourceType) -> bool:
    return isinstance(source, str) and source.lower().startswith(NetworkPrefixes)


def source_is_live(source: SourceType) -> bool:
    return isinstance(source, int) or is_network_source(source)


def source_label(source: SourceType) -> str:
    if isinstance(source, int):
        return f"camera {source}"
    text = str(source)
    if is_network_source(source):
        return text
    return Path(text).name or text


@dataclass
class SourceStatus:
    connected: bool = False
    eof: bool = False
    error: str = ""
    reconnects: int = 0
    frames_read: int = 0
    failed_reads: int = 0


class VideoSource:
    """Synchronous frame source used directly in deterministic file mode."""

    def __init__(
        self,
        source: SourceType,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        backend: str = "auto",
        loop: bool = False,
        reconnect_interval: float = 2.0,
        warmup_reads: int = 2,
    ) -> None:
        self.source = source
        self.width = int(width)
        self.height = int(height)
        self.requested_fps = float(fps)
        self.backend = backend
        self.loop = bool(loop)
        self.reconnect_interval = float(reconnect_interval)
        self.warmup_reads = int(warmup_reads)
        self.cap: Optional[cv2.VideoCapture] = None
        self.backend_name = ""
        self.is_live = source_is_live(source)
        self.is_file = not self.is_live
        self.status = SourceStatus()
        self.actual_width = 0
        self.actual_height = 0
        self.media_fps = float(fps) if fps > 0 else 30.0
        self.frame_index = 0
        self._last_ts = -1.0
        self._closed = False
        self._primed = None
        self.on_reconnect: Optional[Callable[[], None]] = None

    # -- lifecycle ---------------------------------------------------------
    def open(self) -> bool:
        self.close()
        self._closed = False
        self.status = SourceStatus()
        last_error = ""
        for backend_id in backend_candidates(self.backend, self.source):
            cap = cv2.VideoCapture(self.source, backend_id)
            if not cap.isOpened():
                cap.release()
                last_error = f"{source_label(self.source)} could not be opened"
                continue
            self.cap = cap
            self._configure()
            if self._prime():
                self.backend_name = str(backend_id)
                self.status.connected = True
                self.status.error = ""
                return True
            last_error = f"{source_label(self.source)} opened but did not produce frames"
            cap.release()
            self.cap = None
        self.status.error = last_error or f"{source_label(self.source)} could not be opened"
        self.status.connected = False
        return False

    def _configure(self) -> None:
        cap = self.cap
        if cap is None:
            return
        if isinstance(self.source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.requested_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if 1.0 <= fps <= 240.0:
            self.media_fps = fps
        elif self.is_file:
            self.media_fps = self.requested_fps or 30.0

    def _prime(self) -> bool:
        cap = self.cap
        if cap is None:
            return False
        for _ in range(max(1, self.warmup_reads)):
            ok, frame = cap.read()
            if ok and frame is not None:
                self.actual_height, self.actual_width = frame.shape[:2]
                self._primed = frame
                return True
            time.sleep(0.05)
        return False

    def _timestamp(self) -> float:
        cap = self.cap
        if cap is None:
            return 0.0
        if self.is_live:
            return time.monotonic()
        ts = -1.0
        try:
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if pos_ms > 0:
                ts = pos_ms / 1000.0
        except Exception:
            ts = -1.0
        if ts <= 0:
            ts = self.frame_index / max(1.0, self.media_fps)
        if ts <= self._last_ts:
            ts = self._last_ts + 1.0 / max(1.0, self.media_fps)
        self._last_ts = ts
        return ts

    def read(self) -> tuple[bool, object, int, float]:
        if self._primed is not None:
            frame = self._primed
            self._primed = None
            ts = self._timestamp()
            index = self.frame_index
            self.frame_index += 1
            self.actual_height, self.actual_width = frame.shape[:2]
            self.status.frames_read += 1
            return True, frame, index, ts
        cap = self.cap
        if cap is None:
            return False, None, self.frame_index, 0.0
        ok, frame = cap.read()
        if ok and frame is not None:
            index = self.frame_index
            self.frame_index += 1
            ts = self._timestamp()
            self.actual_height, self.actual_width = frame.shape[:2]
            self.status.frames_read += 1
            self.status.failed_reads = 0
            self.status.connected = True
            return True, frame, index, ts
        self.status.failed_reads += 1
        return False, None, self.frame_index, 0.0

    def read_next(self) -> Optional[tuple[object, int, float]]:
        """Blocking read with EOF and live-reconnect handling."""
        while not self._closed:
            if self.cap is None:
                if self.is_file:
                    if self.open():
                        continue
                    self.status.eof = True
                    return None
                if not self.open():
                    time.sleep(self.reconnect_interval)
                    continue
            ok, frame, index, ts = self.read()
            if ok:
                return frame, index, ts
            if self.is_file:
                if self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.frame_index = 0
                    self._last_ts = -1.0
                    continue
                self.status.eof = True
                self.status.connected = False
                return None
            # Live source: retry and reconnect.
            if self.status.failed_reads >= 10:
                self.status.connected = False
                self.status.error = "stream lost; reconnecting"
                self.status.reconnects += 1
                self.close_capture()
                if self.on_reconnect is not None:
                    try:
                        self.on_reconnect()
                    except Exception:
                        pass
                time.sleep(self.reconnect_interval)
            else:
                time.sleep(0.02)
        return None

    def close_capture(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def close(self) -> None:
        self._closed = True
        self._primed = None
        self.close_capture()
        self.status.connected = False

    @property
    def resolution(self) -> tuple[int, int]:
        return self.actual_width, self.actual_height

    @property
    def position(self) -> int:
        return int(self.frame_index)


class CameraStream:
    """Background reader that always exposes the newest live frame.

    Every captured frame is passed to ``on_frame`` (used for the evidence ring
    buffer) even when the inference pipeline is slower than the camera.
    """

    def __init__(
        self,
        source: SourceType,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        backend: str = "auto",
        loop: bool = False,
        pace_fps: Optional[float] = None,
        on_frame: Optional[Callable[[object, int, float], None]] = None,
        source_factory: Optional[Callable[[], VideoSource]] = None,
        watchdog: Optional[StreamWatchdog] = None,
        watchdog_probe_frames: int = 8,
    ) -> None:
        self.source = source
        self._factory = source_factory or (
            lambda: VideoSource(source, width, height, fps, backend, loop=loop)
        )
        self._source = self._factory()
        self.on_frame = on_frame
        self.pace_fps = pace_fps
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest: Optional[tuple[object, int, float]] = None
        self._eof = False
        self._error = ""
        self._own_reconnects = 0
        self._needs_probe = False
        self._watchdog = watchdog
        if self._watchdog is None and self._source.is_live:
            self._watchdog = StreamWatchdog()
        self._watchdog_probe_frames = max(2, int(watchdog_probe_frames))
        self._source.on_reconnect = self._mark_reconnect

    def _mark_reconnect(self) -> None:
        self._own_reconnects += 1
        self._needs_probe = True

    def start(self) -> bool:
        if not self._source.open():
            self._error = self._source.status.error
            return False
        if self._watchdog is not None:
            self._watchdog.begin_probe(self._watchdog_probe_frames)
        self._thread = threading.Thread(target=self._run, name="camera-stream", daemon=True)
        self._thread.start()
        return True

    def _watchdog_failed(self, reason: str) -> None:
        with self._lock:
            self._error = reason
        self._source.status.error = reason
        self._source.status.connected = False
        self._own_reconnects += 1
        if self._watchdog is not None:
            self._watchdog.begin_probe(self._watchdog_probe_frames)
        self._source.close_capture()
        self._stop.wait(0.2)

    def _run(self) -> None:
        next_time = time.monotonic()
        while not self._stop.is_set():
            item = self._source.read_next()
            if item is None:
                if self._source.status.eof or self._source.is_file:
                    with self._lock:
                        self._eof = True
                    return
                if self._stop.is_set():
                    return
                time.sleep(0.05)
                continue
            frame, index, ts = item
            if self._watchdog is not None:
                if self._needs_probe:
                    self._watchdog.begin_probe(self._watchdog_probe_frames)
                    self._needs_probe = False
                reason = self._watchdog.observe(frame)
                if reason:
                    self._watchdog_failed(reason)
                    continue
                if not self._watchdog.probing:
                    with self._lock:
                        self._error = ""
            with self._lock:
                self._latest = (frame, index, ts)
                self._error = self._source.status.error if not self._source.status.connected else self._error
            if self.on_frame is not None:
                try:
                    self.on_frame(frame, index, ts)
                except Exception:
                    pass
            if self.pace_fps:
                next_time = max(next_time, time.monotonic()) + 1.0 / self.pace_fps
                delay = next_time - time.monotonic()
                if delay > 0:
                    self._stop.wait(delay)
        return

    def latest(self) -> tuple[Optional[object], int, float]:
        with self._lock:
            if self._latest is None:
                return None, -1, 0.0
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self._source.close()

    # -- status ------------------------------------------------------------
    @property
    def connected(self) -> bool:
        with self._lock:
            return not self._eof and self._source.status.connected and self._error == ""

    @property
    def eof(self) -> bool:
        with self._lock:
            return self._eof

    @property
    def error(self) -> str:
        with self._lock:
            return self._error or (self._source.status.error if not self._source.status.connected else "")

    @property
    def reconnects(self) -> int:
        return self._source.status.reconnects + self._own_reconnects

    @property
    def frames_read(self) -> int:
        return self._source.status.frames_read

    @property
    def resolution(self) -> tuple[int, int]:
        return self._source.resolution


def list_cameras(
    max_index: int = 6, backend: str = "auto", skip: Iterable[int] = ()
) -> list[tuple[int, int, int, str]]:
    skipped = {int(index) for index in skip}
    probes: list[tuple[int, int, int, str]] = []
    for index in range(max_index + 1):
        if index in skipped:
            continue
        source = VideoSource(index, backend=backend, warmup_reads=1)
        if source.open():
            w, h = source.resolution
            probes.append((index, w, h, source.backend_name))
        source.close()
    return probes

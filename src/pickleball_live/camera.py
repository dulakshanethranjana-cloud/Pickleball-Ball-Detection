"""Camera / video capture with a background grabber thread.

The grabber keeps only the newest frame so the UI never displays a backlog,
and it reconnects USB cameras that are unplugged while the application runs.
"""

from __future__ import annotations

import platform
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Union

import cv2

BACKEND_NAMES = {
    getattr(cv2, "CAP_ANY", 0): "ANY",
    getattr(cv2, "CAP_DSHOW", 700): "DSHOW",
    getattr(cv2, "CAP_MSMF", 1400): "MSMF",
}


def resolve_backend(name: str) -> int:
    key = name.strip().upper()
    if key in ("", "AUTO"):
        return cv2.CAP_ANY
    attr = f"CAP_{key}"
    if hasattr(cv2, attr):
        return int(getattr(cv2, attr))
    raise ValueError(f"Unknown camera backend {name!r}")


def _backend_candidates(name: str, source: Union[int, str]) -> list[int]:
    if not isinstance(source, int):
        return [resolve_backend(name) if name.upper() != "AUTO" else cv2.CAP_ANY]
    if name.upper() != "AUTO":
        return [resolve_backend(name)]
    candidates = [cv2.CAP_ANY]
    if platform.system() == "Windows":
        # DirectShow opens much faster and is more reliable with USB cameras
        # than Media Foundation on many Windows machines.
        dshow = getattr(cv2, "CAP_DSHOW", None)
        msmf = getattr(cv2, "CAP_MSMF", None)
        candidates = [dshow, msmf, cv2.CAP_ANY]
    return [b for b in candidates if b is not None]


@dataclass
class CameraProbe:
    index: int
    width: int
    height: int
    backend: str

    def __str__(self) -> str:
        return f"camera {self.index}: {self.width}x{self.height} ({self.backend})"


class Camera:
    """Thin wrapper around ``cv2.VideoCapture`` used for opening/probing."""

    def __init__(
        self,
        source: Union[int, str],
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        backend: str = "auto",
        warmup_reads: int = 3,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.backend = backend
        self.warmup_reads = warmup_reads
        self.cap: cv2.VideoCapture | None = None
        self.actual_width = 0
        self.actual_height = 0
        self.backend_name = ""
        self.error = ""
        self._primed: object | None = None

    def open(self) -> bool:
        self.release()
        self.error = ""
        last_error = ""
        for backend_id in _backend_candidates(self.backend, self.source):
            cap = cv2.VideoCapture(self.source, backend_id)
            if not cap.isOpened():
                last_error = f"camera {self.source} could not be opened"
                cap.release()
                continue
            self.cap = cap
            self._apply_properties()
            if self._prime():
                self.backend_name = BACKEND_NAMES.get(backend_id, str(backend_id))
                return True
            last_error = (
                f"camera {self.source} opened but produced no frames "
                f"(backend {BACKEND_NAMES.get(backend_id, backend_id)})"
            )
            cap.release()
            self.cap = None
        self.error = last_error or f"camera {self.source} could not be opened"
        return False

    def _apply_properties(self) -> None:
        cap = self.cap
        if cap is None:
            return
        if isinstance(self.source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _prime(self) -> bool:
        cap = self.cap
        if cap is None:
            return False
        for _ in range(max(1, self.warmup_reads)):
            ok, frame = cap.read()
            if ok and frame is not None:
                self.actual_height, self.actual_width = frame.shape[:2]
                # Keep the warm-up frame: image files only have this one, and
                # video files should not lose their first frame either.
                self._primed = frame
                return True
            time.sleep(0.05)
        return False

    def read(self) -> tuple[bool, object]:
        if self._primed is not None:
            frame = self._primed
            self._primed = None
            return True, frame
        if self.cap is None:
            return False, None
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.actual_height, self.actual_width = frame.shape[:2]
        return ok, frame

    def set_resolution(self, width: int, height: int) -> tuple[int, int]:
        """Request a new capture size; returns the size the camera reports."""
        self.width, self.height = int(width), int(height)
        if self.cap is not None:
            self._apply_properties()
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self.actual_height, self.actual_width = frame.shape[:2]
        return self.actual_width or self.width, self.actual_height or self.height

    def release(self) -> None:
        self._primed = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @property
    def resolution(self) -> tuple[int, int]:
        return self.actual_width, self.actual_height


class FrameGrabber:
    """Continuously reads frames in a background thread.

    ``read_latest()`` never blocks: it returns the newest frame together with a
    monotonically increasing sequence number. If a USB camera disappears the
    grabber keeps retrying and reports ``connected == False`` in the meantime.

    With ``ordered=True`` local video files are queued in order and returned by
    ``read_next()`` with source timestamps, so slow consumers never skip frames.
    The flag is ignored for live cameras and network streams.
    """

    def __init__(
        self,
        source: Union[int, str],
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        backend: str = "auto",
        pace_fps: float | None = None,
        loop: bool = False,
        ordered: bool = False,
    ) -> None:
        self._camera = Camera(source, width, height, fps, backend)
        self._source = source
        self._pace_fps = pace_fps
        self._loop = loop
        self._desired = (int(width), int(height))
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame = None
        self._seq = 0
        self._timestamp = 0.0
        self._frame_times: deque[float] = deque(maxlen=120)
        self._connected = False
        self._eof = False
        self._error = ""
        self._open_error = ""
        # Local video files can be processed in order with source timestamps
        # so that slow inference never drops frames or distorts motion speed.
        # Only opt-in consumers (the live CLI) use this; everyone else keeps
        # the newest-frame semantics that the GUI relies on.
        self._ordered = (
            ordered
            and isinstance(source, str)
            and not source.lower().startswith(("rtsp://", "http://", "https://"))
        )
        self._queue: deque = deque()
        self._frame_index = 0
        self._native_fps = 0.0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> bool:
        self.stop()
        self._stop.clear()
        self._eof = False
        with self._condition:
            self._queue.clear()
            self._frame = None
            self._seq = 0
            self._frame_index = 0
        if not self._open():
            self._thread = None
            return False
        self._thread = threading.Thread(target=self._run, name="frame-grabber", daemon=True)
        self._thread.start()
        return True

    def _open(self) -> bool:
        ok = self._camera.open()
        self._connected = ok
        if ok:
            self._open_error = ""
            self._error = ""
            if self._camera.cap is not None:
                self._native_fps = float(self._camera.cap.get(cv2.CAP_PROP_FPS) or 0.0)
            with self._lock:
                self._width, self._height = self._camera.resolution
        else:
            self._open_error = self._camera.error
            self._error = self._camera.error
        return ok

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        self._camera.release()
        self._connected = False

    # -- reader thread -----------------------------------------------------
    def _run(self) -> None:
        fail_count = 0
        reconnect_interval = 2.0
        last_reconnect = 0.0
        next_frame_time = time.monotonic()
        while not self._stop.is_set():
            if self._camera.cap is None:
                now = time.monotonic()
                if now - last_reconnect >= reconnect_interval:
                    last_reconnect = now
                    if self._open():
                        fail_count = 0
                    continue
                time.sleep(0.1)
                continue

            ok, frame = self._camera.read()
            if ok and frame is not None:
                fail_count = 0
                now = time.monotonic()
                if self._ordered:
                    with self._condition:
                        while len(self._queue) >= 4 and not self._stop.is_set():
                            self._condition.wait(0.1)
                        if self._stop.is_set():
                            break
                        fps = self._native_fps if self._native_fps > 1e-6 else 30.0
                        timestamp = self._frame_index / fps
                        self._frame_index += 1
                        self._queue.append((frame, timestamp))
                        self._width, self._height = self._camera.resolution
                        self._connected = True
                        self._error = ""
                        self._condition.notify_all()
                else:
                    with self._lock:
                        self._frame = frame
                        self._seq += 1
                        self._timestamp = now
                        self._frame_times.append(now)
                        self._width, self._height = self._camera.resolution
                        self._connected = True
                        self._error = ""
                if self._pace_fps:
                    # Keep an absolute schedule: adding the period to "now"
                    # would fold the read cost into every frame and slow a
                    # 30 fps file down to ~20 fps.
                    next_frame_time += 1.0 / self._pace_fps
                    if next_frame_time < now:
                        next_frame_time = now + 1.0 / self._pace_fps
                    delay = next_frame_time - time.monotonic()
                    if delay > 0:
                        self._stop.wait(delay)
                continue

            fail_count += 1
            if self._stop.is_set():
                break
            if isinstance(self._source, str):
                if self._loop and self._camera.cap is not None:
                    self._camera.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    fail_count = 0
                    next_frame_time = time.monotonic()
                    continue
                with self._condition:
                    self._eof = True
                    self._connected = False
                    self._condition.notify_all()
                break
            if fail_count >= 10:
                with self._lock:
                    self._connected = False
                    self._error = "Camera stream lost; reconnecting..."
                self._camera.release()
                fail_count = 0
            time.sleep(0.02)

    # -- accessors ---------------------------------------------------------
    def read_latest(self) -> tuple[object | None, int, float]:
        with self._lock:
            if self._frame is None:
                return None, self._seq, 0.0
            return self._frame, self._seq, self._timestamp

    def read_next(self, timeout: float = 0.1) -> tuple[object | None, int, float]:
        """Return the next queued frame in order (local file sources only)."""
        with self._condition:
            if not self._queue and not self._eof and not self._stop.is_set():
                self._condition.wait(timeout)
            if not self._queue:
                return None, self._seq, 0.0
            frame, timestamp = self._queue.popleft()
            self._seq += 1
            self._frame = frame
            self._timestamp = timestamp
            self._frame_times.append(time.monotonic())
            self._condition.notify_all()
            return frame, self._seq, timestamp

    @property
    def ordered(self) -> bool:
        return self._ordered

    @property
    def pending_frames(self) -> int:
        with self._lock:
            return len(self._queue)

    def set_resolution(self, width: int, height: int) -> tuple[int, int]:
        previous = self._desired
        self._desired = (int(width), int(height))
        self._camera.width, self._camera.height = self._desired
        # Restart capture so the driver renegotiates the stream format.
        running = self._thread is not None and self._thread.is_alive()
        if running:
            self.stop()
            if not self.start():
                # The driver refused the new format; restore the previous one.
                self._desired = previous
                self._camera.width, self._camera.height = previous
                self.start()
        with self._lock:
            self._width, self._height = self._camera.resolution
        return self.resolution

    def snapshot_sequence(self) -> int:
        with self._lock:
            return self._seq

    @property
    def resolution(self) -> tuple[int, int]:
        with self._lock:
            return (getattr(self, "_width", self._desired[0]), getattr(self, "_height", self._desired[1]))

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def eof(self) -> bool:
        with self._lock:
            return self._eof

    @property
    def latest_timestamp(self) -> float:
        with self._lock:
            return float(self._timestamp)

    @property
    def error(self) -> str:
        with self._lock:
            return self._error or self._open_error

    @property
    def is_file_source(self) -> bool:
        return isinstance(self._source, str)

    @property
    def capture_fps(self) -> float:
        with self._lock:
            times = list(self._frame_times)
        if len(times) < 2:
            return 0.0
        cutoff = times[-1] - 1.0
        recent = [t for t in times if t >= cutoff]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return (len(recent) - 1) / span if span > 0 else 0.0


def list_cameras(max_index: int = 6, backend: str = "auto") -> list[CameraProbe]:
    """Probe camera indices and return the ones that deliver frames."""
    probes: list[CameraProbe] = []
    for index in range(max_index + 1):
        camera = Camera(index, backend=backend)
        if camera.open():
            probes.append(
                CameraProbe(
                    index=index,
                    width=camera.resolution[0],
                    height=camera.resolution[1],
                    backend=camera.backend_name,
                )
            )
        camera.release()
    return probes

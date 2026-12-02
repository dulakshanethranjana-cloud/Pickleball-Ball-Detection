"""Bounded, thread-safe ring buffer of JPEG frames for bounce evidence."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class RecordedFrame:
    timestamp: float
    index: int
    frame: np.ndarray
    scale: float  # stored_pixels / original_pixels

    @property
    def shape(self) -> tuple[int, int]:
        return self.frame.shape[1], self.frame.shape[0]


class FrameRecorder:
    """Keeps the last ``max_frames`` frames compressed as JPEG.

    At 1280x720 and quality 80 a frame is roughly 60-120 kB, so an 8-second
    buffer costs tens of megabytes instead of gigabytes for raw frames.
    """

    def __init__(
        self,
        max_frames: int = 240,
        jpeg_quality: int = 80,
        max_width: int = 0,
    ) -> None:
        self.max_frames = int(max(1, max_frames))
        self.jpeg_quality = int(max(30, min(95, jpeg_quality)))
        self.max_width = int(max_width)
        self._buffer: deque[tuple[float, int, bytes, float]] = deque(maxlen=self.max_frames)
        self._lock = threading.Lock()
        self.total_added = 0
        self.encode_failures = 0

    def add(self, frame: np.ndarray, index: int, timestamp: float) -> bool:
        if frame is None or frame.size == 0:
            return False
        original_w = frame.shape[1]
        scale = 1.0
        to_encode = frame
        if self.max_width and original_w > self.max_width:
            scale = self.max_width / float(original_w)
            new_h = max(2, int(round(frame.shape[0] * scale)))
            to_encode = cv2.resize(frame, (self.max_width, new_h), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(
            ".jpg", to_encode, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        )
        if not ok:
            self.encode_failures += 1
            return False
        with self._lock:
            self._buffer.append((float(timestamp), int(index), encoded.tobytes(), float(scale)))
            self.total_added += 1
        return True

    def frames_between(self, t0: float, t1: float) -> list[RecordedFrame]:
        with self._lock:
            raw = [item for item in self._buffer if t0 <= item[0] <= t1]
        frames: list[RecordedFrame] = []
        for ts, idx, data, scale in raw:
            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            frames.append(RecordedFrame(ts, idx, frame, scale))
        frames.sort(key=lambda f: f.timestamp)
        return frames

    def nearest(self, timestamp: float, tolerance: float = 0.25) -> Optional[RecordedFrame]:
        with self._lock:
            if not self._buffer:
                return None
            best = min(self._buffer, key=lambda item: abs(item[0] - timestamp))
        if abs(best[0] - timestamp) > tolerance:
            return None
        frame = cv2.imdecode(np.frombuffer(best[2], dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        return RecordedFrame(best[0], best[1], frame, best[3])

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def span_s(self) -> float:
        with self._lock:
            if len(self._buffer) < 2:
                return 0.0
            return self._buffer[-1][0] - self._buffer[0][0]

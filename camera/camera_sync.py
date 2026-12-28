"""Timestamp-based frame pairing for two camera streams.

Adapted from the timestamp pairing approach already used in the user's earlier
projects (`Pickleball-AI-GitHub/src/pickleball_ai/camera/frame_synchronizer.py`,
`Ball_Detection/common/camera_manager/sync.py`). Frames from each camera are
pushed with the timestamp at which they were received; frames of both cameras
are paired when their timestamps differ by at most `tolerance_s` (nearest
timestamp pairing, FIFO within tolerance). Unpaired frames are counted as
dropped for that camera.

Limits (documented honestly): USB webcams and GoPro USB Webcam mode expose no
hardware trigger/frame counter to OpenCV, so timestamps are host receive times.
A moving ball (up to ~30 m/s) can move ~30 cm in 10 ms, so software sync limits
3D accuracy to roughly the timestamp jitter of the two USB streams. Hardware
sync is not available through this interface.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass
class FramePair:
    t: float
    frame1: Any
    frame2: Any
    dt_s: float = 0.0
    index: int = 0
    cam1_stamp: float | None = None
    cam2_stamp: float | None = None


class FrameSynchronizer:
    def __init__(self, tolerance_s: float = 0.05, buffer_size: int = 300) -> None:
        self.tolerance_s = float(tolerance_s)
        self._buf: dict[str, deque[tuple[float, Any]]] = {
            "camera1": deque(maxlen=int(buffer_size)),
            "camera2": deque(maxlen=int(buffer_size)),
        }
        self.unmatched = {"camera1": 0, "camera2": 0}
        self.paired = 0
        self.max_delta_s = 0.0
        self._delta_sum = 0.0
        self._delta_n = 0

    def reset(self) -> None:
        for b in self._buf.values():
            b.clear()
        self.unmatched = {"camera1": 0, "camera2": 0}
        self.paired = 0
        self.max_delta_s = 0.0
        self._delta_sum = 0.0
        self._delta_n = 0

    def push(self, camera_id: str, timestamp: float, item: Any) -> list[tuple[float, Any, float, Any, float]]:
        """Add a frame and return all pairs (ts1, item1, ts2, item2, delta_s) now complete."""
        if camera_id not in self._buf:
            raise KeyError(f"unknown camera id {camera_id!r}")
        self._buf[camera_id].append((float(timestamp), item))
        return self.poll()

    def poll(self) -> list[tuple[float, Any, float, Any, float]]:
        left, right = self._buf["camera1"], self._buf["camera2"]
        pairs = []
        while left and right:
            dt = right[0][0] - left[0][0]
            if abs(dt) <= self.tolerance_s:
                ts1, item1 = left.popleft()
                ts2, item2 = right.popleft()
                pairs.append((ts1, item1, ts2, item2, abs(dt)))
                self.paired += 1
                self.max_delta_s = max(self.max_delta_s, abs(dt))
                self._delta_sum += abs(dt)
                self._delta_n += 1
            elif dt > 0:
                left.popleft()
                self.unmatched["camera1"] += 1
            else:
                right.popleft()
                self.unmatched["camera2"] += 1
        return pairs

    @property
    def pending(self) -> dict[str, int]:
        return {cid: len(b) for cid, b in self._buf.items()}

    @property
    def mean_delta_s(self) -> float:
        return (self._delta_sum / self._delta_n) if self._delta_n else 0.0

    def stats(self) -> dict[str, Any]:
        total = self.paired + self.unmatched["camera1"] + self.unmatched["camera2"]
        return {
            "tolerance_ms": round(self.tolerance_s * 1000.0, 2),
            "paired": self.paired,
            "unmatched_camera1": self.unmatched["camera1"],
            "unmatched_camera2": self.unmatched["camera2"],
            "max_delta_ms": round(self.max_delta_s * 1000.0, 2),
            "mean_delta_ms": round(self.mean_delta_s * 1000.0, 2),
            "sync_ok_ratio": round(self.paired / total, 4) if total else 1.0,
            "pending": self.pending,
        }

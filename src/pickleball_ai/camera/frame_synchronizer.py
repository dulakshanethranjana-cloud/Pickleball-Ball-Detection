"""Timestamp-based pairing of frames from two cameras."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

CAMERA_IDS = ("camera1", "camera2")


@dataclass
class FramePair:
    camera1: tuple[float, Any]
    camera2: tuple[float, Any]

    @property
    def timestamp(self) -> float:
        return 0.5 * (self.camera1[0] + self.camera2[0])

    @property
    def delta_s(self) -> float:
        return abs(self.camera1[0] - self.camera2[0])


class FrameSynchronizer:
    """Nearest-timestamp pairing with explicit handling of dropped frames."""

    def __init__(self, tolerance_s: float = 0.05) -> None:
        self.tolerance_s = float(tolerance_s)
        self._buffers: dict[str, deque[tuple[float, Any]]] = {
            cid: deque(maxlen=300) for cid in CAMERA_IDS
        }
        self.dropped = {cid: 0 for cid in CAMERA_IDS}
        self.paired = 0
        self.max_delta_s = 0.0

    def reset(self) -> None:
        for buffer in self._buffers.values():
            buffer.clear()
        self.dropped = {cid: 0 for cid in CAMERA_IDS}
        self.paired = 0
        self.max_delta_s = 0.0

    def push(self, camera_id: str, timestamp: float, item: Any) -> list[FramePair]:
        if camera_id not in self._buffers:
            raise KeyError(f"unknown camera id {camera_id!r}")
        self._buffers[camera_id].append((float(timestamp), item))
        return self.poll()

    def poll(self) -> list[FramePair]:
        left = self._buffers[CAMERA_IDS[0]]
        right = self._buffers[CAMERA_IDS[1]]
        pairs: list[FramePair] = []
        while left and right:
            dt = right[0][0] - left[0][0]
            if abs(dt) <= self.tolerance_s:
                frame1 = left.popleft()
                frame2 = right.popleft()
                pairs.append(FramePair(frame1, frame2))
                self.paired += 1
                self.max_delta_s = max(self.max_delta_s, abs(dt))
            elif dt > 0:
                # camera1 frame has no recent counterpart.
                left.popleft()
                self.dropped[CAMERA_IDS[0]] += 1
            else:
                right.popleft()
                self.dropped[CAMERA_IDS[1]] += 1
        return pairs

    @property
    def pending(self) -> dict[str, int]:
        return {cid: len(buf) for cid, buf in self._buffers.items()}

    def drop_oldest(self, camera_id: str) -> Optional[tuple[float, Any]]:
        buffer = self._buffers.get(camera_id)
        if buffer:
            return buffer.popleft()
        return None

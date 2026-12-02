"""Manage the two capture sources used by the dual-camera processor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Union

from .video_capture import (
    CameraStream,
    SourceType,
    VideoSource,
    source_is_live,
    source_label,
)


@dataclass
class CameraSpec:
    camera_id: str
    source: SourceType
    width: int = 1280
    height: int = 720
    fps: int = 30
    backend: str = "auto"
    loop: bool = False
    time_offset_s: float = 0.0

    @property
    def is_live(self) -> bool:
        return source_is_live(self.source)

    @property
    def label(self) -> str:
        return source_label(self.source)


class CameraManager:
    """Owns capture streams and exposes their status.

    In ``threaded`` mode live sources are read by background threads.  In
    synchronous mode the processor opens :class:`VideoSource` objects directly
    to process every frame deterministically (best for files/evaluation).
    """

    def __init__(
        self,
        specs: list[CameraSpec],
        threaded: bool = True,
        on_frame: Optional[dict[str, Callable[[object, int, float], None]]] = None,
        pace_fps: Optional[float] = None,
    ) -> None:
        if len(specs) != 2:
            raise ValueError("CameraManager expects exactly two cameras")
        self.specs = list(specs)
        self.threaded = bool(threaded)
        self.on_frame = on_frame or {}
        self.pace_fps = pace_fps
        self.streams: dict[str, CameraStream] = {}
        self.sources: dict[str, VideoSource] = {}
        self._started = False

    @property
    def camera_ids(self) -> list[str]:
        return [spec.camera_id for spec in self.specs]

    def start(self) -> dict[str, bool]:
        """Start threaded streams (live mode).  Returns per-camera success."""
        result: dict[str, bool] = {}
        for spec in self.specs:
            callback = self.on_frame.get(spec.camera_id)
            stream = CameraStream(
                spec.source,
                spec.width,
                spec.height,
                spec.fps,
                spec.backend,
                loop=spec.loop,
                pace_fps=self.pace_fps if not spec.is_live else None,
                on_frame=callback,
            )
            opened = stream.start()
            self.streams[spec.camera_id] = stream
            result[spec.camera_id] = bool(opened)
        self._started = True
        return result

    def open_synchronous(self) -> dict[str, bool]:
        result: dict[str, bool] = {}
        for spec in self.specs:
            source = VideoSource(
                spec.source,
                spec.width,
                spec.height,
                spec.fps,
                spec.backend,
                loop=spec.loop,
            )
            result[spec.camera_id] = bool(source.open())
            self.sources[spec.camera_id] = source
        return result

    def stop(self) -> None:
        for stream in self.streams.values():
            stream.stop()
        self.streams.clear()
        for source in self.sources.values():
            source.close()
        self.sources.clear()
        self._started = False

    def status(self) -> dict[str, dict]:
        status: dict[str, dict] = {}
        for spec in self.specs:
            if spec.camera_id in self.streams:
                stream = self.streams[spec.camera_id]
                status[spec.camera_id] = {
                    "source": spec.label,
                    "connected": stream.connected,
                    "eof": stream.eof,
                    "frames_read": stream.frames_read,
                    "reconnects": stream.reconnects,
                    "resolution": stream.resolution,
                    "error": stream.error,
                }
            elif spec.camera_id in self.sources:
                source = self.sources[spec.camera_id]
                status[spec.camera_id] = {
                    "source": spec.label,
                    "connected": source.status.connected,
                    "eof": source.status.eof,
                    "frames_read": source.status.frames_read,
                    "reconnects": source.status.reconnects,
                    "resolution": source.resolution,
                    "error": source.status.error,
                }
            else:
                status[spec.camera_id] = {"source": spec.label, "connected": False, "error": "not started"}
        return status

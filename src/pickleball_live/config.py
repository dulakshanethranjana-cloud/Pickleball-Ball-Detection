"""Application configuration and shared constants."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence, Union

# Presets offered by the "Change Resolution" control. Cameras clamp these to
# whatever they actually support; the UI always reports the real capture size.
RESOLUTION_PRESETS: tuple[tuple[int, int], ...] = (
    (320, 240),
    (640, 480),
    (854, 480),
    (1280, 720),
    (1920, 1080),
)

CONF_MIN = 0.05
CONF_MAX = 0.95
CONF_STEP = 0.05

DEFAULT_CONF = 0.35
DEFAULT_IMGSZ = 512


def parse_resolution(value: Union[str, Sequence[int]]) -> tuple[int, int]:
    """Parse ``"1280x720"`` (or a ``(w, h)`` sequence) into ``(w, h)``."""
    if isinstance(value, str):
        text = value.lower().replace(" ", "")
        sep = "x" if "x" in text else ","
        parts = text.split(sep)
        if len(parts) != 2:
            raise ValueError(f"Invalid resolution {value!r}; expected WIDTHxHEIGHT")
        width, height = (int(p) for p in parts)
    else:
        width, height = (int(v) for v in value)
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid resolution {value!r}; values must be positive")
    return width, height


@dataclass(frozen=True)
class AppConfig:
    model_path: Path
    source: Union[int, str] = 0
    width: int = 1280
    height: int = 720
    camera_fps: int = 30
    conf: float = DEFAULT_CONF
    iou: float = 0.45
    imgsz: int = DEFAULT_IMGSZ
    device: str = "auto"
    backend: str = "auto"
    max_frames: int = 0
    headless: bool = False
    out_video: Path | None = None
    window_title: str = "Pickleball Live Detection"
    max_camera_index: int = 6
    loop_source: bool = False
    record_fps: float = 30.0
    auto_start: bool = True

    def with_updates(self, **kwargs: object) -> "AppConfig":
        return replace(self, **kwargs)

    @property
    def is_camera(self) -> bool:
        return isinstance(self.source, int)

    def resolution_presets(self) -> tuple[tuple[int, int], ...]:
        seen: list[tuple[int, int]] = [(self.width, self.height)]
        for preset in RESOLUTION_PRESETS:
            if preset not in seen:
                seen.append(preset)
        return tuple(seen)


def clamp_conf(value: float) -> float:
    return max(CONF_MIN, min(CONF_MAX, round(value, 2)))

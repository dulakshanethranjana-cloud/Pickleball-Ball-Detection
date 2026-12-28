"""Live OpenCV window wrapper with safe headless fallback."""
from __future__ import annotations

import cv2
import numpy as np

from visualization.trajectory_display import put_text


class LiveDisplay:
    def __init__(self, window_name: str = "Pickleball AI - Live Dashboard", enabled: bool = True) -> None:
        self.window_name = window_name
        self.enabled = bool(enabled)
        self._created = False
        self._failed_reason = ""

    def _ensure(self) -> bool:
        if not self.enabled:
            return False
        if self._created:
            return True
        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            try:
                cv2.resizeWindow(self.window_name, 1600, 900)
            except cv2.error:
                pass
            self._created = True
            return True
        except cv2.error as exc:
            self._failed_reason = f"OpenCV highgui unavailable: {exc}"
            self.enabled = False
            return False

    def show(self, frame: np.ndarray) -> int:
        """Display a frame; returns the pressed key code (or -1).  Press q/ESC to stop."""
        if not self._ensure():
            return -1
        try:
            cv2.imshow(self.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return ord("q")
            return key
        except cv2.error as exc:
            self._failed_reason = f"display failed: {exc}"
            self.enabled = False
            return -1

    def close(self) -> None:
        if self._created:
            try:
                cv2.destroyWindow(self.window_name)
                cv2.waitKey(1)
            except cv2.error:
                pass
            self._created = False

    @property
    def failed_reason(self) -> str:
        return self._failed_reason


def save_frame(image: np.ndarray, path) -> str:
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise IOError(f"could not write image to {path}")
    return str(path)


__all__ = ["LiveDisplay", "save_frame", "put_text"]

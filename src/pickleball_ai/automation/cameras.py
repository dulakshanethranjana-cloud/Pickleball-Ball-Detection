"""Automatic camera discovery and validation for the two-camera referee."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from ..camera.video_capture import backend_candidates, list_cameras

ProbeResult = Sequence[tuple[int, int, int, str]]


@dataclass(frozen=True)
class CameraDevice:
    index: int
    width: int
    height: int
    backend: str
    # Real UVC hardware exposes brightness/exposure/gain; the iVCam virtual
    # driver reports -1 (unsupported).  None means "not measured".
    controls: Optional[bool] = None

    @property
    def area(self) -> int:
        return int(self.width) * int(self.height)

    def describe(self) -> str:
        return f"camera {self.index} {self.width}x{self.height} backend={self.backend}"


_CONTROL_PROPS = (
    cv2.CAP_PROP_BRIGHTNESS,
    cv2.CAP_PROP_EXPOSURE,
    cv2.CAP_PROP_GAIN,
)


def supports_camera_controls(index: int, backend: str = "auto") -> Optional[bool]:
    """Report whether an index exposes standard UVC camera controls.

    Measured, not assumed: a virtual camera such as e2eSoft iVCam answers -1
    for every control, while physical webcams answer a real value.  ``None``
    when the index cannot be opened at all.
    """
    cap = None
    try:
        for backend_id in backend_candidates(backend, index):
            candidate = cv2.VideoCapture(index, backend_id)
            if candidate.isOpened():
                cap = candidate
                break
            candidate.release()
        if cap is None:
            return None
        values = [float(cap.get(prop)) for prop in _CONTROL_PROPS]
    finally:
        if cap is not None:
            cap.release()
    return any(value >= 0.0 for value in values)


def annotate_controls(
    devices: Sequence[CameraDevice],
    probe: Callable[[int], Optional[bool]] = supports_camera_controls,
) -> list[CameraDevice]:
    """Attach the measured control support to every probed device."""
    annotated: list[CameraDevice] = []
    for device in devices:
        controls = probe(device.index)
        annotated.append(
            device if controls is None else replace(device, controls=bool(controls))
        )
    return annotated


def probe_devices(probe: Callable[[], ProbeResult] = list_cameras) -> list[CameraDevice]:
    """Probe capture devices and keep one entry per device index."""
    best: dict[int, CameraDevice] = {}
    for index, width, height, backend in probe():
        device = CameraDevice(int(index), int(width), int(height), str(backend))
        current = best.get(device.index)
        if current is None or device.area > current.area:
            best[device.index] = device
    return sorted(best.values(), key=lambda item: item.index)



def select_pair(
    devices: Sequence[CameraDevice],
    preferred: tuple[Optional[int], Optional[int]] = (None, None),
) -> Optional[tuple[CameraDevice, CameraDevice]]:
    """Pick two distinct devices, highest resolution first.

    Two references to the same index are never returned: that is the one
    duplication the probe can prove.  Identical *content* is checked later on
    live frames (``frames_look_identical``) because OpenCV cannot report a
    stable physical device identity.
    """
    by_index = {device.index: device for device in devices}
    want_a, want_b = preferred
    if want_a is not None or want_b is not None:
        if want_a is None or want_b is None or want_a == want_b:
            return None
        a, b = by_index.get(int(want_a)), by_index.get(int(want_b))
        if a is None or b is None:
            return None
        return a, b
    ranked = sorted(devices, key=lambda device: (-device.area, device.index))
    if len(ranked) < 2:
        return None
    return ranked[0], ranked[1]


def wait_for_pair(
    probe: Callable[[], ProbeResult] = list_cameras,
    timeout_s: float = 0.0,
    poll_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    log: Optional[Callable[[str], None]] = print,
    clock: Callable[[], float] = time.monotonic,
) -> Optional[tuple[CameraDevice, CameraDevice]]:
    """Block until two distinct cameras respond.

    Never crashes and never fabricates a second camera; a timeout (when given)
    returns ``None`` and lets the caller report the blocker.
    """
    started = clock()
    last_message = -1.0
    while True:
        devices = probe_devices(probe)
        pair = select_pair(devices)
        if pair is not None:
            return pair
        now = clock()
        if log is not None and now - last_message >= 1.0:
            found = ", ".join(device.describe() for device in devices) or "none"
            log(f"WAITING FOR TWO CAMERAS - detected {len(devices)} ({found})")
            last_message = now
        if timeout_s and now - started >= timeout_s:
            return None
        sleep(max(0.05, poll_s))


def frames_look_identical(
    frame_a: np.ndarray, frame_b: np.ndarray, threshold: float = 0.97
) -> bool:
    """Detect two capture references that observe the same physical view.

    A normalised grayscale correlation on a downscaled image is cheap and
    robust to encoding noise.  Two physical cameras pointed at a scene produce
    different noise and framing, so the correlation stays well below 1.
    """
    if frame_a is None or frame_b is None or frame_a.size == 0 or frame_b.size == 0:
        return False
    small_a = cv2.resize(cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY), (64, 48))
    small_b = cv2.resize(cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY), (64, 48))
    a = small_a.astype(np.float64).ravel()
    b = small_b.astype(np.float64).ravel()
    if a.std() < 1e-6 or b.std() < 1e-6:
        return True
    corr = float(np.corrcoef(a, b)[0, 1])
    return bool(np.isfinite(corr) and corr >= threshold)

"""Automatic camera discovery for USB webcams / GoPro USB Webcam mode.

How GoPro cameras surface on Windows
------------------------------------
A GoPro (Hero 9 and later) connected over USB does NOT automatically give a
video stream. It must be put into **USB Webcam mode** (GoPro Quik / Open GoPro
"Webcam" mode); in that mode Windows sees it as a standard UVC device usually
named "GoPro Webcam", which OpenCV can open through DirectShow like any webcam.
Alternatives are an HDMI capture dongle fed by the GoPro's micro-HDMI output.
Camera *control* (start/stop recording) needs the optional `open_gopro` SDK,
which is not required for streaming and is not installed here. WiFi Webcam
(WiFP) needs the third-party `gopro-wifi` package. Neither path is verified on
physical GoPro hardware in this build; they are reported as unavailable unless
their prerequisites exist.
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, asdict
from typing import Any, Iterable

import cv2
import numpy as np

GOPRO_TOKENS = ("gopro", "hero")
VIRTUAL_TOKENS = ("ivcam", "virtual", "obs", "manycam", "droidcam", "xsplit")
BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}


class CameraUnavailableError(RuntimeError):
    pass


@dataclass
class CameraDevice:
    index: int
    backend: str
    name: str | None
    kind: str  # "gopro" | "virtual" | "builtin_or_unknown"
    width: int
    height: int
    fps: float
    usable: bool
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def go_pro_transport_status() -> dict[str, Any]:
    """Report which GoPro transports are available on this host (no side effects)."""
    return {
        "usb_webcam_uvc_via_opencv": True,
        "open_gopro_sdk_installed": importlib.util.find_spec("open_gopro") is not None,
        "gopro_wifi_package_installed": importlib.util.find_spec("gopro_wifi") is not None
        or bool(shutil.which("gopro-wifi") or shutil.which("gopro_wifi")),
        "verified_on_physical_gopro": False,
        "note": ("USB Webcam mode presents the GoPro as a UVC device to DirectShow. "
                 "SDK control and WiFi Webcam are optional and untested here."),
    }


def system_camera_names(timeout_s: float = 10.0) -> list[str]:
    """Best-effort list of camera device friendly names from Windows PnP."""
    ps = shutil.which("powershell") or shutil.which("powershell.exe")
    if not ps:
        return []
    cmd = [ps, "-NoProfile", "-Command",
           "Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPClass -eq 'Camera' -or $_.PNPClass -eq 'Image' } "
           "| Select-Object -ExpandProperty Name"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except Exception:
        return []
    names = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    seen, uniq = set(), []
    for n in names:
        if n.lower() not in seen:
            seen.add(n.lower())
            uniq.append(n)
    return uniq


def classify_name(name: str | None) -> str:
    if not name:
        return "builtin_or_unknown"
    low = name.lower()
    if any(t in low for t in GOPRO_TOKENS):
        return "gopro"
    if any(t in low for t in VIRTUAL_TOKENS):
        return "virtual"
    return "builtin_or_unknown"


def _probe_index(index: int, backend_name: str, warmup_reads: int = 3) -> CameraDevice:
    api = BACKENDS.get(backend_name, cv2.CAP_DSHOW)
    dev = CameraDevice(index=index, backend=backend_name, name=None, kind="builtin_or_unknown",
                       width=0, height=0, fps=0.0, usable=False)
    cap = None
    try:
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            dev.error = "could not open device"
            return dev
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        frame = None
        for _ in range(warmup_reads):
            ok, f = cap.read()
            if ok and f is not None and f.size:
                frame = f
                break
            time.sleep(0.05)
        if frame is None:
            dev.error = "device opened but returned no frame"
            return dev
        dev.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame.shape[1])
        dev.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame.shape[0])
        dev.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        dev.usable = True
        return dev
    except Exception as exc:  # pragma: no cover - hardware dependent
        dev.error = f"{type(exc).__name__}: {exc}"
        return dev
    finally:
        if cap is not None:
            cap.release()


def probe_cameras(max_index: int = 8, backend: str = "dshow", indexes: Iterable[int] | None = None,
                  names_hint: list[str] | None = None) -> list[CameraDevice]:
    """Probe DirectShow indexes 0..max_index-1 by opening them briefly."""
    names_hint = names_hint if names_hint is not None else system_camera_names()
    devices: list[CameraDevice] = []
    for idx in (indexes if indexes is not None else range(max_index)):
        dev = _probe_index(idx, backend)
        if dev.usable or "no frame" in dev.error:
            devices.append(dev)
        elif idx == 0:
            devices.append(dev)  # keep at least the first failure for diagnostics
    usable = [d for d in devices if d.usable]
    # DirectShow index order is not exposed by OpenCV; attach PnP names as follows:
    # if the number of usable devices equals the number of PnP camera names, map in order,
    # otherwise mark names as unknown except unambiguous single-GoPro case.
    if names_hint:
        if len(names_hint) == len(usable):
            for dev, name in zip(usable, names_hint):
                dev.name = name
                dev.kind = classify_name(name)
        elif len(names_hint) == 1 and len(usable) >= 1:
            usable[0].name = names_hint[0]
            usable[0].kind = classify_name(names_hint[0])
    return devices


def select_two_cameras(devices: list[CameraDevice], prefer_tokens: Iterable[str] = ("gopro",)) -> tuple[CameraDevice, CameraDevice]:
    """Pick two usable cameras automatically: preferred (GoPro) devices first."""
    usable = [d for d in devices if d.usable]
    if len(usable) < 2:
        detail = "; ".join(
            f"index {d.index} [{d.backend}] name={d.name or 'unknown'} usable={d.usable}"
            + (f" ({d.error})" if d.error else "") for d in devices
        ) or "none probed"
        raise CameraUnavailableError(
            f"Two working cameras are required but only {len(usable)} usable device(s) were found. "
            f"Detected: {detail}. "
            "If you use GoPro cameras: connect each camera by USB, enable USB Webcam mode "
            "(GoPro Quik / Open GoPro), and make sure no other application is using them. "
            "An HDMI capture dongle fed from the GoPro also works. "
            "For a recorded-video test set cameras.mode: files in the config."
        )
    tokens = tuple(t.lower() for t in prefer_tokens)
    preferred = [d for d in usable if any(t in (d.name or "").lower() or d.kind == "gopro" and t == "gopro" for t in tokens)]
    others = [d for d in usable if d not in preferred]
    ordered = preferred + others
    return ordered[0], ordered[1]


def best_effort_name_match(devices: list[CameraDevice]) -> list[CameraDevice]:
    """Return devices ordered with GoPro first (in place friendly)."""
    return sorted(devices, key=lambda d: (0 if d.kind == "gopro" else 1, d.index))

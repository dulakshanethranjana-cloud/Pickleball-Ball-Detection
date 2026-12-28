"""Automatic external-camera discovery and selection rules.

Selection rules (strict — the laptop's built-in webcam is NEVER used or considered)
-----------------------------------------------------------------------------------
* Scenario A — two GoPro cameras available:  Camera 1 = GoPro 1, Camera 2 = GoPro 2.
* Scenario B — one GoPro available:          Camera 1 = GoPro,  Camera 2 = external phone.
* Scenario C — no GoPro available:           Camera 1 = phone 1, Camera 2 = phone 2.

Only ``gopro`` and ``phone`` devices are eligible. A phone camera is either a
direct network stream (IP Webcam ``http://<ip>:8080/video``, DroidCam
``http://<ip>:4747/video``) or a phone virtual-camera DirectShow device exposed
by the DroidCam/Iriun Windows client (``DroidCam Source``, ``Iriun Webcam``).
Built-in webcams (Integrated Camera, HD Webcam, EasyCamera, HP TrueVision, ...),
generic USB webcams and capture cards are never selected.

How GoPro cameras surface on Windows
------------------------------------
A GoPro (Hero 9 and later) connected over USB does NOT automatically give a
video stream. It must be put into **USB Webcam mode** (GoPro Quik / Open GoPro
"Webcam" mode); in that mode Windows sees it as a standard UVC device usually
named "GoPro Webcam", which OpenCV can open through DirectShow like any webcam.
An HDMI capture dongle fed from the GoPro's micro-HDMI output also works if its
device name contains "GoPro"/"Hero" (otherwise use cameras.mode: explicit).
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, asdict, field
from typing import Any, Iterable

import cv2
import numpy as np

GOPRO_TOKENS = ("gopro", "hero")
# Phone-camera apps / virtual-camera drivers (DroidCam, Iriun, iVCam, EpocCam,
# Camo). These are external phone cameras, NOT laptop webcams.
PHONE_TOKENS = ("droidcam", "iriun", "ivcam", "epoccam", "epoc cam", "camo",
                "phone", "android", "iphone", "smartphone", "ip webcam", "ipwebcam",
                "mobile webcam", "phone camera", "droidcam source")
# Built-in laptop webcams are NEVER eligible. These tokens are used both for
# diagnostics and to refuse built-in devices even in explicit mode.
BUILTIN_TOKENS = ("integrated", "built-in", "builtin", "internal camera", "internal webcam",
                  "laptop", "easycamera", "bisoncam", "usb2.0 hd uvc", "usb2.0 camera",
                  "hd uvc webcam", "truevision", "facetime", "ir camera", "chicony",
                  "azurewave", "sunplus", "sonix", "realtek", "hd webcam", "hd camera",
                  "front camera", "rear camera", "user-facing")
VIRTUAL_TOKENS = ("ivcam", "obs", "manycam", "xsplit")
BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY,
            "ffmpeg": cv2.CAP_FFMPEG} if hasattr(cv2, "CAP_FFMPEG") else {
    "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
ELIGIBLE_KINDS = ("gopro", "phone")
SCENARIO_LABELS = {
    "gopro_gopro": "Scenario A - Two GoPro cameras",
    "gopro_phone": "Scenario B - GoPro + External Phone Camera",
    "phone_phone": "Scenario C - Two External Phone Cameras",
}


class CameraUnavailableError(RuntimeError):
    pass


@dataclass
class CameraDevice:
    index: int
    backend: str
    name: str | None
    kind: str  # "gopro" | "phone" | "builtin" | "other" | "unknown"
    width: int
    height: int
    fps: float
    usable: bool
    error: str = ""
    url: str | None = None
    app: str = ""
    transport: str = "usb"  # "usb" | "network"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["connection"] = self.connection_label
        d["source"] = self.source_value
        return d

    @property
    def source_value(self) -> Any:
        return self.url if self.url else self.index

    @property
    def connection_label(self) -> str:
        if self.url:
            return f"Wi-Fi/LAN HTTP stream ({self.app or 'phone'})"
        if self.kind == "gopro":
            return "USB (GoPro Webcam mode / capture input)"
        if self.kind == "phone":
            return "USB (phone virtual camera)"
        if self.kind == "builtin":
            return "laptop built-in (FORBIDDEN)"
        return "USB"

    @property
    def is_builtin(self) -> bool:
        return self.kind == "builtin"


@dataclass
class CameraSelection:
    scenario: str
    label: str
    camera1: CameraDevice
    camera2: CameraDevice
    ignored: list[dict[str, Any]] = field(default_factory=list)

    def role_record(self, cam_id: str, dev: CameraDevice) -> dict[str, Any]:
        return {
            "role": "Camera 1" if cam_id == "camera1" else "Camera 2",
            "cam_id": cam_id,
            "index": dev.index,
            "source": dev.source_value,
            "url": dev.url,
            "name": dev.name or f"{dev.kind} camera",
            "kind": dev.kind,
            "app": dev.app,
            "transport": dev.transport,
            "connection": dev.connection_label,
            "resolution": [dev.width, dev.height],
            "fps": dev.fps,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "label": self.label,
            "camera1": self.role_record("camera1", self.camera1),
            "camera2": self.role_record("camera2", self.camera2),
            "ignored": list(self.ignored),
            "laptop_webcam_excluded": True,
        }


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
    """Best-effort unordered list of camera device friendly names from Windows PnP."""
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


def directshow_device_names() -> list[str]:
    """Ordered DirectShow input-device names via optional pygrabber (Windows).

    The DirectShow enumeration order matches OpenCV's DSHOW indexes, so this is
    the most reliable way to map index -> friendly name (and therefore to know
    which index is a built-in webcam, a GoPro or a phone virtual camera).
    Returns [] when pygrabber/comtypes is missing or not on Windows.
    """
    if not sys_platform_is_windows():
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
    except Exception:
        return []
    try:
        names = FilterGraph().get_input_devices()
    except Exception:
        return []
    return [str(n).strip() for n in names if str(n).strip()]


def sys_platform_is_windows() -> bool:
    import sys
    return sys.platform.startswith("win")


def classify_name(name: str | None) -> str:
    """Classify a capture-device friendly name into an eligibility kind."""
    if not name:
        return "unknown"
    low = name.lower()
    if any(t in low for t in GOPRO_TOKENS):
        return "gopro"
    if any(t in low for t in PHONE_TOKENS):
        return "phone"
    if any(t in low for t in BUILTIN_TOKENS):
        return "builtin"
    if any(t in low for t in VIRTUAL_TOKENS):
        return "other"
    return "other"


def _probe_index(index: int, backend_name: str, warmup_reads: int = 3) -> CameraDevice:
    api = BACKENDS.get(backend_name, cv2.CAP_DSHOW)
    dev = CameraDevice(index=index, backend=backend_name, name=None, kind="unknown",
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
    """Probe DirectShow indexes 0..max_index-1 by opening them briefly.

    Names are taken from pygrabber's ordered DirectShow list when available
    (Windows), otherwise PnP names are mapped in order if counts match. Devices
    that are classified ``builtin`` are still reported for diagnostics, but
    :func:`select_cameras` will never choose them.
    """
    ordered_names = directshow_device_names()
    if not ordered_names:
        names_hint = names_hint if names_hint is not None else system_camera_names()
    else:
        names_hint = []
    devices: list[CameraDevice] = []
    for idx in (list(indexes) if indexes is not None else range(max_index)):
        dev = _probe_index(int(idx), backend)
        if ordered_names and 0 <= int(idx) < len(ordered_names):
            dev.name = ordered_names[int(idx)]
            dev.kind = classify_name(dev.name)
        if dev.usable or "no frame" in dev.error:
            devices.append(dev)
        elif int(idx) == 0:
            devices.append(dev)  # keep at least the first failure for diagnostics
    usable = [d for d in devices if d.usable]
    if names_hint:
        if len(names_hint) == len(usable):
            for dev, name in zip(usable, names_hint):
                dev.name = name
                dev.kind = classify_name(name)
        elif len(names_hint) == 1 and len(usable) >= 1:
            usable[0].name = names_hint[0]
            usable[0].kind = classify_name(names_hint[0])
    return devices


def select_cameras(devices: list[CameraDevice]) -> CameraSelection:
    """Apply the exact 3-scenario camera assignment rules.

    A laptop built-in webcam is NEVER eligible (not even as a fallback).
    Raises :class:`CameraUnavailableError` with a clear explanation of what is
    missing when no valid pair exists.
    """
    usable = [d for d in devices if d.usable]
    gopros = [d for d in usable if d.kind == "gopro"]
    phones = [d for d in usable if d.kind == "phone"]

    selected: tuple[str, CameraDevice, CameraDevice] | None = None
    if len(gopros) >= 2:
        selected = ("gopro_gopro", gopros[0], gopros[1])
    elif len(gopros) == 1 and len(phones) >= 1:
        selected = ("gopro_phone", gopros[0], phones[0])
    elif len(gopros) == 0 and len(phones) >= 2:
        selected = ("phone_phone", phones[0], phones[1])

    def _ignored(sel_pair: tuple[CameraDevice, CameraDevice] | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        chosen = {id(d) for d in (sel_pair or ())}
        for d in devices:
            if id(d) in chosen:
                continue
            if d.kind == "builtin":
                reason = "laptop built-in webcam - NEVER used or considered"
            elif not d.usable:
                reason = f"not usable: {d.error or 'no frame'}"
            elif d.kind not in ELIGIBLE_KINDS:
                reason = ("unsupported device type - only GoPro and external phone "
                          "cameras are eligible")
            else:
                reason = "eligible external camera not needed by the selected scenario"
            out.append({**d.to_dict(), "not_selected_reason": reason})
        return out

    if selected is not None:
        scenario, cam1, cam2 = selected
        return CameraSelection(scenario=scenario, label=SCENARIO_LABELS[scenario],
                               camera1=cam1, camera2=cam2,
                               ignored=_ignored((cam1, cam2)))

    # ---- clear diagnostic error describing exactly what is missing ----
    detail = "; ".join(
        f"{'network ' + str(d.url) if d.url else 'index ' + str(d.index)}"
        f" [{d.kind}] name={d.name or 'unknown'} usable={d.usable}"
        + (f" ({d.error})" if d.error else "") for d in devices) or "none probed"
    if not gopros and not phones:
        if any(d.kind == "builtin" for d in devices):
            reason = ("Only laptop built-in webcam(s) were found. Built-in webcams are "
                      "permanently excluded and are never used.")
        else:
            reason = "No GoPro and no external phone camera was found."
        need = ("Required: (A) two GoPro cameras, (B) one GoPro + one external phone, "
                "or (C) two external phone cameras.")
    elif not gopros and len(phones) == 1:
        reason = "Only one external phone camera was found."
        need = ("Scenario C needs TWO external phone cameras. Connect a second phone "
                "(or connect a GoPro for scenario B, or two GoPros for scenario A).")
    elif len(gopros) == 1 and not phones:
        reason = "One GoPro was found, but no external phone camera is available as Camera 2."
        need = ("Scenario B needs one external phone camera. Install IP Webcam (Android) "
                "or DroidCam (Android/iPhone) and start its camera stream; see "
                "phone_setup/PHONE_CAMERA_SETUP.md and run 'python main.py --check-cameras'.")
    else:
        reason = f"Found {len(gopros)} GoPro and {len(phones)} external phone camera(s)."
        need = ("Required: (A) two GoPro cameras, (B) one GoPro + one external phone, "
                "or (C) two external phone cameras.")
    raise CameraUnavailableError(
        f"{reason} Two valid external cameras are required to start the AI pipeline. "
        f"{need} Detected devices: {detail}. "
        "Laptop built-in webcams are NEVER used. "
        "For GoPro: connect by USB and enable USB Webcam mode (GoPro Quik / Open GoPro). "
        "For phones: use IP Webcam (Android, http://<phone-ip>:8080/video) or DroidCam "
        "(Android/iPhone, http://<phone-ip>:4747/video); the phone app must be installed "
        "manually from the official store. Run 'python main.py --check-cameras' for a "
        "detailed connection check.")


def select_two_cameras(devices: list[CameraDevice],
                       prefer_tokens: Iterable[str] = ("gopro",)) -> tuple[CameraDevice, CameraDevice]:
    """Backward-compatible wrapper returning the two selected devices.

    The selection itself follows the fixed GoPro/phone rules in
    :func:`select_cameras`; ``prefer_tokens`` is accepted for API compatibility.
    """
    sel = select_cameras(devices)
    return sel.camera1, sel.camera2


def best_effort_name_match(devices: list[CameraDevice]) -> list[CameraDevice]:
    """Return eligible external devices ordered GoPro first (in place friendly)."""
    return sorted(devices, key=lambda d: (0 if d.kind == "gopro" else 1, d.index))


def scan_external_cameras(auto_cfg: dict | None = None, phone_cfg: dict | None = None) -> list[CameraDevice]:
    """Probe DirectShow devices and discover phone streams, returning all candidates."""
    auto_cfg = dict(auto_cfg or {})
    phone_cfg = dict(phone_cfg or {})
    max_index = int(auto_cfg.get("probe_max_index", 8))
    backend = str(auto_cfg.get("backend", "dshow"))
    devices = probe_cameras(max_index=max_index, backend=backend)

    # Phone streams: explicit URLs always probed; LAN scan controlled by config.
    from .phone_streams import discover_phone_streams
    try:
        streams = discover_phone_streams(
            auto_discover=bool(phone_cfg.get("auto_discover", True)),
            hosts=phone_cfg.get("hosts") or [],
            streams=phone_cfg.get("streams") or [],
            ports=phone_cfg.get("ports") or [8080, 4747],
            scan_subnet=bool(phone_cfg.get("scan_subnet", True)),
            connect_timeout_s=float(phone_cfg.get("connect_timeout_s", 0.15)),
            probe_timeout_s=float(phone_cfg.get("probe_timeout_s", 0.8)),
            total_timeout_s=float(phone_cfg.get("total_timeout_s", 3.0)),
            max_workers=int(phone_cfg.get("max_workers", 64)),
        )
    except Exception as exc:  # noqa: BLE001 - discovery must never crash startup
        streams = []
        devices.append(CameraDevice(index=-1, backend="network", name="phone discovery error",
                                    kind="phone", width=0, height=0, fps=0.0, usable=False,
                                    error=f"{type(exc).__name__}: {exc}", transport="network"))
    for s in streams:
        devices.append(CameraDevice(
            index=-1,
            backend="network" if s.url.startswith(("http://", "https://")) else "ffmpeg",
            name=f"{s.app} phone stream ({s.host}:{s.port})",
            kind="phone",
            width=0, height=0, fps=0.0,
            usable=bool(s.ok),
            error="" if s.ok else s.error,
            url=s.url,
            app=s.app,
            transport="network",
        ))
    return devices

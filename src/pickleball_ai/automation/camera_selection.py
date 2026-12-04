"""Physical camera identification and CASE 1/2/3 selection.

OpenCV only exposes integer capture indexes; it cannot report device names.
The Windows Plug-and-Play inventory does report stable names and location
paths, so identity comes from PnP and the capture index is learned the first
time a camera is used.  Selection rules:

* CASE 1 - no external USB camera: the built-in webcam runs a single-camera
  diagnostic session (official rulings are UNDETERMINED).
* CASE 2 - one external USB camera: built-in is camera1, the USB camera camera2.
* CASE 3 - two or more external USB cameras: only two USB cameras are used;
  the built-in webcam is not selected.

The two sources of information are advisory when they disagree: the app never
invents a camera and never silently swaps in an unrelated device.  A camera
whose kind cannot be identified is reported instead of being guessed.
"""

from __future__ import annotations

import inspect
import json
import platform
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

from ..camera.video_capture import list_cameras
from .cameras import CameraDevice, ProbeResult, annotate_controls, probe_devices

BUILTIN = "builtin"
USB = "usb"
IVCAM = "ivcam"
UNKNOWN = "unknown"

_KIND_LABEL = {BUILTIN: "built-in", USB: "usb", IVCAM: "ivcam", UNKNOWN: "unknown"}


def KIND_TEXT(kind: str) -> str:
    return _KIND_LABEL.get(kind, kind)

_BUILTIN_HINTS = (
    "integrated",
    "truevision",
    "front camera",
    "built-in",
    "builtin",
    "laptop",
    "ir camera",
)
_USB_HINTS = (
    "usb",
    "logitech",
    "elgato",
    "razer",
    "obsbot",
    "streamcam",
    "brio",
    "c920",
    "c922",
    "meet",
)
_IVCAM_HINTS = ("e2esoft", "ivcam")


# -- Windows PnP inventory ---------------------------------------------------
@dataclass(frozen=True)
class PnpCamera:
    instance_id: str
    name: str
    status: str
    location: str = ""
    location_paths: str = ""
    bus_name: str = ""
    service: str = ""

    @property
    def device_id(self) -> str:
        """Stable IDVID: instance id without the per-port suffix."""
        return self.instance_id.rsplit("\\", 1)[0]

    @property
    def key(self) -> str:
        return self.device_id.lower()

    @property
    def active(self) -> bool:
        return self.status.strip().upper() == "OK"

    @property
    def kind(self) -> str:
        return classify_camera(self)[0]

    def as_dict(self) -> dict:
        kind, confidence, reason = classify_camera(self)
        return {
            "name": self.name,
            "instance_id": self.instance_id,
            "device_id": self.device_id,
            "status": self.status,
            "kind": kind,
            "kind_confidence": round(confidence, 2),
            "kind_reason": reason,
            "location": self.location,
            "location_paths": self.location_paths,
        }


def classify_camera(camera: PnpCamera) -> tuple[str, float, str]:
    """Classify a PnP camera as built-in, USB or unknown.

    A built-in camera is wired to the chipset and therefore described in ACPI,
    which an external USB camera is not.  Name conventions are the fallback
    when the firmware does not expose an ACPI path.
    """
    paths = (camera.location_paths or "").upper()
    name = (camera.name or "").lower()
    if "ACPI(" in paths:
        return BUILTIN, 0.95, "ACPI location path (integrated device)"
    if any(hint in name for hint in _BUILTIN_HINTS):
        return BUILTIN, 0.70, "built-in camera name pattern"
    if any(hint in name for hint in _IVCAM_HINTS):
        return IVCAM, 0.85, "e2eSoft iVCam virtual camera name"
    if any(hint in name for hint in _USB_HINTS):
        return USB, 0.70, "USB camera name pattern"
    if camera.instance_id.upper().startswith("USB\\"):
        return USB, 0.55, "USB-attached device without an ACPI path"
    return UNKNOWN, 0.0, "no identifying metadata"


_PS_SCRIPT = r"""$out = @()
$devices = Get-PnpDevice -Class Camera,Image -PresentOnly -ErrorAction SilentlyContinue
foreach ($device in $devices) {
    $props = Get-PnpDeviceProperty -InstanceId $device.InstanceId -ErrorAction SilentlyContinue
    $location = ($props | Where-Object KeyName -eq 'DEVPKEY_Device_LocationInfo').Data
    $paths = ($props | Where-Object KeyName -eq 'DEVPKEY_Device_LocationPaths').Data -join ';'
    $bus = ($props | Where-Object KeyName -eq 'DEVPKEY_Device_BusReportedDeviceDesc').Data -join ';'
    $service = ($props | Where-Object KeyName -eq 'DEVPKEY_Device_Service').Data
    $out += [pscustomobject]@{
        instance_id    = [string]$device.InstanceId
        name           = [string]$device.FriendlyName
        status         = [string]$device.Status
        location       = [string]$location
        location_paths = [string]$paths
        bus_name       = [string]$bus
        service        = [string]$service
    }
}
ConvertTo-Json -InputObject @($out) -Compress
"""

_inventory_lock = threading.Lock()
_inventory_cache: tuple[float, Optional[list[PnpCamera]]] = (0.0, None)
_INVENTORY_TTL_S = 2.0


def enumerate_pnp_cameras(
    *, timeout_s: float = 8.0, use_cache: bool = True
) -> Optional[list[PnpCamera]]:
    """Return present camera devices with PnP metadata.

    ``None`` means the inventory is unavailable (non-Windows, PowerShell
    missing, timeout).  An empty list means Windows reported no camera device.
    """
    if platform.system() != "Windows":
        return None
    global _inventory_cache
    now = time.monotonic()
    with _inventory_lock:
        cached_at, cached = _inventory_cache
        if use_cache and cached is not None and now - cached_at <= _INVENTORY_TTL_S:
            return list(cached)
    cameras = _run_pnp_query(timeout_s)
    if cameras is not None:
        with _inventory_lock:
            _inventory_cache = (time.monotonic(), list(cameras))
    return cameras


def clear_inventory_cache() -> None:
    global _inventory_cache
    with _inventory_lock:
        _inventory_cache = (0.0, None)


def _run_pnp_query(timeout_s: float) -> Optional[list[PnpCamera]]:
    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                _PS_SCRIPT,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    raw = (result.stdout or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw.lstrip("\ufeff"))
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return None
    cameras: list[PnpCamera] = []
    for item in data:
        if not isinstance(item, dict) or not item.get("instance_id"):
            continue
        cameras.append(
            PnpCamera(
                instance_id=str(item.get("instance_id") or ""),
                name=str(item.get("name") or ""),
                status=str(item.get("status") or ""),
                location=str(item.get("location") or ""),
                location_paths=str(item.get("location_paths") or ""),
                bus_name=str(item.get("bus_name") or ""),
                service=str(item.get("service") or ""),
            )
        )
    return cameras


def inventory_signature(cameras: Optional[Sequence[PnpCamera]]) -> str:
    """Stable fingerprint of the present camera topology."""
    if cameras is None:
        return "pnp-unavailable"
    parts = sorted(
        f"{camera.key}|{classify_camera(camera)[0]}|{camera.status.lower()}"
        for camera in cameras
    )
    return ";".join(parts)


# -- learned index/identity bindings -----------------------------------------
@dataclass
class LearnedCamera:
    device_id: str
    name: str = ""
    kind: str = UNKNOWN
    last_index: Optional[int] = None
    last_resolution: tuple[int, int] = (0, 0)
    verified: bool = False
    updated_at: float = 0.0

    def as_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "kind": self.kind,
            "last_index": self.last_index,
            "last_resolution": list(self.last_resolution),
            "verified": self.verified,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LearnedCamera":
        resolution = data.get("last_resolution") or [0, 0]
        return cls(
            device_id=str(data.get("device_id") or ""),
            name=str(data.get("name") or ""),
            kind=str(data.get("kind") or UNKNOWN),
            last_index=data.get("last_index"),
            last_resolution=(int(resolution[0]), int(resolution[1])),
            verified=bool(data.get("verified")),
            updated_at=float(data.get("updated_at") or 0.0),
        )


@dataclass
class CameraState:
    cameras: dict[str, LearnedCamera] = field(default_factory=dict)
    updated_at: float = 0.0

    @classmethod
    def load(cls, path: Optional[str | Path]) -> "CameraState":
        if path is None:
            return cls()
        file = Path(path)
        if not file.exists():
            return cls()
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        state = cls(updated_at=float(data.get("updated_at") or 0.0))
        for key, item in (data.get("cameras") or {}).items():
            if isinstance(item, dict):
                state.cameras[str(key)] = LearnedCamera.from_dict(item)
        return state

    def save(self, path: Optional[str | Path]) -> None:
        if path is None:
            return
        file = Path(path)
        self.updated_at = time.time()
        payload = {
            "version": 1,
            "updated_at": self.updated_at,
            "cameras": {key: item.as_dict() for key, item in self.cameras.items()},
        }
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def index_for(self, camera: PnpCamera) -> Optional[int]:
        entry = self.cameras.get(camera.key)
        return None if entry is None else entry.last_index

    def verified_builtin_index(self) -> Optional[int]:
        indices = [
            entry.last_index
            for entry in self.cameras.values()
            if entry.kind == BUILTIN and entry.verified and entry.last_index is not None
        ]
        return min(indices) if indices else None

    def learn(self, plan: "CameraPlan") -> None:
        for selected in plan.selected:
            camera = selected.identity
            if camera is None:
                continue
            entry = self.cameras.get(camera.key) or LearnedCamera(camera.device_id)
            entry.name = camera.name or entry.name
            entry.kind = selected.kind
            entry.verified = bool(
                selected.identity_verified
                or (entry.verified and entry.last_index == selected.device.index)
            )
            entry.last_index = selected.device.index
            entry.last_resolution = (selected.device.width, selected.device.height)
            entry.updated_at = time.time()
            self.cameras[camera.key] = entry


# -- selection plan ----------------------------------------------------------
@dataclass(frozen=True)
class SelectedCamera:
    role: str
    device: CameraDevice
    name: str
    kind: str
    identity: Optional[PnpCamera] = None
    identity_verified: bool = False
    reason: str = ""

    @property
    def label(self) -> str:
        return f"{self.name} [{_KIND_LABEL.get(self.kind, self.kind)}]"

    def as_dict(self) -> dict:
        return {
            "role": self.role,
            "name": self.name,
            "kind": self.kind,
            "device": self.device.describe(),
            "index": self.device.index,
            "index_identity_verified": self.identity_verified,
            "reason": self.reason,
            "device_id": None if self.identity is None else self.identity.device_id,
        }


@dataclass
class CameraPlan:
    mode: str  # "dual" | "single" | "none"
    case: str
    selected: list[SelectedCamera] = field(default_factory=list)
    detected: list[dict] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    signature: str = ""
    reason: str = ""

    @property
    def ok(self) -> bool:
        return len(self.selected) == (1 if self.mode == "single" else 2) and self.mode in {"dual", "single"}

    @property
    def single(self) -> bool:
        return self.mode == "single"

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "case": self.case,
            "reason": self.reason,
            "signature": self.signature,
            "detected": self.detected,
            "selected": [item.as_dict() for item in self.selected],
            "excluded": self.excluded,
            "notes": self.notes,
        }


def _detected(active: Sequence[PnpCamera]) -> list[dict]:
    return [camera.as_dict() for camera in active]


def _kind_of(camera: PnpCamera) -> str:
    return classify_camera(camera)[0]


def _pick_by_area(
    devices: Sequence[CameraDevice],
    exclude: Iterable[int] = (),
    *,
    prefer_high_index: bool = False,
) -> list[CameraDevice]:
    excluded = set(exclude)
    key = (
        (lambda device: (-device.area, -device.index))
        if prefer_high_index
        else (lambda device: (-device.area, device.index))
    )
    return sorted(
        (device for device in devices if device.index not in excluded),
        key=key,
    )


def _name_for(
    device: CameraDevice,
    identity: Optional[PnpCamera],
    state: CameraState,
) -> str:
    if identity is not None:
        return identity.name or f"camera index {device.index}"
    for entry in state.cameras.values():
        if entry.last_index == device.index and entry.name:
            return entry.name
    return f"camera index {device.index}"


def _selected(
    role: str,
    device: CameraDevice,
    identity: Optional[PnpCamera],
    state: CameraState,
    *,
    verified: bool,
    reason: str = "",
    kind_hint: Optional[str] = None,
    name_hint: Optional[str] = None,
) -> SelectedCamera:
    kind = UNKNOWN if identity is None else _kind_of(identity)
    if identity is None and kind_hint is not None:
        kind = kind_hint
    name = _name_for(device, identity, state)
    if identity is None and name_hint is not None:
        name = f"{name_hint} (index {device.index})"
    return SelectedCamera(
        role=role,
        device=device,
        name=name,
        kind=kind,
        identity=identity,
        identity_verified=bool(verified and identity is not None),
        reason=reason,
    )


def _waiting(reason: str, detected: list[dict], signature: str) -> CameraPlan:
    return CameraPlan(
        mode="none",
        case="waiting",
        detected=detected,
        signature=signature,
        reason=reason,
    )


def plan_cameras(
    identities: Optional[Sequence[PnpCamera]],
    devices: Sequence[CameraDevice],
    state: Optional[CameraState] = None,
    *,
    exclude_keys: Iterable[str] = (),
    exclude_indexes: Iterable[int] = (),
) -> CameraPlan:
    """Apply the camera-selection rules to an inventory snapshot.

    ``exclude_keys`` / ``exclude_indexes`` drop devices that already failed
    frame validation so a re-plan never reselects a rejected feed.
    """
    state = state or CameraState()
    rejected_keys = {key.lower() for key in exclude_keys}
    rejected_indexes = {int(index) for index in exclude_indexes}
    devices = [device for device in devices if device.index not in rejected_indexes]
    if identities is None:
        return _fallback_plan(devices, state, "PnP inventory unavailable")
    active = [
        camera
        for camera in identities
        if camera.active and camera.key not in rejected_keys
    ]
    signature = inventory_signature(identities)
    detected = _detected(active)
    if not devices:
        return _waiting("no capture device responded to OpenCV", detected, signature)

    builtins = [camera for camera in active if _kind_of(camera) == BUILTIN]
    usbs = [camera for camera in active if _kind_of(camera) == USB]
    ivcams = [camera for camera in active if _kind_of(camera) == IVCAM]
    externals = [camera for camera in active if _kind_of(camera) in (USB, IVCAM)]
    if len(ivcams) >= 2:
        # One iVCam feed rejected by validation leaves the built-in webcam plus
        # the remaining iVCam: that is the "one external camera" rule.  A
        # rejection also makes the probe read every index again, so a fallback
        # can tell the built-in index from a leftover iVCam placeholder.
        if (
            (rejected_keys or rejected_indexes)
            and builtins
            and len(devices) < len(ivcams) + 1
        ):
            plan = _case2(devices, active, builtins, ivcams[0], state, detected, signature)
            plan.notes.insert(
                0,
                "one iVCam feed was rejected by frame validation; using the "
                "built-in webcam plus the remaining iVCam camera",
            )
            return plan
        return _case_ivcam(devices, active, builtins, ivcams, state, detected, signature)
    if len(externals) >= 2:
        return _case3(devices, active, builtins, externals, state, detected, signature)
    if len(externals) == 1 and builtins:
        return _case2(devices, active, builtins, externals[0], state, detected, signature)
    if not externals and builtins:
        return _case1(devices, builtins, state, detected, signature)
    if len(externals) == 1:
        return _single_usb(devices, externals[0], state, detected, signature)
    return _fallback_plan(devices, state, "camera kind could not be identified", detected, signature)


def _fallback_plan(
    devices: Sequence[CameraDevice],
    state: CameraState,
    reason: str,
    detected: Optional[list[dict]] = None,
    signature: str = "",
) -> CameraPlan:
    detected = detected or []
    notes = [f"{reason}; physical identity is unverified"]
    if len(devices) == 1:
        device = devices[0]
        return CameraPlan(
            mode="single",
            case="single-unknown",
            selected=[_selected("camera1", device, None, state, verified=False)],
            detected=detected,
            notes=notes,
            signature=signature,
            reason="one camera available; single-camera diagnostic mode",
        )
    ranked = _pick_by_area(devices)
    first, second = ranked[0], ranked[1]
    return CameraPlan(
        mode="dual",
        case="fallback",
        selected=[
            _selected("camera1", first, None, state, verified=False),
            _selected("camera2", second, None, state, verified=False),
        ],
        detected=detected,
        notes=notes,
        signature=signature,
        reason="two cameras selected by resolution",
    )


def _case1(
    devices: Sequence[CameraDevice],
    builtins: Sequence[PnpCamera],
    state: CameraState,
    detected: list[dict],
    signature: str,
) -> CameraPlan:
    notes: list[str] = []
    learned = None
    for camera in builtins:
        index = state.index_for(camera)
        if index is not None and any(device.index == index for device in devices):
            learned = (camera, index)
            break
    if learned is not None:
        identity, index = learned
        device = next(device for device in devices if device.index == index)
        verified = True
    else:
        device = devices[0]
        identity = builtins[0] if len(devices) == 1 and len(builtins) == 1 else None
        verified = identity is not None
    if len(devices) > 1:
        notes.append(
            f"{len(devices) - 1} other capture device(s) present; only the built-in webcam is used"
        )
    return CameraPlan(
        mode="single",
        case="case1",
        selected=[_selected("camera1", device, identity, state, verified=verified, reason="built-in webcam")],
        detected=detected,
        notes=notes,
        signature=signature,
        reason="no external USB camera: single-camera diagnostic mode",
    )


def _case2(
    devices: Sequence[CameraDevice],
    active: Sequence[PnpCamera],
    builtins: Sequence[PnpCamera],
    external: PnpCamera,
    state: CameraState,
    detected: list[dict],
    signature: str,
) -> CameraPlan:
    kind = _kind_of(external)
    label = "iVCam" if kind == IVCAM else "USB"
    if len(devices) < 2:
        return _waiting(
            f"one {label} camera detected but OpenCV exposes fewer than two capture devices",
            detected,
            signature,
        )
    notes: list[str] = []
    builtin, usb = builtins[0], external
    builtin_index = state.index_for(builtin)
    usb_index = state.index_for(usb)
    indexes = {device.index for device in devices}
    verified = False
    if builtin_index in indexes and usb_index in indexes and builtin_index != usb_index:
        first_index, second_index = builtin_index, usb_index
        verified = True
    elif builtin_index in indexes:
        first_index = builtin_index
        remaining = _pick_by_area(devices, exclude={builtin_index})
        second_index = remaining[0].index
    elif usb_index in indexes:
        second_index = usb_index
        remaining = _pick_by_area(devices, exclude={usb_index})
        first_index = min(device.index for device in remaining)
    else:
        ranked = _pick_by_area(devices)
        if len(devices) == 2:
            # External cameras are usually the higher-resolution feed; on a tie
            # Windows enumerates the built-in first, so the later index is the
            # external camera.
            usb_device = max(ranked, key=lambda device: (device.area, device.index))
            builtin_device = next(device for device in devices if device.index != usb_device.index)
            first_index, second_index = builtin_device.index, usb_device.index
        else:
            second_index = ranked[0].index
            first_index = min(device.index for device in devices if device.index != second_index)
        notes.append(
            "capture index to device-name binding is inferred; run once with only "
            "the built-in webcam to record it, or pass --camera1/--camera2"
        )
    first = next(device for device in devices if device.index == first_index)
    second = next(device for device in devices if device.index == second_index)
    if first.index == second.index:
        return _waiting(
            f"built-in and {label} camera resolved to the same capture index",
            detected,
            signature,
        )
    notes.append(f"built-in webcam is camera1; {label} camera is camera2")
    return CameraPlan(
        mode="dual",
        case="case2",
        selected=[
            _selected("camera1", first, builtin, state, verified=verified, reason="built-in webcam"),
            _selected("camera2", second, usb, state, verified=verified, reason=f"external {label} camera"),
        ],
        detected=detected,
        notes=notes,
        signature=signature,
        reason=f"one {label} camera: built-in webcam plus {label} camera",
    )


def _case3(
    devices: Sequence[CameraDevice],
    active: Sequence[PnpCamera],
    builtins: Sequence[PnpCamera],
    externals: Sequence[PnpCamera],
    state: CameraState,
    detected: list[dict],
    signature: str,
) -> CameraPlan:
    all_usb = all(_kind_of(camera) == USB for camera in externals)
    label = "USB" if all_usb else "external"
    if len(devices) < 2:
        return _waiting(
            f"{len(externals)} {label} cameras detected but OpenCV exposes fewer than two capture devices",
            detected,
            signature,
        )
    notes: list[str] = []
    excluded: list[dict] = []
    builtin_index = state.verified_builtin_index()
    candidates = list(devices)
    if builtin_index is not None and any(device.index == builtin_index for device in devices):
        candidates = [device for device in devices if device.index != builtin_index]
        if len(candidates) < 2:
            # The learned built-in index is excluded; reusing it would run CASE 3
            # on the laptop webcam, so wait for the missing USB camera instead.
            return _waiting(
                "built-in webcam excluded (capture index "
                f"{builtin_index}) but only {len(candidates)} other capture "
                f"device(s) responded while {len(externals)} {label} cameras are present; "
                "reconnect the cameras, delete output/camera_state.json, or "
                "pass --camera1/--camera2 to force indexes",
                detected,
                signature,
            )
        notes.append(f"built-in webcam excluded (capture index {builtin_index})")
    for identity in builtins:
        excluded.append(
            {
                "name": identity.name,
                "kind": BUILTIN,
                "device_id": identity.device_id,
                "index": builtin_index,
                "reason": "the built-in webcam is not used when two external cameras are available",
            }
        )
    learned_external = [
        (identity, state.index_for(identity))
        for identity in externals
        if state.index_for(identity) in {device.index for device in candidates}
    ]
    chosen: list[CameraDevice] = []
    chosen_identity: dict[int, PnpCamera] = {}
    verified = False
    if len(learned_external) >= 2:
        for identity, index in learned_external:
            device = next(item for item in candidates if item.index == index)
            if device.index in chosen_identity:
                continue
            chosen.append(device)
            chosen_identity[device.index] = identity
            if len(chosen) == 2:
                break
        verified = len(chosen) == 2
    if len(chosen) < 2:
        for device in _pick_by_area(candidates):
            if len(chosen) == 2:
                break
            if any(item.index == device.index for item in chosen):
                continue
            chosen.append(device)
    if len(chosen) < 2:
        return _waiting(
            f"could not resolve two distinct {label} capture devices", detected, signature
        )
    chosen.sort(key=lambda device: device.index)
    if not verified:
        notes.append(
            f"two {label} feeds selected by capture order and resolution; verify names "
            "with --list-cameras or pass --camera1/--camera2 if they are swapped"
        )
    if len(devices) > len(externals):
        notes.append(
            "the built-in webcam was not selected; capability probing may have "
            "opened it briefly before selection"
        )
    selected: list[SelectedCamera] = []
    for position, device in enumerate(chosen):
        identity = chosen_identity.get(device.index)
        selected.append(
            _selected(
                f"camera{position + 1}",
                device,
                identity,
                state,
                verified=verified and identity is not None,
                reason=f"external {label} camera",
            )
        )
    return CameraPlan(
        mode="dual",
        case="case3",
        selected=selected,
        detected=detected,
        excluded=excluded,
        notes=notes,
        signature=signature,
        reason=f"{len(externals)} {label} cameras: using only the external cameras",
    )


def _case_ivcam(
    devices: Sequence[CameraDevice],
    active: Sequence[PnpCamera],
    builtins: Sequence[PnpCamera],
    ivcams: Sequence[PnpCamera],
    state: CameraState,
    detected: list[dict],
    signature: str,
) -> CameraPlan:
    """Two iVCam virtual cameras: use both and exclude the built-in webcam."""
    if len(devices) < 2:
        return _waiting(
            f"{len(ivcams)} iVCam cameras detected but OpenCV exposes fewer than two capture devices",
            detected,
            signature,
        )
    notes: list[str] = []
    excluded: list[dict] = []
    builtin_index = state.verified_builtin_index()
    reported_builtin_index = builtin_index
    candidates = list(devices)
    hardware = [device for device in devices if device.controls is True]
    if (
        builtin_index is not None
        and builtin_index in {device.index for device in devices}
        and len(hardware) == 1
        and next(d for d in devices if d.index == builtin_index).controls is False
        and hardware[0].index != builtin_index
    ):
        # The learned binding points at a virtual iVCam feed while the real
        # built-in webcam is the only device with UVC controls.
        notes.append(
            f"ignored stale built-in index {builtin_index}: it is a virtual iVCam "
            f"feed; the built-in webcam is the only UVC device (index {hardware[0].index})"
        )
        builtin_index = None
        reported_builtin_index = hardware[0].index
    if builtin_index is not None and any(device.index == builtin_index for device in devices):
        candidates = [device for device in candidates if device.index != builtin_index]
        if len(candidates) < 2:
            return _waiting(
                "built-in webcam excluded (capture index "
                f"{builtin_index}) but only {len(candidates)} other capture "
                f"device(s) responded while {len(ivcams)} iVCam cameras are present; "
                "reconnect the iPhones, delete output/camera_state.json, or pass "
                "--camera1/--camera2 to force indexes",
                detected,
                signature,
            )
        notes.append(f"built-in webcam excluded (capture index {builtin_index})")
    for identity in builtins:
        excluded.append(
            {
                "name": identity.name,
                "kind": BUILTIN,
                "device_id": identity.device_id,
                "index": reported_builtin_index,
                "reason": "two iVCam cameras are available; the built-in webcam is not used",
            }
        )
    learned = [
        (identity, state.index_for(identity))
        for identity in ivcams
        if state.index_for(identity) in {device.index for device in candidates}
    ]
    chosen: list[CameraDevice] = []
    chosen_identity: dict[int, PnpCamera] = {}
    verified = False
    if len(learned) >= 2:
        for identity, index in learned:
            device = next(item for item in candidates if item.index == index)
            if device.index in chosen_identity:
                continue
            chosen.append(device)
            chosen_identity[device.index] = identity
            if len(chosen) == 2:
                break
        verified = len(chosen) == 2
    if len(chosen) < 2:
        # iVCam virtual feeds report no UVC controls; physical cameras do.
        # When at least two virtual feeds exist, only those are candidates.
        virtual = [device for device in candidates if device.controls is False]
        pool = virtual if len(virtual) >= 2 else candidates
        prefer_high = len(virtual) < 2
        for device in _pick_by_area(pool, prefer_high_index=prefer_high):
            if len(chosen) == 2:
                break
            if any(item.index == device.index for item in chosen):
                continue
            chosen.append(device)
    if len(chosen) < 2:
        return _waiting("could not resolve two distinct iVCam capture devices", detected, signature)
    chosen.sort(key=lambda device: device.index)
    if not verified:
        notes.append(
            "two iVCam feeds selected by capture order and resolution; verify names "
            "with --list-cameras or pass --camera1/--camera2 if they are swapped "
            "between the two iPhones"
        )
    notes.append(
        "the built-in webcam was not selected; capability probing may have opened "
        "it briefly before selection"
    )
    selected: list[SelectedCamera] = []
    for position, device in enumerate(chosen):
        identity = chosen_identity.get(device.index)
        selected.append(
            _selected(
                f"camera{position + 1}",
                device,
                identity,
                state,
                verified=verified and identity is not None,
                reason="external iVCam camera",
                kind_hint=IVCAM,
                name_hint="iVCam camera",
            )
        )
    return CameraPlan(
        mode="dual",
        case="ivcam",
        selected=selected,
        detected=detected,
        excluded=excluded,
        notes=notes,
        signature=signature,
        reason=f"{len(ivcams)} iVCam cameras: using both iPhones, built-in webcam excluded",
    )


def _single_usb(
    devices: Sequence[CameraDevice],
    external: PnpCamera,
    state: CameraState,
    detected: list[dict],
    signature: str,
) -> CameraPlan:
    kind = _kind_of(external)
    label = "iVCam" if kind == IVCAM else "USB"
    usb = external
    learned = state.index_for(usb)
    identity: Optional[PnpCamera] = None
    if learned is not None and any(device.index == learned for device in devices):
        device = next(item for item in devices if item.index == learned)
        identity = usb
    else:
        device = devices[0]
        if len(devices) == 1:
            identity = usb
    return CameraPlan(
        mode="single",
        case="single-usb",
        selected=[
            _selected(
                "camera1",
                device,
                identity,
                state,
                verified=identity is not None,
                reason="only one camera available",
            )
        ],
        detected=detected,
        notes=[
            f"no built-in webcam detected; the single {label} camera runs the diagnostic session"
        ],
        signature=signature,
        reason="one camera available: single-camera diagnostic mode",
    )


def plan_override(
    devices: Sequence[CameraDevice],
    identities: Optional[Sequence[PnpCamera]],
    state: CameraState,
    first: int,
    second: int,
) -> CameraPlan:
    """Explicit debug indexes supplied with --camera1/--camera2."""
    if first == second:
        return _waiting("--camera1 and --camera2 must name two different indexes", [], "")
    by_index = {device.index: device for device in devices}
    if first not in by_index or second not in by_index:
        available = ", ".join(str(device.index) for device in devices) or "none"
        return _waiting(
            f"requested indexes {first}/{second} are not available (probed: {available})",
            [],
            "",
        )
    active = [camera for camera in (identities or []) if camera.active]
    detected = _detected(active)
    selected = []
    for role, index in (("camera1", first), ("camera2", second)):
        device = by_index[index]
        identity = None
        for camera in active:
            learned = state.index_for(camera)
            if learned == index:
                identity = camera
                break
        selected.append(
            _selected(role, device, identity, state, verified=identity is not None, reason="forced by command line")
        )
    return CameraPlan(
        mode="dual",
        case="custom",
        selected=selected,
        detected=detected,
        notes=["camera indexes forced with --camera1/--camera2"],
        signature=inventory_signature(identities),
        reason="forced capture indexes",
    )


# -- discovery loop ----------------------------------------------------------
def _needs_control_probe(identities: Optional[Sequence[PnpCamera]]) -> bool:
    return bool(
        identities
        and any(camera.active and _kind_of(camera) == IVCAM for camera in identities)
    )


def reconcile_learned_bindings(
    identities: Optional[Sequence[PnpCamera]],
    devices: Sequence[CameraDevice],
    state: CameraState,
) -> list[str]:
    """Correct a learned built-in index that the current enumeration contradicts.

    iVCam virtual devices insert themselves into the DirectShow enumeration and
    can shift the built-in webcam to a later index.  When iVCam cameras are
    present, the learned built-in index was probed and reports no camera
    controls (a virtual driver), while exactly one other device exposes UVC
    controls, the learned index is stale and is rewritten before selection.
    """
    if not identities or not devices or not _needs_control_probe(identities):
        return []
    builtins = [
        camera
        for camera in identities
        if camera.active and _kind_of(camera) == BUILTIN
    ]
    entries = [
        state.cameras[builtin.key]
        for builtin in builtins
        if builtin.key in state.cameras and state.cameras[builtin.key].last_index is not None
    ]
    if len(builtins) != 1 or len(entries) != 1:
        return []
    entry = entries[0]
    indexes = {device.index for device in devices}
    if entry.last_index not in indexes:
        return []
    current = next(device for device in devices if device.index == entry.last_index)
    if current.controls is not False:
        return []
    hardware = [device for device in devices if device.controls is True]
    if len(hardware) != 1:
        return []
    found = hardware[0]
    note = (
        f"stale built-in index {entry.last_index} corrected to {found.index} "
        "(the only capture device exposing UVC camera controls)"
    )
    entry.last_index = found.index
    entry.last_resolution = (found.width, found.height)
    entry.verified = True
    entry.updated_at = time.time()
    return [note]


def _probe_skip(
    identities: Optional[Sequence[PnpCamera]], state: CameraState
) -> Optional[int]:
    """Skip probing a learned built-in index only when CASE 3 clearly applies."""
    if not identities:
        return None
    active = [camera for camera in identities if camera.active]
    builtin = any(classify_camera(camera)[0] == BUILTIN for camera in active)
    externals = sum(
        1 for camera in active if classify_camera(camera)[0] in (USB, IVCAM)
    )
    if builtin and externals >= 2:
        if any(classify_camera(camera)[0] == IVCAM for camera in active):
            # iVCam virtual devices shift the DirectShow order; the learned
            # built-in index must be re-probed and verified, not skipped.
            return None
        return state.verified_builtin_index()
    return None


def _probe_with_skip(
    probe: Callable[..., ProbeResult], skip: Optional[int]
) -> list[CameraDevice]:
    if skip is None:
        return probe_devices(probe)
    try:
        params = inspect.signature(probe).parameters
    except (TypeError, ValueError):
        params = {}
    if "skip" in params:
        return probe_devices(lambda: probe(skip=(skip,)))
    return probe_devices(probe)


def discover_cameras(
    *,
    probe: Callable[[], ProbeResult] = list_cameras,
    inventory: Callable[[], Optional[Sequence[PnpCamera]]] = enumerate_pnp_cameras,
    state_path: Optional[str | Path] = None,
    wait_seconds: float = 0.0,
    poll_s: float = 1.0,
    overrides: tuple[Optional[int], Optional[int]] = (None, None),
    exclude_keys: Iterable[str] = (),
    exclude_indexes: Iterable[int] = (),
    log: Optional[Callable[[str], None]] = print,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    max_probes: int = 0,
    controls_probe: Optional[Callable[[Sequence[CameraDevice]], list[CameraDevice]]] = None,
) -> CameraPlan:
    """Block until the required cameras are available (or the timeout expires).

    ``wait_seconds == 0`` waits indefinitely, matching the original referee
    startup.  A timeout returns the last plan with ``ok == False`` so the
    caller can report the blocker instead of starting with a substitute camera.
    """
    state = CameraState.load(state_path)
    exclude_keys = tuple(exclude_keys)
    exclude_indexes = tuple(exclude_indexes)
    started = clock()
    last_message = -1.0
    attempts = 0
    while True:
        attempts += 1
        identities = inventory()
        # A rejection invalidates the CASE-3 assumption that the built-in webcam
        # is not needed, so probe every index again instead of skipping it.
        skip = (
            _probe_skip(identities, state)
            if not exclude_keys and not exclude_indexes
            else None
        )
        devices = _probe_with_skip(probe, skip)
        if skip is not None and len(devices) < 2:
            # Expected two USB cameras but too few responded: re-probe the full
            # range so the plan reports the real blocker instead of guessing.
            devices = probe_devices(probe)
        control_notes: list[str] = []
        if _needs_control_probe(identities):
            annotate = controls_probe or annotate_controls
            devices = annotate(devices)
            control_notes = reconcile_learned_bindings(identities, devices, state)
        first, second = overrides
        if first is not None or second is not None:
            if first is None or second is None:
                return _waiting(
                    "give both --camera1 and --camera2 to force indexes", [], ""
                )
            plan = plan_override(devices, identities, state, int(first), int(second))
            plan.notes.extend(control_notes)
            state.learn(plan)
            state.save(state_path)
            return plan
        plan = plan_cameras(
            identities,
            devices,
            state,
            exclude_keys=exclude_keys,
            exclude_indexes=exclude_indexes,
        )
        if plan.ok:
            plan.notes.extend(control_notes)
            state.learn(plan)
            state.save(state_path)
            return plan

        now = clock()
        if log is not None and now - last_message >= 1.0:
            log(plan.reason)
            if plan.detected:
                found = ", ".join(
                    f"{item['name']} ({KIND_TEXT(item['kind'])})" for item in plan.detected
                )
                log(f"detected cameras: {found}")
            last_message = now
        if wait_seconds and now - started >= wait_seconds:
            return plan
        if max_probes and attempts >= max_probes:
            return plan
        sleep(max(0.05, poll_s))

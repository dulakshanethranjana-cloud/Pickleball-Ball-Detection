"""Camera identification and CASE 1/2/3 selection tests.

The A/B/C topology tests below use mocked PnP inventories and capture probes;
they are *simulated* device tests.  One test reads this machine's real Windows
PnP inventory (skipped elsewhere) and is marked as a hardware test.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.automation.camera_selection import (  # noqa: E402
    BUILTIN,
    IVCAM,
    UNKNOWN,
    USB,
    CameraState,
    LearnedCamera,
    PnpCamera,
    classify_camera,
    discover_cameras,
    inventory_signature,
    plan_cameras,
)
from pickleball_ai.automation.cameras import CameraDevice  # noqa: E402

SINGLE_LINE = ROOT / "data" / "synthetic" / "single_line"

ACPI_PATHS = (
    "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(3)#USBMI(0);"
    "ACPI(_SB_)#ACPI(PC00)#ACPI(XHCI)#ACPI(RHUB)#ACPI(HS03)#ACPI(CRGB)"
)
EXTERNAL_PATHS = "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(4)#USB(2)#USBMI(0)"


def _camera(
    name: str,
    instance: str,
    *,
    paths: str = EXTERNAL_PATHS,
    status: str = "OK",
) -> PnpCamera:
    return PnpCamera(
        instance_id=instance,
        name=name,
        status=status,
        location="0000.0014.0000.003.000.000.000.000.000",
        location_paths=paths,
        bus_name=name,
        service="usbvideo",
    )


def _builtin() -> PnpCamera:
    return _camera(
        "HP TrueVision HD Camera",
        "USB\\VID_04F2&PID_B75E&MI_00\\6&CABD04B&0&0000",
        paths=ACPI_PATHS,
    )


def _usb(number: int, resolution: str = "") -> PnpCamera:
    return _camera(
        f"External USB Camera {number}",
        f"USB\\VID_1111&PID{number:04d}&MI_00\\7&{number}ABCDEF&0&0000",
    )


def _ivcam(number: int) -> PnpCamera:
    return _camera(
        f"e2eSoft iVCam {number}",
        f"USB\\VID_2E1A&PID{number:04d}&MI_00\\8&{number}FEED&0&0000",
    )


def _device(
    index: int, width: int = 1280, height: int = 720, *, controls=None
) -> CameraDevice:
    return CameraDevice(index, width, height, "msmf", controls=controls)


def _learn(state: CameraState, camera: PnpCamera, index: int, verified: bool = True) -> None:
    kind = classify_camera(camera)[0]
    state.cameras[camera.key] = LearnedCamera(
        device_id=camera.device_id,
        name=camera.name,
        kind=kind,
        last_index=index,
        last_resolution=(1280, 720),
        verified=verified,
    )


# -- classification --------------------------------------------------------
def test_acpi_location_path_marks_builtin_hardware_metadata() -> None:
    kind, confidence, reason = classify_camera(_builtin())
    assert kind == BUILTIN
    assert confidence >= 0.9
    assert "ACPI" in reason


def test_external_usb_camera_is_not_builtin() -> None:
    kind, confidence, _ = classify_camera(_usb(1))
    assert kind == USB
    assert confidence > 0


def test_name_only_builtin_fallback() -> None:
    camera = _camera(
        "Integrated Camera",
        "USB\\VID_04F2&PID_B75E&MI_00\\6&CABD04B&0&0000",
        paths="",
    )
    assert classify_camera(camera)[0] == BUILTIN


def test_unidentified_device_stays_unknown() -> None:
    camera = _camera("Mystery Capture", "SWD\\CAMERA\\1234", paths="")
    assert classify_camera(camera)[0] == UNKNOWN


# -- CASE A: no external USB camera ---------------------------------------
def test_case_a_builtin_only_selects_single_diagnostic_mode() -> None:
    plan = plan_cameras([_builtin()], [_device(0)], CameraState())
    assert plan.ok
    assert plan.mode == "single"
    assert plan.case == "case1"
    assert len(plan.selected) == 1
    selected = plan.selected[0]
    assert selected.role == "camera1"
    assert selected.device.index == 0
    assert selected.kind == BUILTIN
    assert selected.name == "HP TrueVision HD Camera"
    assert selected.identity_verified is True


def test_case_a_no_cameras_waits_without_fabricating_one() -> None:
    plan = plan_cameras([], [], CameraState())
    assert not plan.ok
    assert plan.mode == "none"
    assert plan.selected == []
    assert "no capture device" in plan.reason


def test_case_a_never_reports_an_official_capable_mode() -> None:
    plan = plan_cameras([_builtin()], [_device(0)], CameraState())
    assert plan.single is True


# -- CASE B: one external USB camera --------------------------------------
def test_case_b_assigns_builtin_to_camera1_and_usb_to_camera2() -> None:
    plan = plan_cameras(
        [_builtin(), _usb(1)],
        [_device(0, 1280, 720), _device(1, 1920, 1080)],
        CameraState(),
    )
    assert plan.ok
    assert plan.mode == "dual"
    assert plan.case == "case2"
    assert [item.role for item in plan.selected] == ["camera1", "camera2"]
    builtin, usb = plan.selected
    assert builtin.kind == BUILTIN
    assert builtin.device.index == 0
    assert usb.kind == USB
    assert usb.device.index == 1
    assert builtin.device.index != usb.device.index


def test_case_b_uses_learned_indexes_when_available() -> None:
    state = CameraState()
    _learn(state, _builtin(), 1)
    _learn(state, _usb(1), 0)
    plan = plan_cameras(
        [_builtin(), _usb(1)],
        [_device(0, 1920, 1080), _device(1, 1280, 720)],
        state,
    )
    assert plan.ok
    assert plan.selected[0].device.index == 1
    assert plan.selected[1].device.index == 0
    assert plan.selected[0].identity_verified is True
    assert plan.selected[1].identity_verified is True


def test_case_b_needs_two_capture_indexes() -> None:
    plan = plan_cameras([_builtin(), _usb(1)], [_device(0)], CameraState())
    assert not plan.ok
    assert "fewer than two" in plan.reason


# -- CASE C: two external USB cameras -------------------------------------
def test_case_c_uses_only_usb_cameras_and_excludes_builtin() -> None:
    plan = plan_cameras(
        [_builtin(), _usb(1), _usb(2)],
        [_device(0), _device(1), _device(2)],
        CameraState(),
    )
    assert plan.ok
    assert plan.mode == "dual"
    assert plan.case == "case3"
    assert len(plan.selected) == 2
    selected_names = {item.name for item in plan.selected}
    assert "HP TrueVision HD Camera" not in selected_names
    # Without a learned index the two USB capture slots cannot be named, but
    # they are never labelled built-in.
    assert all(item.kind in {USB, UNKNOWN} for item in plan.selected)
    assert any("verify names" in note for note in plan.notes)
    assert plan.excluded and plan.excluded[0]["kind"] == BUILTIN


def test_case_c_skips_learned_builtin_index() -> None:
    state = CameraState()
    _learn(state, _builtin(), 0)
    plan = plan_cameras(
        [_builtin(), _usb(1), _usb(2)],
        [_device(0), _device(1), _device(2)],
        state,
    )
    assert plan.ok
    assert {item.device.index for item in plan.selected} == {1, 2}


def test_case_c_never_selects_the_same_index_twice() -> None:
    state = CameraState()
    _learn(state, _usb(1), 1)
    _learn(state, _usb(2), 1, verified=False)
    plan = plan_cameras(
        [_builtin(), _usb(1), _usb(2)],
        [_device(0), _device(1), _device(2)],
        state,
    )
    indexes = [item.device.index for item in plan.selected]
    assert len(indexes) == 2
    assert len(set(indexes)) == 2


def test_case_c_refuses_when_usb_cameras_are_missing() -> None:
    plan = plan_cameras([_builtin(), _usb(1), _usb(2)], [_device(0)], CameraState())
    assert not plan.ok
    assert "USB cameras" in plan.reason
    assert plan.selected == []


# -- iVCam: two virtual iPhones plus the laptop webcam ---------------------
def test_ivcam_name_is_classified_as_ivcam() -> None:
    kind, confidence, reason = classify_camera(_ivcam(1))
    assert kind == IVCAM
    assert confidence >= 0.8
    assert "iVCam" in reason


def test_two_ivcams_select_both_and_exclude_builtin() -> None:
    plan = plan_cameras(
        [_builtin(), _ivcam(1), _ivcam(2)],
        [_device(0), _device(1), _device(2)],
        CameraState(),
    )
    assert plan.ok
    assert plan.mode == "dual"
    assert plan.case == "ivcam"
    assert [item.role for item in plan.selected] == ["camera1", "camera2"]
    assert {item.device.index for item in plan.selected} == {1, 2}
    assert {item.kind for item in plan.selected} == {IVCAM}
    assert "HP TrueVision HD Camera" not in {item.name for item in plan.selected}
    assert plan.excluded and plan.excluded[0]["kind"] == BUILTIN
    assert plan.single is False


def test_one_ivcam_plus_builtin_is_dual_mode() -> None:
    plan = plan_cameras(
        [_builtin(), _ivcam(1)],
        [_device(0), _device(1)],
        CameraState(),
    )
    assert plan.ok and plan.mode == "dual" and plan.case == "case2"
    builtin, ivcam = plan.selected
    assert builtin.kind == BUILTIN and builtin.role == "camera1"
    assert ivcam.kind == IVCAM and ivcam.role == "camera2"
    assert ivcam.device.index == 1
    assert ivcam.name == "e2eSoft iVCam 1"


def test_one_usb_plus_one_ivcam_selects_both_external_cameras() -> None:
    plan = plan_cameras(
        [_usb(1), _ivcam(2)],
        [_device(0), _device(1)],
        CameraState(),
    )
    assert plan.ok and plan.mode == "dual" and plan.case == "case3"
    assert {item.device.index for item in plan.selected} == {0, 1}
    # Which index is the USB camera and which is the iVCam is unbound on a
    # fresh machine, so the kind stays unknown rather than being guessed.
    assert all(item.kind in {USB, IVCAM, UNKNOWN} for item in plan.selected)


def test_excluding_a_rejected_ivcam_identity_replans_to_case2() -> None:
    rejected = _ivcam(2)
    plan = plan_cameras(
        [_builtin(), _ivcam(1), rejected],
        [_device(0), _device(1), _device(2)],
        CameraState(),
        exclude_keys={rejected.key},
    )
    assert plan.ok and plan.case == "case2"
    assert {item.kind for item in plan.selected} == {BUILTIN, IVCAM}


def test_excluding_a_black_index_replans_without_it() -> None:
    plan = plan_cameras(
        [_builtin(), _ivcam(1), _ivcam(2)],
        [_device(0), _device(1), _device(2)],
        CameraState(),
        exclude_indexes={2},
    )
    assert plan.ok and plan.case == "case2"
    assert {item.device.index for item in plan.selected} == {0, 1}


def test_black_placeholder_with_learned_builtin_falls_back_to_builtin_plus_ivcam() -> None:
    # Shape of the real machine: built-in index 0 already verified, three
    # iVCam devices, one of which (index 3, 640x480) is the idle placeholder.
    builtin = _builtin()
    state = CameraState()
    _learn(state, builtin, 0)
    plan = plan_cameras(
        [builtin, _ivcam(1), _ivcam(2), _ivcam(3)],
        [_device(0), _device(1), _device(2), _device(3, 640, 480)],
        state,
        exclude_indexes={2},
    )
    assert plan.ok and plan.case == "case2"
    assert [item.device.index for item in plan.selected] == [0, 1]
    assert plan.selected[0].kind == BUILTIN


def test_rejection_disables_builtin_probe_skip(tmp_path: Path) -> None:
    builtin = _builtin()
    state = CameraState()
    _learn(state, builtin, 0, verified=True)
    state_path = tmp_path / "camera_state.json"
    state.save(state_path)

    calls: list[tuple[int, ...]] = []

    def probe(skip=()):
        calls.append(tuple(skip))
        table = [(0, 1280, 720, "msmf"), (1, 1280, 720, "msmf"), (2, 1280, 720, "msmf")]
        skipped = set(skip)
        return [row for row in table if row[0] not in skipped]

    plan = discover_cameras(
        probe=probe,
        inventory=lambda: [builtin, _ivcam(1), _ivcam(2)],
        state_path=state_path,
        wait_seconds=1.0,
        exclude_indexes=(2,),
        log=None,
    )
    assert calls and calls[0] == ()
    assert plan.ok and plan.case == "case2"
    assert [item.device.index for item in plan.selected] == [0, 1]


# -- iVCam shifts the enumeration: measured control support ------------------
def _controls(devices):
    from dataclasses import replace

    flags = {0: False, 1: False, 2: True, 3: False}
    return [replace(device, controls=flags.get(device.index)) for device in devices]


def _real_machine_inventory() -> list[PnpCamera]:
    """Shape observed on this machine: 3 iVCams + HP built-in at index 2."""
    return [_builtin(), _ivcam(1), _ivcam(2), _ivcam(3)]


def test_ivcam_selection_prefers_virtual_feeds_over_the_hardware_webcam() -> None:
    builtin = _builtin()
    state = CameraState()
    _learn(state, builtin, 0)  # stale: index 0 is really an iVCam feed
    plan = plan_cameras(
        _real_machine_inventory(),
        [
            _device(0, controls=False),
            _device(1, controls=False),
            _device(2, controls=True),  # the laptop webcam
            _device(3, 640, 480, controls=False),  # idle iVCam placeholder
        ],
        state,
    )
    assert plan.ok and plan.case == "ivcam"
    assert [item.device.index for item in plan.selected] == [0, 1]
    assert any("stale built-in index 0" in note for note in plan.notes)
    assert plan.excluded and plan.excluded[0]["index"] == 2


def test_discovery_corrects_the_stale_builtin_binding(tmp_path: Path) -> None:
    builtin = _builtin()
    state = CameraState()
    _learn(state, builtin, 0)
    state_path = tmp_path / "camera_state.json"
    state.save(state_path)

    calls: list[tuple[int, ...]] = []
    table = [
        (0, 1280, 720, "msmf"),
        (1, 1280, 720, "msmf"),
        (2, 1280, 720, "msmf"),
        (3, 640, 480, "msmf"),
    ]

    def probe(skip=()):
        calls.append(tuple(skip))
        skipped = set(skip)
        return [row for row in table if row[0] not in skipped]

    plan = discover_cameras(
        probe=probe,
        inventory=_real_machine_inventory,
        state_path=state_path,
        wait_seconds=1.0,
        log=None,
        controls_probe=_controls,
    )
    # The learned built-in index is re-probed instead of skipped.
    assert calls and calls[0] == ()
    assert plan.ok and plan.case == "ivcam"
    assert [item.device.index for item in plan.selected] == [0, 1]
    reloaded = CameraState.load(state_path)
    assert reloaded.cameras[builtin.key].last_index == 2


# -- persistence and change detection -------------------------------------
def test_state_round_trip_and_verified_builtin_index(tmp_path: Path) -> None:
    builtin = _builtin()
    state = CameraState()
    _learn(state, builtin, 0)
    path = tmp_path / "camera_state.json"
    state.save(path)
    loaded = CameraState.load(path)
    assert loaded.verified_builtin_index() == 0
    entry = loaded.cameras[builtin.key]
    assert entry.name == builtin.name
    assert entry.kind == BUILTIN
    assert entry.verified is True


def test_verification_is_not_downgraded_by_an_inferred_reuse() -> None:
    builtin = _builtin()
    state = CameraState()
    _learn(state, builtin, 0, verified=True)
    # An unverified observation of the same index must keep the known binding.
    plan = plan_cameras([builtin], [_device(0)], state)
    assert plan.selected[0].identity_verified is True
    assert state.verified_builtin_index() == 0


def test_inventory_signature_changes_with_topology() -> None:
    one = inventory_signature([_builtin()])
    two = inventory_signature([_builtin(), _usb(1)])
    assert one != two
    assert inventory_signature(None) == "pnp-unavailable"


def test_discover_returns_without_devices_when_timeout_expires() -> None:
    plan = discover_cameras(
        probe=lambda: [],
        inventory=lambda: [_builtin()],
        wait_seconds=0.01,
        poll_s=0.01,
        log=None,
    )
    assert not plan.ok
    assert plan.mode == "none"


def test_discover_selects_case_b_from_mocked_inventory() -> None:
    plan = discover_cameras(
        probe=lambda: [(0, 1280, 720, "msmf"), (1, 1920, 1080, "msmf")],
        inventory=lambda: [_builtin(), _usb(1)],
        wait_seconds=1.0,
        log=None,
    )
    assert plan.ok
    assert plan.case == "case2"


def test_case_c_discovery_skips_probing_the_verified_builtin(tmp_path: Path) -> None:
    builtin = _builtin()
    state = CameraState()
    _learn(state, builtin, 0, verified=True)
    state_path = tmp_path / "camera_state.json"
    state.save(state_path)

    calls: list[tuple[int, ...]] = []

    def probe(skip=()):
        calls.append(tuple(skip))
        table = [(0, 1280, 720, "msmf"), (1, 1920, 1080, "msmf"), (2, 1920, 1080, "msmf")]
        skipped = set(skip)
        return [row for row in table if row[0] not in skipped]

    plan = discover_cameras(
        probe=probe,
        inventory=lambda: [builtin, _usb(1), _usb(2)],
        state_path=state_path,
        wait_seconds=1.0,
        log=None,
    )
    assert plan.ok and plan.case == "case3"
    assert [item.device.index for item in plan.selected] == [1, 2]
    assert calls and calls[0] == (0,)


def test_case_c_reprobes_without_skip_when_usb_cameras_missing(tmp_path: Path) -> None:
    builtin = _builtin()
    state = CameraState()
    _learn(state, builtin, 0, verified=True)
    state_path = tmp_path / "camera_state.json"
    state.save(state_path)

    calls: list[tuple[int, ...]] = []

    def probe(skip=()):
        calls.append(tuple(skip))
        if skip:
            return [(1, 1920, 1080, "msmf")]
        return [(0, 1280, 720, "msmf"), (1, 1920, 1080, "msmf")]

    plan = discover_cameras(
        probe=probe,
        inventory=lambda: [builtin, _usb(1), _usb(2)],
        state_path=state_path,
        wait_seconds=0.01,
        poll_s=0.01,
        log=None,
        max_probes=1,
    )
    assert calls == [(0,), ()]
    assert not plan.ok


# -- real Windows PnP (hardware test) -------------------------------------
@pytest.mark.skipif(sys.platform != "win32", reason="Windows PnP inventory")
def test_windows_pnp_builtin_classification_real_hardware() -> None:
    from pickleball_ai.automation.camera_selection import enumerate_pnp_cameras

    cameras = enumerate_pnp_cameras(use_cache=False)
    if cameras is None:
        pytest.skip("PowerShell PnP inventory unavailable")
    if not cameras:
        pytest.skip("no camera device present on this machine")
    kinds = {classify_camera(camera)[0] for camera in cameras}
    assert kinds & {BUILTIN, USB}, (
        "expected at least one identifiable camera; got "
        f"{[(c.name, classify_camera(c)[0]) for c in cameras]}"
    )


# -- single-camera diagnostic file session ---------------------------------
def test_single_camera_diagnostic_file_session_reports_undetermined(tmp_path: Path) -> None:
    output = tmp_path / "out"
    command = [
        sys.executable,
        str(ROOT / "main.py"),
        "--video1",
        str(SINGLE_LINE / "camera1.mp4"),
        "--headless",
        "--max-seconds",
        "4",
        "--output-dir",
        str(output),
        "--quiet",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    sessions = list(output.glob("single_line_*"))
    assert len(sessions) == 1
    report = json.loads((sessions[0] / "single_line_report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "file-single-diagnostic"
    assert report["official_ruling"] == "UNDETERMINED"
    states = [entry["state"] for entry in report["state_machine"]["history"]]
    assert "SINGLE_CAMERA_DIAGNOSTIC" in states
    assert "RUNNING" in states
    assert report["diagnostic"]["diagnostic_mode"] is True
    assert report["diagnostic"]["performance"]["frames_seen"] > 20
    assert report["diagnostic"]["performance"]["detections"] >= 0
    for decision in report["decisions"]:
        assert decision["ruling"]["official"] == "UNDETERMINED"
        assert decision["ruling"]["single_camera"] is True
    assert report["camera"]["name"] == "camera1.mp4"

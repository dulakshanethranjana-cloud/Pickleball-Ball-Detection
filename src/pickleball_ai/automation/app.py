"""Automatic two-camera single-line referee orchestration.

One entry point (``python main.py``) runs the whole startup sequence:

WAITING_FOR_CAMERAS -> CAMERA_DISCOVERY -> CAMERA_INITIALIZATION ->
CAMERA_VALIDATION -> SYNCHRONIZATION -> AUTOMATIC_CALIBRATION ->
LINE_DETECTION -> GEOMETRY_VALIDATION -> READY -> RUNNING

The existing ball detector, bounce detector, fusion, evidence writer and
slow-motion replay are reused untouched.  This layer adds camera automation,
software sync measurement, target-line selection, a single-line ruling pass and
an audit report.  Rulings are never produced unless every gate passed.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from ..calibration.camera_calibration import CameraIntrinsics
from ..calibration.court_calibration import CourtCalibration
from ..camera.camera_manager import CameraSpec
from ..camera.feed_validation import FeedCheck, PairCheck, evaluate_frames, validate_feed, validate_pair
from ..config import load_config
from ..geometry.monocular_contact import monocular_contact
from ..live_dual_cli import DualLiveLineCaller
from ..processing.dual_camera_processor import DualCameraProcessor
from .cameras import (
    CameraDevice,
    frames_look_identical,
    probe_devices,
)
from .camera_selection import (
    CameraPlan,
    PnpCamera,
    classify_camera,
    discover_cameras,
    enumerate_pnp_cameras,
    inventory_signature,
)
from .single_camera import DIAGNOSTIC_REASON, SingleCameraDiagnostic
from .correspondence import (
    CorrespondenceFit,
    fit_camera_correspondence,
    symmetries,
)
from .court_reference import CalibrationAttempt, auto_calibrate
from .line_calibration import (
    LineCalibrationAttempt,
    auto_calibrate_from_line,
    physical_requirements,
)
from .line_detection import (
    JointLineSelection,
    LineSelection,
    select_joint_target_lines,
)
from .ruling import (
    CameraRuling,
    FusedRuling,
    classify_distance,
    contact_uncertainty_ft,
    fuse_camera_rulings,
    stereo_fused_ruling,
)
from .state import AppState, StateMachine
from .sync import SyncMonitor, SyncReport, required_sync_tolerance_s, sync_gate

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_CONFIG = 2
EXIT_CALIBRATION = 3
EXIT_LINE = 4
EXIT_CAMERAS = 5
EXIT_SYNC = 6
EXIT_RESTART = 7


@dataclass
class CameraGate:
    camera_id: str
    device: Optional[CameraDevice] = None
    source: object = None
    frames: list[np.ndarray] = field(default_factory=list)
    measured_fps: float = float("nan")
    actual_size: tuple[int, int] = (0, 0)
    calibration: Optional[CourtCalibration] = None
    calibration_source: str = "none"
    calibration_reason: str = ""
    line_selection: Optional[LineSelection] = None
    intrinsics: Optional[CameraIntrinsics] = None
    name: str = ""
    kind: str = "unknown"
    identity: Optional[PnpCamera] = None
    identity_verified: bool = False


@dataclass
class DecisionRecord:
    event_id: int
    timestamp: float
    timestamp_text: str
    fused: FusedRuling
    correspondence_note: str = ""

    def as_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "timestamp_text": self.timestamp_text,
            "ruling": self.fused.as_dict(),
            "correspondence": self.correspondence_note,
        }


def _build_parser(project_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Automatic two-camera single-line pickleball referee. Connect two "
            "USB cameras and launch; discovery, sync measurement, line "
            "detection, calibration and IN/OUT/ON LINE rulings are automatic."
        ),
    )
    parser.add_argument(
        "--config",
        default=str(project_root / "config" / "settings.yaml"),
        help="settings file (default: config/settings.yaml)",
    )
    parser.add_argument("--camera1", type=int, help="debug: force camera 1 device index")
    parser.add_argument("--camera2", type=int, help="debug: force camera 2 device index")
    parser.add_argument("--video1", help="debug: camera 1 recorded video file")
    parser.add_argument("--video2", help="debug: camera 2 recorded video file")
    parser.add_argument("--cal1", help="optional known calibration for camera 1")
    parser.add_argument("--cal2", help="optional known calibration for camera 2")
    parser.add_argument(
        "--min-line-support",
        type=float,
        default=0.50,
        help="minimum white-paint support to accept a target line (default 0.50)",
    )
    parser.add_argument(
        "--max-line-offset-px",
        type=float,
        default=3.0,
        help="reject a target line whose calibrated position is this far from the paint",
    )
    parser.add_argument(
        "--stereo-consistency-ft",
        type=float,
        default=2.0,
        help="max gap between the 3-D contact and each single-view contact",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        help="stop after N seconds (media time for files, wall clock for live)",
    )
    parser.add_argument("--headless", action="store_true", help="no OpenCV windows")
    parser.add_argument("--record", help="write the annotated dual-feed video here")
    parser.add_argument("--output-dir", help="directory for the session and report")
    parser.add_argument("--wait-seconds",
        type=float,
        default=0.0,
        help="how long to wait for two cameras before giving up (0 = forever)",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="debug: probe and print capture devices, then exit",
    )
    parser.add_argument("--quiet", action="store_true", help="less console output")
    parser.add_argument("--debug", action="store_true", help="full tracebacks")
    return parser


def _open_capture(source, backend: str = "auto") -> Optional[cv2.VideoCapture]:
    if isinstance(source, int):
        backend_flag = 0
        if backend == "dshow" or (backend == "auto" and hasattr(cv2, "CAP_DSHOW")):
            backend_flag = getattr(cv2, "CAP_DSHOW", 0)
        elif backend == "msmf":
            backend_flag = getattr(cv2, "CAP_MSMF", 0)
        cap = cv2.VideoCapture(int(source), backend_flag) if backend_flag else cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def _grab(cap: cv2.VideoCapture, count: int, skip: int = 0) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for _ in range(skip):
        cap.grab()
    for _ in range(count):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    return frames


def _open_and_grab(
    source, width: int, height: int, fps: int, count: int
) -> tuple[Optional[cv2.VideoCapture], list[np.ndarray], float]:
    cap = _open_capture(source)
    if cap is None:
        return None, [], float("nan")
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_FPS, int(fps))
    started = time.monotonic()
    frames = _grab(cap, count)
    elapsed = time.monotonic() - started
    measured = (len(frames) / elapsed) if elapsed > 0 else float("nan")
    return cap, frames, measured


def _load_calibration(path: str | Path) -> CourtCalibration:
    return CourtCalibration.load(path)


def _format_ruling(record: DecisionRecord) -> str:
    fused = record.fused
    return (
        f"  event {record.event_id:>2}  t={record.timestamp:6.2f}s  "
        f"{fused.label:<9} official={fused.official:<4}  {fused.reason}"
    )


def _kind_text(kind: str) -> str:
    return {"builtin": "built-in", "usb": "usb", "ivcam": "iVCam"}.get(kind, kind)


class SingleLineApp:
    def __init__(self, args: argparse.Namespace, project_root: Path) -> None:
        self.args = args
        self.root = project_root
        self.log = (lambda message: None) if args.quiet else print
        self.machine = StateMachine(log=self.log)
        self.cameras: dict[str, CameraGate] = {
            "camera1": CameraGate("camera1"),
            "camera2": CameraGate("camera2"),
        }
        self.sync_report: Optional[SyncReport] = None
        self.correspondence: Optional[CorrespondenceFit] = None
        self.joint_line: Optional[JointLineSelection] = None
        self.records: list[DecisionRecord] = []
        self.config = None
        self.session_dir: Optional[Path] = None
        self.session_id = datetime.now().strftime("single_line_%Y%m%d_%H%M%S")
        self.limitations: list[str] = []
        self.file_mode = False
        self._caps: dict[str, cv2.VideoCapture] = {}
        self.camera_mode = "dual"
        self.plan: Optional[CameraPlan] = None
        self.single_result = None
        self.state_path = self.root / "output" / "camera_state.json"

    # -- setup -------------------------------------------------------------
    def _load_config(self) -> int:
        config_path = Path(self.args.config)
        if not config_path.is_absolute():
            config_path = (self.root / config_path).resolve()
        if not config_path.exists():
            print(f"[error] settings file not found: {config_path}")
            return EXIT_CONFIG
        try:
            self.config = load_config(config_path, project_root=self.root)
        except Exception as exc:
            print(f"[error] could not load settings: {exc}")
            return EXIT_CONFIG
        base = Path(self.args.output_dir) if self.args.output_dir else self.config.output_dir
        self.session_dir = (Path(base) / self.session_id).resolve()
        self.session_dir.mkdir(parents=True, exist_ok=True)
        if self.args.quiet:
            self.config.processing.quiet = True
        return EXIT_OK

    @property
    def active_ids(self) -> tuple[str, ...]:
        return ("camera1",) if self.camera_mode == "single" else ("camera1", "camera2")

    def _config_signature(self) -> str:
        return inventory_signature(enumerate_pnp_cameras())

    def _resolve_sources(self) -> int:
        args = self.args
        self.file_mode = bool(args.video1 or args.video2)
        if self.file_mode:
            if bool(args.video1) != bool(args.video2):
                if not args.video1:
                    print("[error] --video2 alone cannot start a session; give both files")
                    return EXIT_CONFIG
                resolved = Path(args.video1).resolve()
                if not resolved.exists():
                    print(f"[error] video not found: {resolved}")
                    return EXIT_CONFIG
                self.camera_mode = "single"
                self.cameras["camera1"].source = str(resolved)
                self.cameras["camera1"].name = resolved.name
                self.config.cameras["camera1"].source = str(resolved)
                self.config.cameras["camera1"].loop = False
                self.machine.transition(
                    AppState.CAMERA_DISCOVERY, "single recorded video diagnostic mode"
                )
                print("=" * 72)
                print("SINGLE-CAMERA DIAGNOSTIC MODE (recorded file)")
                print("Official line rulings are UNDETERMINED.")
                print("=" * 72)
                return EXIT_OK
            for cid, path in (("camera1", args.video1), ("camera2", args.video2)):
                resolved = Path(path).resolve()
                if not resolved.exists():
                    print(f"[error] video not found: {resolved}")
                    return EXIT_CONFIG
                self.cameras[cid].source = str(resolved)
                self.cameras[cid].name = resolved.name
                self.config.cameras[cid].source = str(resolved)
                self.config.cameras[cid].loop = False
            self.machine.transition(AppState.CAMERA_DISCOVERY, "recorded video mode")
            return EXIT_OK

        self.machine.transition(AppState.CAMERA_DISCOVERY, "enumerating cameras")
        print("[info] scanning for the built-in webcam and external cameras ...")
        plan = self._discover_valid_plan()
        self.plan = plan
        if plan is None:
            print(
                "CAMERA SELECTION FAILED: no camera produced a valid live feed "
                "(a device that opens but delivers black or frozen frames is rejected)"
            )
            return EXIT_CAMERAS
        if not plan.ok:
            print(f"CAMERA SELECTION FAILED: {plan.reason}")
            for item in plan.detected:
                print(f"  detected: {item['name']} ({item['kind']}) status={item['status']}")
            for note in plan.notes:
                print(f"  note: {note}")
            return EXIT_CAMERAS

        self.camera_mode = "single" if plan.single else "dual"
        for item in plan.detected:
            print(
                f"[camera] detected: {item['name']} "
                f"({_kind_text(item['kind'])}, {item['kind_reason']})"
            )
        for item in plan.excluded:
            suffix = "" if item.get("index") is None else f" (capture index {item['index']})"
            print(
                f"[camera] excluded: {item['name']} ({_kind_text(item['kind'])}){suffix}"
                f" - {item['reason']}"
            )
        for selected in plan.selected:
            gate = self.cameras[selected.role]
            gate.device = selected.device
            gate.source = selected.device.index
            gate.name = selected.name
            gate.kind = selected.kind
            gate.identity = selected.identity
            gate.identity_verified = selected.identity_verified
            cfg = self.config.cameras[selected.role]
            cfg.source = selected.device.index
            if selected.device.width > 0:
                cfg.width = selected.device.width
            if selected.device.height > 0:
                cfg.height = selected.device.height
            print(
                f"[camera] selected {selected.role}: {selected.label} "
                f"index={selected.device.index} {selected.device.width}x{selected.device.height}"
            )
        for note in plan.notes:
            print(f"[camera] note: {note}")
            if note not in self.limitations:
                self.limitations.append(note)
        if plan.single:
            print("=" * 72)
            print("SINGLE-CAMERA DIAGNOSTIC MODE")
            print("Official line rulings are UNDETERMINED: two independent camera")
            print("views are required for an official call. The feed and detection")
            print("status are shown for diagnostics only.")
            print("=" * 72)
        else:
            print(f"[camera] dual-camera mode ({plan.case}): {plan.reason}")
        return EXIT_OK

    # -- selection-time feed validation ------------------------------------
    def _discover_valid_plan(self) -> Optional[CameraPlan]:
        """Discover cameras and reject any planned feed that is not live-valid.

        A rejected feed is excluded by PnP identity *and* capture index, then
        selection runs again, so the system never substitutes an unrelated
        camera and never starts a two-camera ruling on a black or frozen feed.
        """
        args = self.args
        forced = args.camera1 is not None or args.camera2 is not None
        excluded_keys: set[str] = set()
        excluded_indexes: set[int] = set()
        last: Optional[CameraPlan] = None
        for attempt in range(1, 4):
            plan = discover_cameras(
                wait_seconds=float(args.wait_seconds or 0.0),
                log=self.log,
                state_path=self.state_path,
                overrides=(args.camera1, args.camera2),
                exclude_keys=tuple(excluded_keys),
                exclude_indexes=tuple(excluded_indexes),
            )
            last = plan
            if not plan.ok:
                return plan
            valid, rejected = self._preflight_plan(plan)
            if valid:
                return plan
            if forced:
                print("[camera] forced indexes failed feed validation; not substituting")
                return None
            if not rejected:
                return None
            for selected, check in rejected:
                print(
                    f"[camera] rejected {selected.role} {selected.label} "
                    f"(index {selected.device.index}): {check.reason}"
                )
                if selected.identity is not None:
                    excluded_keys.add(selected.identity.key)
                excluded_indexes.add(selected.device.index)
            if attempt < 3:
                print(f"[camera] re-selecting cameras (attempt {attempt + 1}/3)")
        return None

    def _preflight_plan(
        self, plan: CameraPlan
    ) -> tuple[bool, list[tuple[object, FeedCheck]]]:
        cfgs = self.config.cameras
        if plan.single:
            selected = plan.selected[0]
            cfg = cfgs[selected.role]
            check = validate_feed(
                selected.device.index,
                width=selected.device.width or cfg.width,
                height=selected.device.height or cfg.height,
                fps=cfg.fps,
                backend=cfg.backend,
            )
            self._print_feed_check(selected, check)
            return check.ok, ([] if check.ok else [(selected, check)])
        first, second = plan.selected[0], plan.selected[1]
        cfg1 = cfgs[first.role]
        pair = validate_pair(
            first.device.index,
            second.device.index,
            fps=cfg1.fps,
            backend=cfg1.backend,
        )
        self._print_feed_check(first, pair.first)
        self._print_feed_check(second, pair.second)
        if pair.duplicate:
            print(f"[camera] rejected duplicate feeds: {pair.duplicate_reason}")
        rejected: list[tuple[object, FeedCheck]] = []
        if not pair.first.ok:
            rejected.append((first, pair.first))
        if not pair.second.ok:
            rejected.append((second, pair.second))
        elif pair.duplicate:
            reason = pair.duplicate_reason or "duplicate feed"
            rejected.append((second, FeedCheck(second.device.index, False, reason)))
        valid = not rejected
        return valid, rejected

    @staticmethod
    def _print_feed_check(selected, check: FeedCheck) -> None:
        if check.ok:
            print(
                f"[camera] feed check {selected.role} ({selected.label}): valid "
                f"{check.width}x{check.height} frames={check.frames} "
                f"luma={check.mean_luma:.1f}"
            )
        else:
            print(f"[camera] feed check {selected.role} ({selected.label}): {check.reason}")

    # -- camera init / validation -----------------------------------------
    def _initialize_cameras(self) -> int:
        self.machine.transition(AppState.CAMERA_INITIALIZATION)
        cfg = self.config.cameras
        for cid in self.active_ids:
            gate = self.cameras[cid]
            frames: list[np.ndarray] = []
            measured = float("nan")
            cap = None
            for attempt in range(3):
                cap, frames, measured = _open_and_grab(
                    gate.source,
                    cfg[cid].width,
                    cfg[cid].height,
                    cfg[cid].fps,
                    count=12 if not self.file_mode else 12,
                )
                if cap is not None and frames:
                    break
                if cap is not None:
                    cap.release()
                if attempt < 2:
                    self.machine.transition(
                        AppState.RECOVERING, f"{cid} open attempt {attempt + 1} failed"
                    )
                    time.sleep(1.0)
                    self.machine.transition(AppState.CAMERA_INITIALIZATION, f"{cid} retry")
            if cap is None or not frames:
                message = f"CAMERA INITIALIZATION FAILED: {cid} could not deliver frames"
                print(message)
                self.machine.fail(message)
                return EXIT_CAMERAS
            if self.file_mode:
                measured = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            height, width = frames[-1].shape[:2]
            gate.frames = frames
            gate.measured_fps = measured
            gate.actual_size = (int(width), int(height))
            print(
                f"[camera] {cid}: {width}x{height} "
                f"capture~{measured:.1f} fps"
                + (" (files: nominal)" if self.file_mode else "")
            )
            if self.file_mode:
                cap.release()
            else:
                # Keep the device open through validation and sync measurement;
                # reopening USB cameras repeatedly is slow and fragile.
                self._caps[cid] = cap
        return EXIT_OK

    def _validate_cameras(self) -> int:
        self.machine.transition(AppState.CAMERA_VALIDATION)
        if self.file_mode:
            if self.camera_mode == "single":
                print("[camera] recorded mode: single file accepted for diagnostics")
                self.machine.transition(
                    AppState.SINGLE_CAMERA_DIAGNOSTIC,
                    "one recorded view; official rulings are UNDETERMINED",
                )
                return EXIT_OK
            print("[camera] recorded mode: two independent files accepted")
            return EXIT_OK
        for cid in self.active_ids:
            if cid not in self._caps:
                cap = _open_capture(self.cameras[cid].source)
                if cap is None:
                    message = f"CAMERA VALIDATION FAILED: {cid} could not be reopened"
                    print(message)
                    self.machine.fail(message)
                    return EXIT_CAMERAS
                self._caps[cid] = cap
        for cid in self.active_ids:
            check = evaluate_frames(self.cameras[cid].frames)
            if not check.ok:
                message = f"CAMERA VALIDATION FAILED: {cid} {check.reason}"
                print(message)
                self.machine.fail(message)
                self._release_captures()
                return EXIT_CAMERAS
            print(
                f"[camera] validation {cid}: {check.width}x{check.height} "
                f"frames={check.frames} luma={check.mean_luma:.1f}"
            )
        if self.camera_mode == "single":
            frame = _grab(self._caps["camera1"], 1)
            if not frame:
                message = "CAMERA VALIDATION FAILED: the only camera delivered no frame"
                print(message)
                self.machine.fail(message)
                return EXIT_CAMERAS
            self.machine.transition(
                AppState.SINGLE_CAMERA_DIAGNOSTIC,
                "one camera available; official rulings are UNDETERMINED",
            )
            return EXIT_OK
        duplicate = False
        for _ in range(5):
            frames1 = _grab(self._caps["camera1"], 1)
            frames2 = _grab(self._caps["camera2"], 1)
            if frames1 and frames2 and frames_look_identical(frames1[0], frames2[0]):
                duplicate = True
                break
        if duplicate:
            message = (
                "CAMERA VALIDATION FAILED: both capture references observe the "
                "same physical view; refusing to treat one camera as two"
            )
            print(message)
            self.machine.fail(message)
            self._release_captures()
            return EXIT_CAMERAS
        return EXIT_OK

    # -- synchronization ---------------------------------------------------
    def _release_captures(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()

    def _sync_requirement(self) -> tuple[float, str]:
        """Derived (speed, accuracy) pairing tolerance carried into rulings."""
        line_width = float(self.config.court.line_width_ft)
        accuracy = 0.5 * line_width
        design_speed = 45.0
        required = required_sync_tolerance_s(design_speed, accuracy)
        derivation = (
            f"design ball speed {design_speed:.0f} ft/s, required contact accuracy "
            f"{accuracy * 12:.1f} in -> {required * 1000:.1f} ms pairing"
        )
        return required, derivation

    def _measure_sync(self) -> int:
        self.machine.transition(AppState.SYNCHRONIZATION)
        tolerance = float(self.config.decision.max_sync_gap_s)
        ruling_tolerance, derivation = self._sync_requirement()
        if self.file_mode:
            self.sync_report = SyncReport.shared_timeline(
                tolerance, ruling_tolerance_s=ruling_tolerance, derivation=derivation
            )
            print(f"[sync] {self.sync_report.reason}")
            print(f"[sync] derived ruling tolerance: {derivation}")
            return EXIT_OK
        cap1 = self._caps.get("camera1") or _open_capture(self.cameras["camera1"].source)
        cap2 = self._caps.get("camera2") or _open_capture(self.cameras["camera2"].source)
        if cap1 is None or cap2 is None:
            print("[sync] could not reopen cameras for sync measurement")
            self.machine.fail("camera reopen failed during sync measurement")
            return EXIT_SYNC
        monitor = SyncMonitor(
            tolerance_s=tolerance,
            min_pairs=8,
            ruling_tolerance_s=ruling_tolerance,
            derivation=derivation,
        )
        try:
            if not _grab(cap1, 5) or not _grab(cap2, 5):
                print("[sync] no frames while measuring pairing")
                self.machine.fail("no frames during sync measurement")
                return EXIT_SYNC
            for _ in range(20):
                if not cap1.grab():
                    break
                ts1 = time.monotonic()
                if not cap2.grab():
                    break
                ts2 = time.monotonic()
                monitor.observe(ts1, ts2)
        finally:
            self._release_captures()
        report = monitor.report(source="software pairing (sequential grab timestamps)")
        self.sync_report = report
        print(
            f"[sync] pairs={report.pairs} median={report.median_skew_s * 1000:.0f} ms "
            f"p95={report.p95_skew_s * 1000:.0f} ms tol={tolerance * 1000:.0f} ms"
        )
        print(f"[sync] derived ruling tolerance: {derivation}")
        if not report.ok:
            print(f"SYNCHRONIZATION REJECTED: {report.reason}")
            self.limitations.append(f"sync rejected: {report.reason}")
            self.machine.fail(report.reason)
            return EXIT_SYNC
        self.limitations.append(
            "sync is measured from software pairing timestamps, not hardware sync"
        )
        if not report.ruling_ok:
            self.limitations.append(
                (
                    f"software pairing p95 {report.p95_skew_s * 1000:.1f} ms exceeds the "
                    f"derived ruling tolerance {report.ruling_tolerance_s * 1000:.1f} ms; "
                    "near-line events carry this skew in their uncertainty and may "
                    "resolve to UNCERTAIN"
                )
            )
        return EXIT_OK

    # -- calibration -------------------------------------------------------
    def _calibrate(self) -> int:
        self.machine.transition(AppState.AUTOMATIC_CALIBRATION)
        court = self.config.court_spec()
        overrides = {"camera1": self.args.cal1, "camera2": self.args.cal2}
        for cid, gate in self.cameras.items():
            intrinsic_path = self.config.cameras[cid].intrinsics
            intrinsics = None
            if intrinsic_path:
                try:
                    intrinsics = CameraIntrinsics.load(intrinsic_path)
                    gate.intrinsics = intrinsics
                except Exception as exc:
                    print(f"[calibration] {cid}: ignored intrinsics ({exc})")
            override = overrides[cid]
            if override:
                try:
                    calibration = _load_calibration(override)
                except Exception as exc:
                    print(f"[calibration] {cid}: could not load {override}: {exc}")
                    return EXIT_CALIBRATION
                gate.calibration = calibration
                gate.calibration_source = f"file:{override}"
                gate.calibration_reason = "loaded from --cal"
                self.config.cameras[cid].calibration = str(Path(override).resolve())
                print(f"[calibration] {cid}: loaded {override}")
                continue
            attempt: CalibrationAttempt = auto_calibrate(
                gate.frames,
                court,
                name=cid,
                intrinsics=intrinsics,
                min_score=float(self.config.court.auto_min_score),
            )
            if not attempt.ok or attempt.calibration is None:
                print(
                    f"[calibration] {cid}: full-court detection failed - {attempt.reason}"
                )
                mount = getattr(self.config.cameras[cid], "mount_height_ft", None)
                line_attempt: LineCalibrationAttempt = auto_calibrate_from_line(
                    gate.frames[len(gate.frames) // 2],
                    gate.intrinsics,
                    court,
                    None if mount is None else float(mount),
                    name=cid,
                    ball_radius_ft=float(self.config.court.ball_radius_ft),
                )
                if gate.intrinsics is None:
                    line_attempt = LineCalibrationAttempt(
                        None,
                        "single-line calibration needs pinhole intrinsics "
                        "(cameras.<id>.intrinsics); missing physical information",
                        line_attempt.paint,
                    )
                if not line_attempt.ok or line_attempt.calibration is None:
                    print(
                        f"[calibration] {cid}: AUTOMATIC CALIBRATION FAILED - "
                        f"{line_attempt.reason}"
                    )
                    self.limitations.append(
                        f"{cid} auto-calibration failed: {attempt.reason}; "
                        f"single-line fallback: {line_attempt.reason}"
                    )
                    self.limitations.extend(
                        f"single-line calibration requires: {item}"
                        for item in physical_requirements()
                    )
                    return EXIT_CALIBRATION
                attempt = CalibrationAttempt(
                    calibration=line_attempt.calibration,
                    reason=line_attempt.reason,
                    frames_tried=1,
                    best_score=line_attempt.paint.support if line_attempt.paint else 0.0,
                )
            gate.calibration = attempt.calibration
            gate.calibration_source = attempt.calibration.source
            gate.calibration_reason = attempt.reason
            path = self.session_dir / f"auto_calibration_{cid}.json"
            attempt.calibration.save(path)
            self.config.cameras[cid].calibration = str(path)
            print(
                f"[calibration] {cid}: {attempt.reason} "
                f"(saved to {path.name})"
            )
        return EXIT_OK

    # -- target line -------------------------------------------------------
    def _select_lines(self) -> int:
        self.machine.transition(AppState.LINE_DETECTION)
        court = self.config.court_spec()
        joint = select_joint_target_lines(
            self.cameras["camera1"].calibration,
            self.cameras["camera1"].frames,
            self.cameras["camera2"].calibration,
            self.cameras["camera2"].frames,
            court,
            min_support=float(self.args.min_line_support),
            max_paint_offset_px=float(self.args.max_line_offset_px),
        )
        self.joint_line = joint
        targets = {"camera1": joint.target_a, "camera2": joint.target_b}
        candidates = {"camera1": joint.candidates_a, "camera2": joint.candidates_b}
        for cid, gate in self.cameras.items():
            target = targets[cid]
            if target is None:
                gate.line_selection = LineSelection(None, tuple(candidates[cid]), True, joint.reason)
            else:
                gate.line_selection = LineSelection(
                    target, tuple(candidates[cid]), joint.ambiguous, joint.reason
                )
        if not joint.ok:
            print(f"TARGET_LINE_UNCERTAIN - {joint.reason}")
            for cid in ("camera1", "camera2"):
                for candidate in candidates[cid]:
                    print(
                        f"  {cid} candidate {candidate.name:<14} "
                        f"quality={candidate.quality:.2f} coverage={candidate.support:.2f} "
                        f"centre={candidate.centre_distance:.2f} "
                        f"offset={candidate.offset_px:.1f}px "
                        f"viable={candidate.viable}"
                        + (f" rejected: {candidate.rejection}" if candidate.rejection else "")
                    )
            self.limitations.append(joint.reason)
            return EXIT_LINE
        print(f"[line] {joint.reason}")
        return EXIT_OK

    def _validate_geometry(self) -> int:
        self.machine.transition(AppState.GEOMETRY_VALIDATION)
        assert self.sync_report is not None
        if not self.sync_report.ok:
            print("GEOMETRY INVALID: synchronization is not within tolerance")
            self.machine.fail("sync not ok at geometry validation")
            return EXIT_SYNC
        for cid, gate in self.cameras.items():
            assert gate.calibration is not None and gate.line_selection is not None
            if not np.isfinite(gate.calibration.reprojection_error_ft):
                print(f"GEOMETRY INVALID: {cid} reprojection error is not finite")
                self.machine.fail(f"{cid} reprojection error not finite")
                return EXIT_CALIBRATION
        print("[geometry] calibration and sync gates passed")
        return EXIT_OK

    # -- single-camera diagnostic ------------------------------------------
    def _run_single_diagnostic(self) -> int:
        gate = self.cameras["camera1"]
        cfg = self.config.cameras["camera1"]
        self._release_captures()
        spec = CameraSpec(
            camera_id="camera1",
            source=gate.source,
            width=cfg.width,
            height=cfg.height,
            fps=cfg.fps,
            backend=cfg.backend,
            loop=cfg.loop,
            time_offset_s=cfg.time_offset_s,
        )
        watch = None
        if self.plan is not None and self.plan.signature and self.plan.signature != "pnp-unavailable":
            watch = self._config_signature
        print(
            f"[status] SINGLE-CAMERA DIAGNOSTIC MODE: {gate.name} ({_kind_text(gate.kind)}), "
            f"index {gate.source}, official rulings UNDETERMINED"
        )
        self.machine.transition(AppState.RUNNING, "single-camera diagnostic session")
        runner = SingleCameraDiagnostic(
            self.config,
            spec,
            camera_name=gate.name,
            camera_kind=gate.kind,
            headless=bool(self.args.headless),
            display_width=1280,
            record_path=self.args.record,
            verbose=not self.args.quiet,
            config_watch=watch,
            session_dir=self.session_dir,
        )
        result = runner.run(max_seconds=float(self.args.max_seconds or 0.0))
        self.single_result = result
        for event in result.events:
            fused = FusedRuling(
                "UNDETERMINED",
                "UNDETERMINED",
                DIAGNOSTIC_REASON,
                single_camera=True,
            )
            self.records.append(
                DecisionRecord(
                    event_id=len(self.records) + 1,
                    timestamp=event.timestamp,
                    timestamp_text=f"{event.timestamp:.2f}s",
                    fused=fused,
                    correspondence_note="single-camera diagnostic mode",
                )
            )
        elapsed = result.duration_s
        self.limitations.append(DIAGNOSTIC_REASON)
        self.limitations.append(
            "single-camera diagnostic sessions never calibrate a court line and "
            "never issue IN/OUT/ON LINE rulings"
        )
        self._write_single_report(result, elapsed)
        self._print_records()
        if result.config_changed:
            return EXIT_RESTART
        return EXIT_OK if result.exit_code == 0 else EXIT_RUNTIME

    def _write_single_report(self, result, elapsed: float) -> None:
        if self.session_dir is None:
            return
        gate = self.cameras["camera1"]
        report = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "mode": "file-single-diagnostic" if self.file_mode else "live-single-diagnostic",
            "camera_mode": "single-diagnostic",
            "session_id": self.session_id,
            "official_ruling": "UNDETERMINED",
            "state_machine": self.machine.as_dict(),
            "camera_selection": None if self.plan is None else self.plan.as_dict(),
            "camera": {
                "role": "camera1",
                "name": gate.name,
                "kind": gate.kind,
                "device": None if gate.device is None else gate.device.describe(),
                "index": None if gate.device is None else gate.device.index,
                "identity_verified": gate.identity_verified,
                "actual_size": gate.actual_size,
                "measured_fps": round(gate.measured_fps, 2),
            },
            "diagnostic": result.as_dict(),
            "ruling_policy": (
                "A single camera is diagnostic only. Official IN/OUT/ON LINE "
                "rulings always require two independently calibrated views; this "
                "session reports UNDETERMINED."
            ),
            "performance": {
                "wall_seconds": round(result.duration_s, 2),
                "frames_seen": result.frames_seen,
                "decisions": len(self.records),
            },
            "decisions": [record.as_dict() for record in self.records],
            "limitations": self.limitations,
        }
        path = self.session_dir / "single_line_report.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[report] {path}")

    # -- session -----------------------------------------------------------
    def _run_session(self) -> int:
        self.machine.transition(AppState.READY, "all gates passed")
        assert self.sync_report is not None
        for cid, gate in self.cameras.items():
            target = gate.line_selection.target if gate.line_selection else None
            print(
                f"[status] {cid}: {gate.actual_size[0]}x{gate.actual_size[1]} "
                f"~{gate.measured_fps:.1f} fps | calibration={gate.calibration_source} "
                f"| target={None if target is None else target.name}"
                f" (paint {0.0 if target is None else target.support:.2f})"
            )
        print(
            f"[status] sync: p95={self.sync_report.p95_skew_s * 1000:.0f} ms "
            f"pairing tol={self.sync_report.tolerance_s * 1000:.0f} ms "
            f"ruling tol={self.sync_report.ruling_tolerance_s * 1000:.1f} ms "
            f"({self.sync_report.source})"
        )
        if self.joint_line is not None:
            print(f"[status] target line: {self.joint_line.reason}")
        caller = DualLiveLineCaller(
            self.config,
            output_dir=str(self.session_dir.parent),
            session_id=self.session_id,
            headless=bool(self.args.headless),
            record_path=self.args.record,
            verbose=not self.args.quiet,
            camera_names={cid: gate.name for cid, gate in self.cameras.items()},
            config_watch=None if self.plan is None or self.plan.signature in ("", "pnp-unavailable") else self._config_signature,
        )
        self.caller = caller
        self.machine.transition(AppState.RUNNING)
        started = time.monotonic()
        code = caller.run(max_seconds=float(self.args.max_seconds or 0.0))
        elapsed = time.monotonic() - started
        summary_cameras = (caller.summary or {}).get("cameras", {})
        frames = {
            cid: int(summary_cameras.get(cid, {}).get("frames_seen", 0))
            for cid in ("camera1", "camera2")
        }
        print(
            f"[performance] wall={elapsed:.1f}s frames={frames} "
            f"decisions={len(caller.decisions)}"
        )
        self.records = self._annotate_decisions(caller)
        config_changed = bool(getattr(caller, "config_changed", False))
        if config_changed:
            self.limitations.append(
                "camera configuration changed during the session; the feed was "
                "released and discovery restarted"
            )
        self._write_report(caller, elapsed, frames)
        self._print_records()
        if config_changed:
            return EXIT_RESTART
        return EXIT_OK if code == 0 else EXIT_RUNTIME

    # -- ruling ------------------------------------------------------------
    def _annotate_decisions(self, caller: DualCameraProcessor) -> list[DecisionRecord]:
        court = self.config.court_spec()
        target1 = self.cameras["camera1"].line_selection.target
        target2 = self.cameras["camera2"].line_selection.target
        cal1 = self.cameras["camera1"].calibration
        cal2 = self.cameras["camera2"].calibration
        assert target1 and target2 and cal1 and cal2 and self.sync_report
        skew = self.sync_report.p95_skew_s if np.isfinite(self.sync_report.p95_skew_s) else 0.0
        line_width = court.line_width_ft

        paired_a: list[tuple[float, float]] = []
        paired_b: list[tuple[float, float]] = []
        for decision in caller.decisions:
            points = self._camera_points(decision)
            if "camera1" in points and "camera2" in points:
                paired_a.append(points["camera1"][0])
                paired_b.append(points["camera2"][0])
        self.correspondence = fit_camera_correspondence(
            paired_a, paired_b, court.width_ft, court.length_ft
        )
        print(f"[correspondence] {self.correspondence.reason}")
        if not self.correspondence.ok:
            self.limitations.append(self.correspondence.reason)

        line_symmetry = self.joint_line.symmetry if self.joint_line and self.joint_line.ok else "none"
        symmetry_conflict = (
            self.correspondence is not None
            and self.correspondence.ok
            and line_symmetry != "none"
            and self.correspondence.symmetry != line_symmetry
        )
        if symmetry_conflict:
            self.limitations.append(
                "target-line correspondence "
                f"({line_symmetry}) conflicts with contact correspondence "
                f"({self.correspondence.symmetry})"
            )
        # A line-self calibration leaves the position along the line free, so
        # two such frames are not a metrically consistent stereo pair.
        stereo_allowed = all(
            gate.calibration is not None and gate.calibration.source != "line-self"
            for gate in self.cameras.values()
        )
        if not stereo_allowed:
            self.limitations.append(
                "single-line self-calibration fixes the line but not the position "
                "along it; binocular 3-D contacts are disabled for this session"
            )
        symmetry_fn = (
            dict(symmetries(court.width_ft, court.length_ft))[line_symmetry]
            if line_symmetry != "none"
            else None
        )

        records: list[DecisionRecord] = []
        half_line = 0.5 * line_width
        for decision in caller.decisions:
            points = self._camera_points(decision)
            timestamps = [float(obs.timestamp) for obs in decision.observations]
            event_skew = (max(timestamps) - min(timestamps)) if len(timestamps) > 1 else 0.0
            items: list[CameraRuling] = []
            note = ""
            for cid, (point, pre_speed, contact_px, observation) in points.items():
                cal = cal1 if cid == "camera1" else cal2
                target = target1 if cid == "camera1" else target2
                uncertainty = contact_uncertainty_ft(
                    cal, contact_px, pre_speed, skew
                )
                estimate = "tracker"
                fit = monocular_contact(
                    observation.samples,
                    cal,
                    contact_hint_time=float(observation.timestamp),
                    hint_point=point,
                )
                if fit is not None:
                    point = fit.contact.court_point
                    uncertainty = max(uncertainty, fit.contact.uncertainty_ft)
                    estimate = "monocular-ballistic"
                distance = target.distance_ft(point)
                items.append(
                    CameraRuling(
                        camera_id=cid,
                        distance_ft=distance,
                        uncertainty_ft=uncertainty,
                        ruling=classify_distance(
                            distance, line_width, uncertainty, cal.ball_radius_ft
                        ),
                        court_point=point,
                        estimate=estimate,
                    )
                )

            fused: Optional[FusedRuling] = None
            stereo_point = (
                tuple(float(v) for v in decision.contact_court_ft)
                if getattr(decision, "refinement", "") == "binocular-stereo"
                and decision.contact_court_ft is not None
                else None
            )
            if stereo_point is not None and len(items) == 2 and stereo_allowed:
                uncertainty = max(
                    max(item.uncertainty_ft for item in items),
                    float(decision.uncertainty_ft),
                )
                fused = stereo_fused_ruling(
                    stereo_point,
                    target1,
                    cal1.ball_radius_ft,
                    line_width,
                    items,
                    uncertainty,
                    max_consistency_ft=float(self.args.stereo_consistency_ft),
                )
                if fused is not None:
                    note = "binocular 3-D contact at z = ball radius"

            if fused is None and items:
                if len(items) == 2 and symmetry_fn is not None:
                    remapped = []
                    for item in items:
                        if item.camera_id != "camera2":
                            remapped.append(item)
                            continue
                        mapped_point = symmetry_fn(item.court_point)
                        distance = target1.distance_ft(mapped_point)
                        remapped.append(
                            CameraRuling(
                                camera_id=item.camera_id,
                                distance_ft=distance,
                                uncertainty_ft=item.uncertainty_ft,
                                ruling=classify_distance(
                                    distance,
                                    line_width,
                                    item.uncertainty_ft,
                                    cal2.ball_radius_ft,
                                ),
                                court_point=mapped_point,
                            )
                        )
                    fused = fuse_camera_rulings(remapped)
                    note = f"per-camera contacts via {line_symmetry}"
                elif len(items) == 2:
                    fused = FusedRuling(
                        "UNCERTAIN",
                        "UNCERTAIN",
                        (
                            "cross-camera frame relation is unverified (no verified "
                            "target-line correspondence); two-camera fusion rejected"
                        ),
                        tuple(items),
                    )
                    note = "frame relation unverified"
                else:
                    fused = fuse_camera_rulings(items)
                    note = "single-view observation"
            if fused is None:
                fused = FusedRuling("UNCERTAIN", "UNCERTAIN", "no contact point available")

            # Per-event sync gate derived from this event's own ball speed.
            speed_ft_s = float("nan")
            for cid, (_point, pre_speed, contact_px, _obs) in points.items():
                cal = cal1 if cid == "camera1" else cal2
                speed_ft_s = float(pre_speed) * cal.pixel_scale_ft(contact_px[0], contact_px[1])
                break
            if len(items) >= 2 and np.isfinite(speed_ft_s):
                within, required = sync_gate(event_skew, speed_ft_s, half_line)
                if not within and fused.official != "UNCERTAIN":
                    fused = FusedRuling(
                        "UNCERTAIN",
                        "UNCERTAIN",
                        (
                            f"event pairing skew {event_skew * 1000:.1f} ms exceeds the "
                            f"{required * 1000:.1f} ms needed for a {half_line * 12:.1f} in "
                            f"contact accuracy at {speed_ft_s:.0f} ft/s"
                        ),
                        fused.per_camera,
                        fused.disagreement_ft,
                        fused.stereo,
                        diagnostic_label=fused.label,
                    )
                    note = "sync gate"
            if symmetry_conflict and fused.official != "UNCERTAIN":
                fused = FusedRuling(
                    "UNCERTAIN",
                    "UNCERTAIN",
                    (
                        "target-line and contact correspondences disagree; refusing "
                        "to fuse a possibly mirrored frame"
                    ),
                    fused.per_camera,
                    fused.disagreement_ft,
                    fused.stereo,
                    diagnostic_label=fused.label,
                )
                note = "correspondence conflict"
            records.append(
                DecisionRecord(
                    event_id=decision.event_id,
                    timestamp=decision.timestamp,
                    timestamp_text=decision.timestamp_text,
                    fused=fused,
                    correspondence_note=note,
                )
            )
        return records

    @staticmethod
    def _camera_points(decision) -> dict[str, tuple[tuple[float, float], float, tuple[float, float], object]]:
        points: dict[str, tuple[tuple[float, float], float, tuple[float, float], object]] = {}
        for observation in decision.observations:
            if observation.court_point is None:
                continue
            points[observation.camera_id] = (
                (float(observation.court_point[0]), float(observation.court_point[1])),
                float(observation.pre_speed_px_s),
                (float(observation.contact_px[0]), float(observation.contact_px[1])),
                observation,
            )
        return points

    def _print_records(self) -> None:
        if self.camera_mode == "single":
            print("\nSINGLE-CAMERA DIAGNOSTIC EVENTS (OFFICIAL RULING: UNDETERMINED)")
        else:
            print("\nSINGLE-LINE RULINGS (ON LINE = IN)")
        if not self.records:
            print("  no bounce events in this session")
            return
        for record in self.records:
            print(_format_ruling(record))

    # -- report ------------------------------------------------------------
    def _write_report(self, caller, elapsed: float, frames: dict[str, int]) -> None:
        if self.session_dir is None:
            return
        health = {
            cid: item.to_dict()
            for cid, item in getattr(caller, "camera_health", {}).items()
        }
        for cid, item in health.items():
            if item["lost"]:
                message = (
                    f"{cid} stopped producing frames at t={item['lost_at_s']:.2f}s "
                    f"({item['reason']}); during that loss its contacts are "
                    "diagnostic only and no official ruling rests on them"
                )
                if message not in self.limitations:
                    self.limitations.append(message)
        cameras = {}
        for cid, gate in self.cameras.items():
            selection = gate.line_selection
            cameras[cid] = {
                "device": None if gate.device is None else gate.device.describe(),
                "name": gate.name,
                "kind": gate.kind,
                "identity_verified": gate.identity_verified,
                "source": str(gate.source),
                "actual_size": gate.actual_size,
                "measured_fps": round(gate.measured_fps, 2),
                "calibration": {
                    "source": gate.calibration_source,
                    "reason": gate.calibration_reason,
                    "reprojection_error_ft": round(
                        gate.calibration.reprojection_error_ft, 4
                    ) if gate.calibration else None,
                    "pose": bool(gate.calibration.has_pose) if gate.calibration else False,
                },
                "target_line": None if selection is None or selection.target is None
                else selection.target.as_dict(),
                "line_status": None if selection is None else selection.status,
                "line_reason": None if selection is None else selection.reason,
                "line_candidates": []
                if selection is None
                else [
                    {
                        "name": line.name,
                        "viable": line.viable,
                        "quality": round(line.quality, 3),
                        "support": round(line.support, 3),
                        "coverage": round(line.coverage, 3),
                        "straightness_px": round(line.straightness_px, 2),
                        "width_px": round(line.width_px, 2),
                        "contrast": round(line.contrast, 1),
                        "span_ratio": round(line.span_ratio, 3),
                        "centre_distance": round(line.centre_distance, 3),
                        "offset_px": round(line.offset_px, 2),
                        "angle_error_deg": round(line.angle_error_deg, 2),
                        "score": round(line.score, 3),
                        "rejection": line.rejection,
                    }
                    for line in selection.candidates
                ],
                "paint_offset_px": None
                if self.joint_line is None
                else (
                    round(self.joint_line.paint_offset_a_px, 2)
                    if cid == "camera1"
                    else round(self.joint_line.paint_offset_b_px, 2)
                ),
                "mount_height_ft": getattr(self.config.cameras[cid], "mount_height_ft", None),
            }
        report = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "mode": "recorded-files" if self.file_mode else "live-usb",
            "camera_mode": "dual",
            "session_id": self.session_id,
            "state_machine": self.machine.as_dict(),
            "camera_selection": None if self.plan is None else self.plan.as_dict(),
            "cameras": cameras,
            "camera_health": health,
            "sync": None if self.sync_report is None else self.sync_report.as_dict(),
            "correspondence": None
            if self.correspondence is None
            else self.correspondence.as_dict(),
            "target_line_correspondence": None
            if self.joint_line is None
            else {
                "symmetry": self.joint_line.symmetry,
                "status": self.joint_line.status,
                "ok": self.joint_line.ok,
                "reason": self.joint_line.reason,
                "score": (
                    round(self.joint_line.score_a, 3)
                    if np.isfinite(self.joint_line.score_a)
                    else None
                ),
                "paint_offset_px": [
                    round(self.joint_line.paint_offset_a_px, 2),
                    round(self.joint_line.paint_offset_b_px, 2),
                ],
            },
            "physical_requirements": list(physical_requirements()),
            "ruling_policy": (
                "A normal ruling needs ground contact in two cameras. Binocular "
                "3-D contacts are used when both cameras are metrically "
                "consistent; single-camera observations are diagnostic only and "
                "official labels are UNCERTAIN. ON LINE is IN."
            ),
            "performance": {
                "wall_seconds": round(elapsed, 2),
                "frames_seen": frames,
                "decisions": len(self.records),
            },
            "runtime": getattr(caller, "_runtime_status", {}),
            "bounds": {
                "line_width_ft": self.config.court.line_width_ft,
                "ball_radius_ft": self.config.court.ball_radius_ft,
                "note": (
                    "ON LINE is IN. Distances are ground-contact distances in each "
                    "camera's calibrated frame; rulings are gated by calibration, "
                    "sync and cross-camera correspondence."
                ),
            },
            "decisions": [record.as_dict() for record in self.records],
            "processor_decisions": [
                decision.to_dict() for decision in getattr(caller, "decisions", [])
            ],
            "limitations": self.limitations,
        }
        path = self.session_dir / "single_line_report.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[report] {path}")

    # -- entry -------------------------------------------------------------
    def run(self) -> int:
        code = self._load_config()
        if code:
            return code
        for step in (
            self._resolve_sources,
            self._initialize_cameras,
            self._validate_cameras,
        ):
            code = step()
            if code:
                self._release_captures()
                self._write_failure_report()
                return code
        if self.camera_mode == "single":
            return self._run_single_diagnostic()
        for step in (
            self._measure_sync,
            self._calibrate,
            self._select_lines,
            self._validate_geometry,
        ):
            code = step()
            if code:
                self._release_captures()
                self._write_failure_report()
                return code
        return self._run_session()

    def _write_failure_report(self) -> None:
        if self.session_dir is None:
            return
        report = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "session_id": self.session_id,
            "camera_mode": self.camera_mode,
            "camera_selection": None if self.plan is None else self.plan.as_dict(),
            "state_machine": self.machine.as_dict(),
            "limitations": self.limitations,
            "note": "startup did not reach RUNNING; no rulings were produced",
        }
        path = self.session_dir / "single_line_report.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[report] {path}")


def main(argv: Optional[Sequence[str]] = None, project_root: Optional[Path] = None) -> int:
    root = Path(project_root or Path(__file__).resolve().parents[3]).resolve()
    parser = _build_parser(root)
    args = parser.parse_args(argv)
    if args.list_cameras:
        identities = enumerate_pnp_cameras()
        print("PnP camera inventory:")
        if identities is None:
            print("  unavailable (non-Windows host or PowerShell query failed)")
        elif not identities:
            print("  no camera devices reported")
        else:
            for camera in identities:
                kind, confidence, reason = classify_camera(camera)
                print(
                    f"  {camera.name} [{_kind_text(kind)}] status={camera.status} "
                    f"confidence={confidence:.2f} ({reason})"
                )
        devices = probe_devices()
        print("OpenCV capture devices:")
        if not devices:
            print("  none responded")
        for device in devices:
            print(f"  {device.describe()}")
        plan = discover_cameras(
            wait_seconds=0.01,
            max_probes=1,
            log=None,
            state_path=root / "output" / "camera_state.json",
        )
        print(
            f"selection: mode={plan.mode} case={plan.case} ok={plan.ok} - {plan.reason}"
        )
        for selected in plan.selected:
            print(
                f"  {selected.role}: {selected.label} index={selected.device.index} "
                f"verified={selected.identity_verified}"
            )
        for note in plan.notes:
            print(f"  note: {note}")
        return EXIT_OK
    restarts = 0
    while True:
        app = SingleLineApp(args, root)
        try:
            code = app.run()
        except KeyboardInterrupt:
            print("\n[exit] interrupted by user")
            app._write_failure_report()
            return EXIT_OK
        except Exception as exc:
            print(f"[error] {exc}")
            if args.debug:
                traceback.print_exc()
            try:
                app._release_captures()
                app.machine.fail(str(exc))
                app._write_failure_report()
            except Exception:
                pass
            return EXIT_RUNTIME
        if code != EXIT_RESTART:
            return code
        restarts += 1
        if restarts > 20:
            print("[error] camera configuration kept changing; stopping")
            return EXIT_RUNTIME
        print("[camera] rediscovering cameras after a configuration change ...")


if __name__ == "__main__":
    raise SystemExit(main())

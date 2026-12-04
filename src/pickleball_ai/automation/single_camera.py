"""Single-camera diagnostic session.

One camera is never enough for an official line call.  When only one camera is
available the existing per-camera detector/tracker/bounce pipeline still runs
so the operator can see the feed and confirm that detection works, but every
contact is labelled UNDETERMINED and the session is marked diagnostic.  The
same ``CameraPipeline`` is reused; nothing here duplicates the ball pipeline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from ..camera.camera_manager import CameraSpec
from ..camera.video_capture import CameraStream
from ..config import SystemConfig
from ..detection.ball_detector import BallDetector, describe_device
from ..processing.dual_camera_processor import CameraPipeline

_FONT = cv2.FONT_HERSHEY_SIMPLEX
UNDETERMINED = "UNDETERMINED"
DIAGNOSTIC_REASON = (
    "single-camera diagnostic mode: two independent views are required for an "
    "official line call"
)


@dataclass
class DiagnosticEvent:
    timestamp: float
    contact_px: Optional[tuple[float, float]]
    phase: str = ""
    official: str = UNDETERMINED
    label: str = UNDETERMINED
    reason: str = DIAGNOSTIC_REASON

    def as_dict(self) -> dict:
        return {
            "timestamp": round(float(self.timestamp), 3),
            "official": self.official,
            "label": self.label,
            "diagnostic": True,
            "reason": self.reason,
            "contact_px": None
            if self.contact_px is None
            else [round(float(self.contact_px[0]), 2), round(float(self.contact_px[1]), 2)],
            "phase": self.phase,
        }


@dataclass
class DiagnosticResult:
    camera: dict = field(default_factory=dict)
    events: list[DiagnosticEvent] = field(default_factory=list)
    frames_seen: int = 0
    processed_frames: int = 0
    detections: int = 0
    bounces: int = 0
    measured_fps: float = 0.0
    duration_s: float = 0.0
    connected: bool = False
    reconnects: int = 0
    error: str = ""
    config_changed: bool = False
    exit_code: int = 0

    def as_dict(self) -> dict:
        return {
            "official_ruling": UNDETERMINED,
            "diagnostic_mode": True,
            "camera": self.camera,
            "events": [event.as_dict() for event in self.events],
            "performance": {
                "duration_s": round(self.duration_s, 2),
                "frames_seen": self.frames_seen,
                "processed_frames": self.processed_frames,
                "detections": self.detections,
                "bounces": self.bounces,
                "measured_process_fps": round(self.measured_fps, 2),
            },
            "stream": {
                "connected": self.connected,
                "reconnects": self.reconnects,
                "error": self.error,
            },
            "config_changed": self.config_changed,
        }


class SingleCameraDiagnostic:
    def __init__(
        self,
        config: SystemConfig,
        spec: CameraSpec,
        *,
        camera_name: str,
        camera_kind: str,
        detector_factory: Optional[Callable[[str], object]] = None,
        detector: Optional[object] = None,
        headless: bool = False,
        display_width: int = 1280,
        record_path: Optional[str | Path] = None,
        verbose: bool = True,
        config_watch: Optional[Callable[[], str]] = None,
        config_poll_s: float = 2.0,
        session_dir: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.spec = spec
        self.camera_name = camera_name
        self.camera_kind = camera_kind
        self.headless = bool(headless)
        self.display_width = max(640, int(display_width))
        self.record_path = Path(record_path) if record_path else None
        self.verbose = bool(verbose) and not config.processing.quiet
        self.config_watch = config_watch
        self.config_poll_s = max(0.5, float(config_poll_s))
        self.session_dir = session_dir
        if detector is None and detector_factory is not None:
            detector = detector_factory("camera1")
        if detector is None:
            detector = BallDetector(
                config.model_path,
                imgsz=config.model.imgsz,
                conf=config.model.conf,
                iou=config.model.iou,
                device=config.model.device,
                max_det=config.model.max_det,
                recovery_conf=config.model.recovery_conf,
            )
        self.pipeline = CameraPipeline(
            "camera1",
            spec,
            config,
            None,
            detector,
            None,
            segmenter=None,
        )
        # A single camera cannot calibrate a line for an official call; never
        # let an automatic calibration imply otherwise.
        self.pipeline.auto_calibrator = None
        self.pipeline.segmentation_calibrator = None
        self.pipeline.calibration = None
        self.pipeline.record_in_process = False
        self.stream = CameraStream(
            spec.source,
            width=spec.width,
            height=spec.height,
            fps=spec.fps,
            backend=spec.backend,
            loop=spec.loop,
            pace_fps=float(spec.fps) if not spec.is_live else None,
        )
        self.result = DiagnosticResult()
        self._window = "Pickleball AI - single-camera diagnostic mode"
        self._signature = config_watch() if config_watch is not None else ""
        self._next_config_poll = time.monotonic() + self.config_poll_s
        self._started_at = 0.0
        self._last_render = 0.0
        self._render_interval = 1.0 / max(1.0, float(spec.fps))
        self._last_index = -1
        self._last_frame: Optional[np.ndarray] = None
        self._last_detections: list = []
        self._last_status = "WAIT"
        self._last_print = 0.0
        self._writer: Optional[cv2.VideoWriter] = None
        self._exit_requested = False
        self._latency_ms = 0.0
        self._fps = 0.0

    # -- session -----------------------------------------------------------
    def run(self, max_seconds: float = 0.0) -> DiagnosticResult:
        self._started_at = time.monotonic()
        if self.verbose:
            device_text = (
                describe_device(self.config.model.device)
                if hasattr(self.pipeline.detector, "device")
                else "detector"
            )
            self._print(f"[diagnostic] detector: {device_text}")
        if not self.stream.start():
            self.result.error = self.stream.error or "camera could not be opened"
            self._print(f"[error] single-camera diagnostic could not open camera: {self.result.error}")
            self.result.exit_code = 1
            return self.result
        if not self.headless:
            cv2.namedWindow(
                self._window,
                cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0),
            )
            cv2.resizeWindow(
                self._window,
                self.display_width,
                max(360, int(self.display_width * 0.56)),
            )
        max_frames = int(self.config.processing.max_frames)
        try:
            while not self._exit_requested:
                now = time.monotonic()
                frame, index, timestamp = self.stream.latest()
                if frame is not None and index != self._last_index:
                    self._last_index = index
                    self._last_frame = frame
                    started = time.perf_counter()
                    candidates = self.pipeline.process_frame(frame, index, timestamp)
                    self._latency_ms = (time.perf_counter() - started) * 1000.0
                    self._last_detections = self.pipeline.last_detections
                    for candidate in candidates:
                        contact = getattr(candidate, "contact_px", None)
                        self.result.events.append(
                            DiagnosticEvent(
                                timestamp=float(getattr(candidate, "timestamp", timestamp)),
                                contact_px=None
                                if contact is None
                                else (float(contact[0]), float(contact[1])),
                                phase=str(getattr(candidate, "phase", "") or ""),
                            )
                        )
                self._publish_status(now)
                self._maybe_render(now)
                if self._config_changed(now):
                    self.result.config_changed = True
                    self._print(
                        "[camera] camera configuration changed; stopping the "
                        "diagnostic session to release the camera and rediscover"
                    )
                    break
                elapsed = now - self._started_at
                if max_seconds > 0 and elapsed >= max_seconds:
                    self._print("[info] max_seconds reached")
                    break
                if max_frames > 0 and self.pipeline.processed_frames >= max_frames:
                    self._print("[info] max_frames reached")
                    break
                if self.stream.eof:
                    break
                time.sleep(0.002)
        except KeyboardInterrupt:
            self._print("[info] interrupted")
        finally:
            self._shutdown()
        return self.result

    def _shutdown(self) -> None:
        self.result.connected = bool(self.stream.connected)
        self.result.reconnects = int(self.stream.reconnects)
        self.result.error = self.stream.error
        self.stream.stop()
        try:
            for candidate in self.pipeline.flush():
                contact = getattr(candidate, "contact_px", None)
                self.result.events.append(
                    DiagnosticEvent(
                        timestamp=float(getattr(candidate, "timestamp", 0.0)),
                        contact_px=None
                        if contact is None
                        else (float(contact[0]), float(contact[1])),
                        phase=str(getattr(candidate, "phase", "") or ""),
                    )
                )
        except Exception:
            pass
        elapsed = max(1e-6, time.monotonic() - self._started_at)
        self.result.frames_seen = int(self.pipeline.frames_seen)
        self.result.processed_frames = int(self.pipeline.processed_frames)
        self.result.detections = int(self.pipeline.detections)
        self.result.bounces = int(self.pipeline.bounces)
        self.result.measured_fps = self.pipeline.processed_frames / elapsed
        self.result.duration_s = elapsed
        self.result.camera = {
            "role": "camera1",
            "name": self.camera_name,
            "kind": self.camera_kind,
            "source": str(self.spec.source),
            "configured": {
                "width": self.spec.width,
                "height": self.spec.height,
                "fps": self.spec.fps,
                "backend": self.spec.backend,
            },
            "actual_size": (
                [int(self._last_frame.shape[1]), int(self._last_frame.shape[0])]
                if self._last_frame is not None
                else [0, 0]
            ),
            "status": self._status(),
        }
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if not self.headless:
            try:
                cv2.destroyWindow(self._window)
            except Exception:
                pass
        if self.verbose:
            self._print(
                f"[diagnostic] frames={self.result.frames_seen} "
                f"processed={self.result.processed_frames} "
                f"detections={self.result.detections} "
                f"bounces={self.result.bounces} "
                f"fps={self.result.measured_fps:.1f} "
                f"official={UNDETERMINED}"
            )

    # -- status / display --------------------------------------------------
    def _status(self) -> str:
        if self.stream.eof:
            return "EOF"
        if not self.stream.connected:
            return "RECONNECT" if self.stream.reconnects else "WAIT"
        return "LIVE"

    def _publish_status(self, now: float) -> None:
        status = self._status()
        self._last_status = status
        elapsed = max(1e-6, now - self._started_at)
        self._fps = self.pipeline.processed_frames / elapsed
        if now - self._last_print >= 2.0 and status in ("LIVE", "RECONNECT"):
            self._last_print = now
            size = (
                f"{self._last_frame.shape[1]}x{self._last_frame.shape[0]}"
                if self._last_frame is not None
                else "no frame"
            )
            self._print(
                f"[diagnostic] {status}  {self.camera_name} ({self.camera_kind})  "
                f"{size}  fps={self._fps:.1f}  det={len(self._last_detections)}  "
                f"bounces={self.pipeline.bounces}  official={UNDETERMINED}"
            )

    def _config_changed(self, now: float) -> bool:
        if self.config_watch is None:
            return False
        if now < self._next_config_poll:
            return False
        self._next_config_poll = now + self.config_poll_s
        try:
            signature = self.config_watch()
        except Exception:
            return False
        if signature and self._signature and signature != self._signature:
            self._signature = signature
            return True
        return False

    def _maybe_render(self, now: float) -> None:
        if self.headless and self.record_path is None:
            return
        if now - self._last_render < self._render_interval:
            return
        if self._last_frame is None:
            return
        self._last_render = now
        display = self._compose(now)
        if display is None:
            return
        if self.record_path is not None:
            self._write_video(display)
        if self.headless:
            return
        cv2.imshow(self._window, display)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            self._exit_requested = True

    def _compose(self, now: float) -> np.ndarray:
        assert self._last_frame is not None
        display = self._last_frame.copy()
        for detection in self._last_detections:
            p1 = (int(round(detection.x1)), int(round(detection.y1)))
            p2 = (int(round(detection.x2)), int(round(detection.y2)))
            cv2.rectangle(display, p1, p2, (0, 220, 0), 2, cv2.LINE_AA)
            cv2.putText(
                display,
                f"{detection.conf:.2f}",
                (p1[0], max(12, p1[1] - 4)),
                _FONT,
                0.42,
                (0, 220, 0),
                1,
                cv2.LINE_AA,
            )
        height, width = display.shape[:2]
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (width, 62), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)
        status = self._status()
        color = (0, 220, 0) if status == "LIVE" else (0, 180, 255)
        cv2.putText(
            display,
            f"{self.camera_name}  [{self.camera_kind}]  {status}",
            (10, 24),
            _FONT,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )
        size = f"{width}x{height}"
        cv2.putText(
            display,
            f"index {self.spec.source}   {size}   proc {self._fps:4.1f} fps"
            f"   latency {self._latency_ms:5.1f} ms"
            f"   det {len(self._last_detections):2d}"
            f"   bounces {self.pipeline.bounces}"
            f"   reconnects {self.stream.reconnects}",
            (10, 48),
            _FONT,
            0.44,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        overlay = display.copy()
        cv2.rectangle(overlay, (0, height - 40), (width, height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)
        cv2.putText(
            display,
            f"SINGLE-CAMERA DIAGNOSTIC MODE   OFFICIAL RULING: {UNDETERMINED}",
            (10, height - 15),
            _FONT,
            0.62,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
        return display

    def _write_video(self, display: np.ndarray) -> None:
        if self._writer is None:
            height, width = display.shape[:2]
            fps = max(1.0, float(self.spec.fps))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(self.record_path), fourcc, fps, (width, height))
            if not self._writer.isOpened():
                self._writer = None
                self._print(f"[error] could not open {self.record_path} for writing")
                self.record_path = None
                return
        self._writer.write(display)

    def _print(self, message: str) -> None:
        if self.verbose:
            print(message)

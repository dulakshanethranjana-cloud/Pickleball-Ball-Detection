"""Live webcam / USB camera Pickleball detection application.

The capture thread and the inference worker are both off the UI thread, so the
window keeps rendering (and the controls stay responsive) even when a USB camera
is slow or when inference takes longer than the frame interval.
"""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .camera import FrameGrabber, list_cameras
from .config import CONF_STEP, RESOLUTION_PRESETS, AppConfig, clamp_conf
from .detector import AsyncDetector, Detection, DetectionResult, PickleballDetector
from .overlay import (
    ControlState,
    HudInfo,
    draw_controls,
    draw_detections,
    draw_help,
    draw_hud,
    draw_message,
    draw_toast,
    hit_test,
)

DETECTION_HOLD_SECONDS = 0.25
RESULT_STALE_SECONDS = 1.0
RESULT_STALE_FRAMES = 2


def _short(text: str, limit: int = 78) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _camera_label(source: int | str) -> str:
    if isinstance(source, int):
        return str(source)
    return Path(str(source)).name or str(source)


class LiveApp:
    """GUI loop: capture -> async YOLO -> overlay -> display."""

    def __init__(
        self,
        config: AppConfig,
        detector: PickleballDetector,
        auto_start: bool = True,
    ) -> None:
        self.config = config
        self.detector = detector
        self.auto_start = auto_start
        self.async_detector = AsyncDetector(detector)

        self.source = config.source
        self.width = int(config.width)
        self.height = int(config.height)
        self.conf = clamp_conf(config.conf)
        self.detector.conf = self.conf

        self.grabber: FrameGrabber | None = None
        self.running = False
        self.quit_requested = False
        self.show_help = False

        self.latest_result: DetectionResult | None = None
        self._held: tuple[Detection, float] | None = None
        self._last_frame_seq = -1
        self._last_submitted_seq = -1
        self._last_raw: np.ndarray | None = None
        self._paused_frame: np.ndarray | None = None
        self._last_display: np.ndarray | None = None
        self._new_frame = False
        self._new_result = False
        self._ended = False
        self._file_end_pending = False
        self._eof_seen_at = 0.0
        self._error_text = ""

        self._buttons: dict[str, tuple[int, int, int, int]] = {}
        self._view_times: deque[float] = deque(maxlen=240)
        self._notice = ""
        self._notice_until = 0.0

        self.displayed_frames = 0
        self.processed_frames = 0
        self.detected_frames = 0
        self.submitted_frames = 0
        self._started_at = 0.0

        self._window_ready = False
        self._fullscreen = False
        self._writer: cv2.VideoWriter | None = None
        self._writer_written = 0

    # -- lifecycle ---------------------------------------------------------
    def run(self) -> int:
        if not self.config.headless:
            self._open_window()
        if self.auto_start:
            self.start_camera()
        self._started_at = time.monotonic()
        try:
            while not self.quit_requested:
                now = time.monotonic()
                self._tick(now)
                if self.config.headless:
                    if self._headless_done():
                        break
                    time.sleep(0.002)
                else:
                    self._handle_keyboard(cv2.waitKey(1) & 0xFF)
        except KeyboardInterrupt:
            pass
        finally:
            self._shutdown()
        return 0

    def _open_window(self) -> None:
        flags = cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0)
        cv2.namedWindow(self.config.window_title, flags)
        cv2.resizeWindow(self.config.window_title, self.width, self.height)
        cv2.setMouseCallback(self.config.window_title, self._on_mouse)
        self._window_ready = True
        self._update_title()

    def _update_title(self) -> None:
        if not self._window_ready:
            return
        try:
            cv2.setWindowTitle(
                self.config.window_title,
                f"{self.config.window_title} - camera {_camera_label(self.source)}"
                f" {self.width}x{self.height}",
            )
        except cv2.error:
            pass

    def _shutdown(self) -> None:
        self.stop_camera()
        self.async_detector.close()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            print(f"[record] video written to {self.config.out_video} ({self._writer_written} frames)")
        if not self.config.headless:
            cv2.destroyAllWindows()
        elapsed = max(1e-6, time.monotonic() - self._started_at) if self._started_at else 0.0
        average = self.processed_frames / elapsed if elapsed else 0.0
        print(
            "[summary] "
            f"source={_camera_label(self.source)} "
            f"displayed={self.displayed_frames} "
            f"processed={self.processed_frames} "
            f"detected={self.detected_frames} "
            f"duration={elapsed:.2f}s "
            f"processed_fps={average:.2f} "
            f"last_inference_ms={self.async_detector.avg_inference_ms:.1f}"
        )

    def _headless_done(self) -> bool:
        if self.config.max_frames > 0 and self.processed_frames >= self.config.max_frames:
            return not self.async_detector.busy
        if self.grabber is None:
            return not self.async_detector.busy
        if self.grabber.is_file_source and self._ended:
            return not self.async_detector.busy
        return False

    # -- camera control ----------------------------------------------------
    def start_camera(self) -> bool:
        self.stop_camera()
        source = self.source
        pace = None if isinstance(source, int) else float(self.config.camera_fps)
        grabber = FrameGrabber(
            source,
            self.width,
            self.height,
            self.config.camera_fps,
            self.config.backend,
            pace_fps=pace,
            loop=self.config.loop_source,
        )
        if not grabber.start():
            self._error_text = grabber.error or f"could not open {_camera_label(source)}"
            self._notice = f"Camera {_camera_label(source)} unavailable"
            self._notice_until = time.monotonic() + 4.0
            grabber.stop()
            return False

        self.grabber = grabber
        self.running = True
        self._ended = False
        self._file_end_pending = False
        self._eof_seen_at = 0.0
        self._error_text = ""
        self._paused_frame = None
        self._last_raw = None
        self._held = None
        self._last_frame_seq = -1
        self._last_submitted_seq = -1
        self.latest_result = None
        self.async_detector.reset()
        actual = grabber.resolution
        if actual[0] > 0 and actual[1] > 0:
            self.width, self.height = actual
        self._update_title()
        return True

    def stop_camera(self, pause: bool = True) -> None:
        if self.grabber is not None:
            if pause:
                frame, _, _ = self.grabber.read_latest()
                if frame is not None:
                    self._paused_frame = frame.copy()
            self.grabber.stop()
            self.grabber = None
        self.running = False
        self._ended = False
        self._file_end_pending = False
        self._eof_seen_at = 0.0
        self._held = None
        self.latest_result = None
        self._last_submitted_seq = -1
        self.async_detector.reset()

    def _finish_file(self) -> None:
        frame, _, _ = self.grabber.read_latest() if self.grabber else (None, 0, 0.0)
        if frame is not None:
            self._paused_frame = frame.copy()
        if self.grabber is not None:
            self.grabber.stop()
        self._ended = True
        self.running = False
        self._held = None

    def cycle_camera(self) -> None:
        if not isinstance(self.source, int):
            self._set_notice("Camera switching is only available for camera sources")
            return
        previous = self.source
        was_running = self.running
        self.stop_camera()
        for offset in range(1, self.config.max_camera_index + 2):
            candidate = (previous + offset) % (self.config.max_camera_index + 1)
            self.source = candidate
            if self.start_camera():
                self._set_notice(f"Camera {candidate} started")
                return
        self.source = previous
        self._error_text = ""
        if was_running:
            self.start_camera()
        self._set_notice(
            f"No working camera among indexes 0-{self.config.max_camera_index}; kept camera {previous}"
        )

    def cycle_resolution(self) -> None:
        current = (
            self.grabber.resolution if self.grabber is not None else (self.width, self.height)
        )
        presets: list[tuple[int, int]] = list(RESOLUTION_PRESETS)
        if current not in presets:
            presets.insert(0, current)
        target = presets[(presets.index(current) + 1) % len(presets)]
        self.width, self.height = target
        if self.running and self.grabber is not None:
            actual = self.grabber.set_resolution(*target)
            self.width, self.height = actual
            self.latest_result = None
            self._held = None
            self._last_frame_seq = -1
            self._last_submitted_seq = -1
            self.async_detector.reset()
            if actual != target:
                self._set_notice(
                    f"Camera accepted {actual[0]}x{actual[1]} (requested {target[0]}x{target[1]})"
                )
            else:
                self._set_notice(f"Resolution {actual[0]}x{actual[1]}")
        else:
            self._set_notice(f"Resolution set to {target[0]}x{target[1]} (applies on start)")
        self._update_title()

    def change_confidence(self, delta: float) -> None:
        self.conf = clamp_conf(self.conf + delta)
        self.detector.conf = self.conf
        self._set_notice(f"Confidence threshold {self.conf:.2f}")

    def select_camera(self) -> None:
        if not isinstance(self.source, int):
            self._set_notice("Camera selection is only available for camera sources")
            return
        choice = _tk_select_camera(self.config.max_camera_index, self.source)
        if choice is None or choice == self.source:
            return
        was_running = self.running
        self.stop_camera()
        self.source = choice
        if was_running or self.auto_start:
            if not self.start_camera():
                self._set_notice(f"Camera {choice} could not be opened")
        self._update_title()

    def save_snapshot(self) -> None:
        if self._last_display is None:
            self._set_notice("Nothing to capture yet")
            return
        folder = Path("snapshots")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        if cv2.imwrite(str(path), self._last_display):
            self._set_notice(f"Snapshot saved: {path}")
        else:
            self._set_notice(f"Could not write {path}")

    def toggle_fullscreen(self) -> None:
        if not self._window_ready:
            return
        self._fullscreen = not self._fullscreen
        prop = cv2.WND_PROP_FULLSCREEN
        value = cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL
        try:
            cv2.setWindowProperty(self.config.window_title, prop, value)
        except cv2.error:
            pass

    def _set_notice(self, text: str, seconds: float = 2.5) -> None:
        self._notice = _short(text)
        self._notice_until = time.monotonic() + seconds
        if self.config.headless:
            print(f"[notice] {self._notice}")

    # -- frame processing --------------------------------------------------
    def _tick(self, now: float) -> None:
        self._new_frame = False
        self._new_result = False
        if self.running and self.grabber is not None:
            self._pump_grabber(now)

        result = self.async_detector.poll()
        if result is not None:
            self.latest_result = result
            self._new_result = True
            self.processed_frames += 1
            if result.detections:
                self.detected_frames += 1
        if self._error_text == "" and self.async_detector.error:
            self._error_text = self.async_detector.error

        if self.grabber is not None and self.grabber.is_file_source and self.grabber.eof:
            if self._eof_seen_at == 0.0:
                self._eof_seen_at = now
            result_ready = (
                self.latest_result is not None
                and self.latest_result.seq >= self._last_submitted_seq
            )
            if not self.async_detector.busy and (
                result_ready or now - self._eof_seen_at > 10.0
            ):
                self._file_end_pending = True

        display = self._compose(now)
        if display is None:
            return

        if (
            self.running
            and (self._new_frame or self._new_result)
            and self.config.out_video is not None
        ):
            self._write_video(display)
        self._last_display = display

        if not self.config.headless and self._window_ready:
            cv2.imshow(self.config.window_title, display)
            if self._new_frame:
                self._view_times.append(now)
                self.displayed_frames += 1
        elif self.config.headless:
            if self._new_frame:
                self.displayed_frames += 1

        if self._file_end_pending and not self.async_detector.busy:
            self._finish_file()
            self._file_end_pending = False
            self._set_notice("End of video source", 4.0)

    def _pump_grabber(self, now: float) -> None:
        assert self.grabber is not None
        frame, seq, _ = self.grabber.read_latest()
        self._new_frame = False
        if frame is None:
            return
        if seq != self._last_frame_seq:
            self._last_frame_seq = seq
            self._last_raw = frame
            self._new_frame = True
        if seq > self._last_submitted_seq and not self.async_detector.busy:
            if self.async_detector.submit(seq, frame):
                self._last_submitted_seq = seq
                self.submitted_frames += 1

    def _effective_detections(self, now: float) -> tuple[Detection, ...]:
        result = self.latest_result
        if not self.running or result is None:
            return ()
        size_ok = self._last_raw is None or result.frame_shape == self._last_raw.shape
        fresh = (
            size_ok
            and self._last_frame_seq - result.seq <= RESULT_STALE_FRAMES
            and now - result.completed_at <= RESULT_STALE_SECONDS
        )
        if fresh and result.detections:
            self._held = (result.detections[0], now)
            return result.detections
        if self._held is not None and now - self._held[1] <= DETECTION_HOLD_SECONDS:
            return (self._held[0],)
        return ()

    def _compose(self, now: float) -> np.ndarray | None:
        if self.running and self._last_raw is not None:
            display = self._last_raw.copy()
        elif self._paused_frame is not None:
            display = self._paused_frame.copy()
        elif self.config.headless and not self.running:
            return None
        else:
            display = self._placeholder()

        detections = self._effective_detections(now)
        if detections:
            draw_detections(display, detections)

        status, kind = self._status(now)
        resolution = (
            self.grabber.resolution if self.grabber is not None else (self.width, self.height)
        )
        capture_fps = self.grabber.capture_fps if self.grabber is not None else 0.0
        hud = HudInfo(
            status=status,
            status_kind=kind,
            resolution=resolution,
            capture_fps=capture_fps,
            display_fps=self._display_fps(now),
            processed_fps=self.async_detector.processed_fps,
            inference_ms=self.async_detector.avg_inference_ms,
            camera_label=_camera_label(self.source),
            model_label=self.config.model_path.name,
            conf=self.conf,
            n_detections=len(detections),
        )
        draw_hud(display, hud)

        if self.config.headless:
            return display

        if not self.running and self._error_text:
            draw_message(
                display,
                "CAMERA UNAVAILABLE",
                _short(self._error_text),
                color=(0, 165, 255),
            )
        elif not self.running and self.grabber is None and self._paused_frame is None:
            draw_message(
                display,
                "CAMERA STOPPED",
                "Press SPACE or click START CAMERA",
                color=(200, 200, 200),
            )
        elif self._ended:
            draw_message(display, "END OF VIDEO", "Source played to the end", color=(200, 200, 200))

        self._buttons = draw_controls(
            display,
            ControlState(
                running=self.running,
                camera_label=_camera_label(self.source),
                resolution=resolution,
                conf=self.conf,
            ),
        )

        if self._notice and now < self._notice_until:
            draw_toast(display, self._notice)
        if self.show_help:
            draw_help(display)
        return display

    def _status(self, now: float) -> tuple[str, str]:
        if not self.running:
            if self._error_text:
                return "CAMERA ERROR", "error"
            if self._ended:
                return "END OF VIDEO", "stopped"
            return "CAMERA STOPPED", "stopped"
        if (
            self.grabber is not None
            and not self.grabber.connected
            and not self.grabber.is_file_source
        ):
            return "CAMERA DISCONNECTED", "error"
        result = self.latest_result
        if result is None:
            return "STARTING CAMERA...", "stopped"
        age = now - result.completed_at
        if age > RESULT_STALE_SECONDS:
            return "BALL NOT DETECTED", "empty"
        if self._effective_detections(now):
            return "PICKLEBALL DETECTED", "detected"
        return "BALL NOT DETECTED", "empty"

    def _display_fps(self, now: float) -> float:
        times = [t for t in self._view_times if now - t <= 1.0]
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 0 else 0.0

    def _placeholder(self) -> np.ndarray:
        width = max(320, self.width)
        height = max(240, self.height)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (28, 28, 30)
        cv2.rectangle(
            frame, (0, 0), (width - 1, height - 1), (60, 60, 60), 2, cv2.LINE_AA
        )
        return frame

    def _write_video(self, display: np.ndarray) -> None:
        path = self.config.out_video
        if path is None:
            return
        height, width = display.shape[:2]
        if self._writer is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(path), fourcc, float(self.config.record_fps), (width, height)
            )
            if not self._writer.isOpened():
                print(f"[record] could not open {path}; recording disabled")
                self._writer = None
                self.config = self.config.with_updates(out_video=None)
                return
        self._writer.write(display)
        self._writer_written += 1

    # -- input -------------------------------------------------------------
    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        key = hit_test(self._buttons, x, y)
        if key == "toggle":
            self.stop_camera() if self.running else self.start_camera()
        elif key == "camera":
            self.cycle_camera()
        elif key == "resolution":
            self.cycle_resolution()
        elif key == "conf_down":
            self.change_confidence(-CONF_STEP)
        elif key == "conf_up":
            self.change_confidence(CONF_STEP)
        elif key == "exit":
            self.quit_requested = True

    def _handle_keyboard(self, key: int) -> None:
        if key in (ord("q"), 27):
            self.quit_requested = True
        elif key == ord(" "):
            self.stop_camera() if self.running else self.start_camera()
        elif key in (ord("c"), ord("n")):
            self.cycle_camera()
        elif key == ord("o"):
            self.select_camera()
        elif key == ord("r"):
            self.cycle_resolution()
        elif key in (ord("+"), ord("=")):
            self.change_confidence(CONF_STEP)
        elif key in (ord("-"), ord("_")):
            self.change_confidence(-CONF_STEP)
        elif key == ord("p"):
            self.save_snapshot()
        elif key == ord("f"):
            self.toggle_fullscreen()
        elif key == ord("h"):
            self.show_help = not self.show_help


def _tk_select_camera(max_index: int, current: int) -> int | None:
    """Small Tk dialog listing camera indexes; no slow probing is done here."""
    try:
        import tkinter as tk
    except Exception:
        return None
    try:
        root = tk.Tk()
    except Exception:
        return None
    root.title("Select camera")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    tk.Label(
        root,
        text="Choose a camera index.\nIf no image appears, try another index.",
        justify="left",
        padx=12,
        pady=8,
    ).pack(anchor="w")

    frame = tk.Frame(root)
    frame.pack(fill="both", padx=12)
    listbox = tk.Listbox(frame, height=min(max_index + 1, 9), width=32)
    scrollbar = tk.Scrollbar(frame, orient="vertical", command=listbox.yview)
    listbox.configure(yscrollcommand=scrollbar.set)
    listbox.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    for index in range(max_index + 1):
        suffix = "   (current)" if index == current else ""
        listbox.insert(tk.END, f"Camera {index}{suffix}")
    listbox.selection_set(current)

    result: dict[str, int | None] = {"value": None}

    def confirm(_event: object = None) -> None:
        selection = listbox.curselection()
        if selection:
            result["value"] = int(selection[0])
        root.destroy()

    def cancel() -> None:
        result["value"] = None
        root.destroy()

    buttons = tk.Frame(root, pady=8)
    buttons.pack()
    tk.Button(buttons, text="Start this camera", command=confirm, width=18).pack(
        side="left", padx=6
    )
    tk.Button(buttons, text="Cancel", command=cancel, width=10).pack(side="left", padx=6)
    listbox.bind("<Double-Button-1>", confirm)
    root.bind("<Return>", confirm)
    root.bind("<Escape>", lambda _e: cancel())
    root.mainloop()
    return result["value"]


__all__ = ["LiveApp", "list_cameras"]

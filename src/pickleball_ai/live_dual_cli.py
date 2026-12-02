"""Dual-camera live line caller with one unified decision.

This is the GUI/live entry point for the two-camera system.  Both USB cameras
are captured simultaneously, each has its own detector/tracker/bounce pipeline,
and their observations are fused into **one** IN / OUT / ON / UNCERTAIN ruling
in court coordinates.  Per-camera final calls are never shown.

The window shows:

* both live feeds with court boundary, detections, tracks and trajectory;
* the frame-time difference between the two feeds (sync status);
* per-camera capture/processing status and confidence;
* one prominent fused decision with court point, boundary distance,
  uncertainty, evidence status and the cameras that contributed.

Evidence stills, JSON and slow-motion replays for both cameras are written by
the existing :class:`~pickleball_ai.evidence.bounce_replay.EvidenceWriter`.
Press ``r`` to review the latest replay with pause / frame stepping.

Video files are processed synchronously so every frame is used.  Live sources
use the threaded capture path and always process the newest frame.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .camera.camera_manager import CameraManager
from .config import SystemConfig, default_config, load_config
from .datatypes import BounceDecision
from .decision.event_fusion import OnlineBounceAssembler
from .detection.ball_detector import ColourThresholdBallDetector
from .processing.dual_camera_processor import DualCameraProcessor

COLORS = {
    "IN": (0, 180, 0),
    "OUT": (0, 0, 220),
    "ON": (0, 200, 255),
    "UNCERTAIN": (0, 140, 255),
}
DEFAULT_COLOR = (205, 205, 205)
FRAME_FONT = cv2.FONT_HERSHEY_SIMPLEX
# How long the landing cross stays on the live frame.  The decision text stays
# visible longer (until the next call) because it is the main result.
CONTACT_MARKER_TTL_S = 6.0


class DualLiveLineCaller(DualCameraProcessor):
    """Two-camera processing pipeline plus a dual-feed GUI."""

    def __init__(
        self,
        config: SystemConfig,
        detector_factory: Optional[Callable[[str], object]] = None,
        output_dir: Optional[str | Path] = None,
        session_id: Optional[str] = None,
        headless: bool = False,
        record_path: Optional[str | Path] = None,
        display_width: int = 1600,
        verbose: bool = True,
    ) -> None:
        super().__init__(
            config,
            detector_factory=detector_factory,
            output_dir=output_dir,
            session_id=session_id,
            verbose=verbose,
        )
        self.headless = bool(headless)
        self.record_path = Path(record_path) if record_path else None
        self.display_width = max(640, int(display_width))
        self._all_files = all(not spec.is_live for spec in config.camera_specs())
        self._manager: Optional[CameraManager] = None
        self._assembler = OnlineBounceAssembler(params=self.decision_params)
        self._latest_frames: dict[str, tuple[np.ndarray, int, float]] = {}
        self._latest_ts: dict[str, float] = {}
        self._process_ms: dict[str, float] = {}
        self._last_display: Optional[np.ndarray] = None
        self._latest_decision: Optional[BounceDecision] = None
        self._latest_decision_at = 0.0
        self._next_replay_camera = "camera1"
        self._started_at = time.monotonic()
        self._display_frames = 0
        self._show_help = False
        self._exit_requested = False
        self._window = "Pickleball AI - unified dual-camera line call"
        self._writer: Optional[cv2.VideoWriter] = None
        self._writer_size: Optional[tuple[int, int]] = None
        self._writer_fps = max(1.0, float(config.cameras["camera1"].fps))
        self._render_interval = 1.0 / self._writer_fps
        self._last_render_at = 0.0
        self._psutil = None
        try:  # optional, only for the status line
            import psutil  # type: ignore

            self._psutil = psutil
            psutil.cpu_percent(interval=None)
        except Exception:
            self._psutil = None

    # -- decision hook -----------------------------------------------------
    def _emit(self, group, origin: float = 0.0):
        decision = super()._emit(group, origin=origin)
        if decision is not None:
            self._latest_decision = decision
            self._latest_decision_at = time.monotonic()
        return decision

    # -- run ---------------------------------------------------------------
    def run(self, max_seconds: float = 0.0) -> int:
        self._started_at = time.monotonic()
        self._mode = "live-dual" if not self._all_files else "file-dual"
        if not self.headless:
            cv2.namedWindow(
                self._window,
                cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0),
            )
            cv2.resizeWindow(
                self._window,
                self.display_width,
                max(420, int(self.display_width * 0.62)),
            )
        try:
            if self._all_files:
                code = self._run_files(max_seconds=max_seconds)
            else:
                code = self._run_live(max_seconds=max_seconds)
        finally:
            self._finalize()
            self._shutdown_display()
        self._save_summary()
        return code

    def _set_origins(self, live: bool) -> None:
        # Each pipeline uses its own origin: live frames are relative to the
        # moment capture started, while file frames keep their media timeline.
        now = time.monotonic()
        specs = {spec.camera_id: spec for spec in self.config.camera_specs()}
        for camera_id, pipe in self.pipelines.items():
            is_live = bool(live and specs[camera_id].is_live)
            pipe.time_origin = now if is_live else 0.0
            pipe.record_in_process = not is_live

    def _process_frame(
        self, camera_id: str, frame: np.ndarray, index: int, timestamp: float, now: float
    ) -> None:
        self._latest_frames[camera_id] = (frame, index, timestamp)
        self._latest_ts[camera_id] = timestamp
        started = time.perf_counter()
        candidates = self.pipelines[camera_id].process_frame(
            frame, index, timestamp
        )
        self._process_ms[camera_id] = (time.perf_counter() - started) * 1000.0
        for candidate in candidates:
            group = self._assembler.add(candidate, now)
            if group:
                self._emit(group)

    def _flush_pipelines(self) -> None:
        for cid, pipe in self.pipelines.items():
            self.calibrations[cid] = pipe.calibration
            for candidate in pipe.flush():
                group = self._assembler.add(candidate, time.monotonic())
                if group:
                    self._emit(group)
        for group in self._assembler.flush():
            self._emit(group)

    def _run_files(self, max_seconds: float = 0.0) -> int:
        specs = self.config.camera_specs()
        manager = CameraManager(specs, threaded=False)
        self._manager = manager
        opened = manager.open_synchronous()
        self._print(
            "Sources: "
            + ", ".join(
                f"{cid}={'ok' if ok else 'FAILED'}" for cid, ok in opened.items()
            )
        )
        if not any(opened.values()):
            errors = {
                cid: manager.sources[cid].status.error for cid in manager.sources
            }
            self._print(f"[error] no camera source could be opened: {errors}")
            self._runtime_status = manager.status()
            manager.stop()
            self.exit_code = 1
            return 1

        self._set_origins(live=False)
        active = {cid for cid, ok in opened.items() if ok}
        max_frames = int(self.config.processing.max_frames)
        started = time.monotonic()
        try:
            while active and not self._exit_requested:
                loop_start = time.monotonic()
                for cid in list(active):
                    pipe = self.pipelines[cid]
                    source = manager.sources[cid]
                    if max_frames > 0 and pipe.frames_seen >= max_frames:
                        source.close()
                        active.discard(cid)
                        continue
                    item = source.read_next()
                    if item is None:
                        active.discard(cid)
                        continue
                    frame, index, ts = item
                    self._process_frame(cid, frame, index, ts, time.monotonic())
                self._maybe_render(time.monotonic())
                if max_seconds > 0 and time.monotonic() - started >= max_seconds:
                    self._print("[info] max_seconds reached")
                    break
                if self.headless or self._exit_requested:
                    continue
                # Keep the GUI at the source frame rate for file playback.
                target = 1.0 / max(1.0, self._writer_fps)
                remaining = target - (time.monotonic() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
        except KeyboardInterrupt:
            self._print("[info] interrupted")
        finally:
            self._runtime_status = manager.status()
            manager.stop()

        self._flush_pipelines()
        return self.exit_code

    def _run_live(self, max_seconds: float = 0.0) -> int:
        specs = self.config.camera_specs()
        self._set_origins(live=True)
        callbacks = {
            cid: (
                lambda frame, idx, ts, _cid=cid: self.pipelines[_cid].record_frame(
                    frame, idx, ts
                )
            )
            for cid in self.pipelines
        }
        manager = CameraManager(specs, threaded=True, on_frame=callbacks)
        self._manager = manager
        started = manager.start()
        self._print(
            "Sources: "
            + ", ".join(
                f"{cid}={'ok' if ok else 'FAILED'}" for cid, ok in started.items()
            )
        )
        if not any(started.values()):
            self._print("[error] neither camera could be opened")
            self._runtime_status = manager.status()
            manager.stop()
            self.exit_code = 1
            return 1

        last_index = {cid: -1 for cid in self.pipelines}
        max_frames = int(self.config.processing.max_frames)
        started_at = time.monotonic()
        try:
            while not self._exit_requested:
                now = time.monotonic()
                for cid, pipe in self.pipelines.items():
                    stream = manager.streams.get(cid)
                    if stream is None:
                        continue
                    if max_frames > 0 and pipe.processed_frames >= max_frames:
                        continue
                    frame, index, ts = stream.latest()
                    if frame is None or index == last_index[cid]:
                        continue
                    last_index[cid] = index
                    self._process_frame(cid, frame, index, ts, now)
                for group in self._assembler.finalize_ready(now):
                    self._emit(group)
                self._maybe_render(now)

                if max_seconds > 0 and now - started_at >= max_seconds:
                    self._print("[info] max_seconds reached")
                    break
                if max_frames > 0 and all(
                    pipe.processed_frames >= max_frames
                    for pipe in self.pipelines.values()
                ):
                    self._print("[info] max_frames reached")
                    break
                if all(
                    manager.streams[cid].eof or not started.get(cid, False)
                    for cid in manager.streams
                ):
                    self._print("[info] both sources ended")
                    break
                time.sleep(0.002)
        except KeyboardInterrupt:
            self._print("[info] interrupted")
        finally:
            self._runtime_status = manager.status()
            manager.stop()

        self._flush_pipelines()
        return self.exit_code

    # -- status ------------------------------------------------------------
    def _camera_status(self, camera_id: str) -> str:
        manager = self._manager
        if manager is not None:
            stream = manager.streams.get(camera_id)
            if stream is not None:
                if stream.eof:
                    return "EOF"
                if not stream.connected:
                    return "RECONNECT" if stream.reconnects else "WAIT"
                return "LIVE"
            source = manager.sources.get(camera_id)
            if source is not None:
                if source.status.eof:
                    return "EOF"
                if not source.status.connected:
                    return "CLOSED"
                return "PLAY"
        return "WAIT"

    def _camera_metrics(self, camera_id: str) -> tuple[float, int, float, int]:
        pipe = self.pipelines[camera_id]
        elapsed = max(1e-6, time.monotonic() - self._started_at)
        fps = pipe.processed_frames / elapsed
        dets = pipe.last_detections
        conf = float(np.mean([d.conf for d in dets])) if dets else 0.0
        skipped = 0
        if self._manager is not None:
            stream = self._manager.streams.get(camera_id)
            if stream is not None:
                skipped = max(0, stream.frames_read - pipe.frames_seen)
        return fps, len(dets), conf, skipped

    def _sync_state(self) -> tuple[Optional[float], str]:
        manager = self._manager
        if manager is None or len(self._latest_ts) < 2:
            return None, "WAITING"
        adjusted = {
            cid: self.pipelines[cid].adjust_time(ts)
            for cid, ts in self._latest_ts.items()
            if cid in self.pipelines
        }
        if len(adjusted) < 2:
            return None, "WAITING"
        delta = abs(adjusted["camera1"] - adjusted["camera2"])
        tolerance = max(0.001, float(self.config.processing.sync_tolerance_s))
        return delta, "SYNCED" if delta <= tolerance else "LAG"

    # -- rendering ---------------------------------------------------------
    def _annotate_frame(self, camera_id: str, frame: np.ndarray, now: float) -> np.ndarray:
        display = frame.copy()
        pipe = self.pipelines[camera_id]
        calibration = pipe.calibration
        if calibration is not None:
            try:
                polygon = np.round(calibration.boundary_polygon_px()).astype(np.int32)
                cv2.polylines(display, [polygon], True, (0, 255, 255), 2, cv2.LINE_AA)
            except Exception:
                pass

        for detection in pipe.last_detections:
            p1 = (int(round(detection.x1)), int(round(detection.y1)))
            p2 = (int(round(detection.x2)), int(round(detection.y2)))
            cv2.rectangle(display, p1, p2, (0, 220, 0), 2, cv2.LINE_AA)
            cv2.putText(
                display,
                f"{detection.conf:.2f}",
                (p1[0], max(12, p1[1] - 4)),
                FRAME_FONT,
                0.42,
                (0, 220, 0),
                1,
                cv2.LINE_AA,
            )

        for track in pipe.tracker.tracks.values():
            if track.hits < max(1, pipe.tracker.min_hits):
                continue
            cx, cy = track.position
            cv2.circle(
                display,
                (int(round(cx)), int(round(cy))),
                max(3, int(round(track.radius_px))),
                (255, 180, 0),
                1,
                cv2.LINE_AA,
            )
            vx, vy = track.velocity
            tip = (int(round(cx + vx * 0.08)), int(round(cy + vy * 0.08)))
            cv2.arrowedLine(
                display,
                (int(round(cx)), int(round(cy))),
                tip,
                (255, 180, 0),
                1,
                cv2.LINE_AA,
                tipLength=0.25,
            )
            trail = list(track.history)[-30:]
            if len(trail) >= 2:
                points = np.array(
                    [(int(round(s.cx)), int(round(s.cy))) for s in trail],
                    dtype=np.int32,
                )
                cv2.polylines(display, [points], False, (255, 180, 0), 1, cv2.LINE_AA)

        decision = self._latest_decision
        if (
            decision is not None
            and now - self._latest_decision_at <= CONTACT_MARKER_TTL_S
        ):
            for observation in decision.observations:
                if observation.camera_id != camera_id:
                    continue
                cu, cv_ = observation.contact_px
                trail = [
                    (int(round(s.cx)), int(round(s.cy))) for s in observation.samples
                ]
                if len(trail) >= 2:
                    cv2.polylines(
                        display,
                        [np.array(trail, dtype=np.int32)],
                        False,
                        (0, 210, 255),
                        2,
                        cv2.LINE_AA,
                    )
                cv2.drawMarker(
                    display,
                    (int(round(cu)), int(round(cv_))),
                    (255, 0, 255),
                    cv2.MARKER_CROSS,
                    24,
                    2,
                )
                cv2.putText(
                    display,
                    "ground contact",
                    (int(round(cu)) + 8, int(round(cv_)) + 6),
                    FRAME_FONT,
                    0.5,
                    (255, 0, 255),
                    1,
                    cv2.LINE_AA,
                )

        self._draw_camera_band(display, camera_id)
        return display

    def _draw_camera_band(self, display: np.ndarray, camera_id: str) -> None:
        width = display.shape[1]
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (width, 58), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)
        status = self._camera_status(camera_id)
        color = (0, 220, 0) if status in ("LIVE", "PLAY") else (0, 180, 255)
        fps, count, conf, skipped = self._camera_metrics(camera_id)
        cv2.putText(
            display,
            f"{camera_id.upper()}  {status}",
            (10, 22),
            FRAME_FONT,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )
        latency = self._process_ms.get(camera_id, 0.0)
        detail = (
            f"proc {fps:4.1f} fps   latency {latency:5.1f} ms"
            f"   det {count:2d}   conf {conf:.2f}   skipped {skipped}"
        )
        cv2.putText(
            display,
            detail,
            (10, 46),
            FRAME_FONT,
            0.44,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )

    def _placeholder(self, width: int, height: int, text: str) -> np.ndarray:
        tile = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(
            tile,
            text,
            (16, height // 2),
            FRAME_FONT,
            0.7,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        return tile

    def compose_display(self, now: float) -> Optional[np.ndarray]:
        tiles: dict[str, np.ndarray] = {}
        for camera_id in ("camera1", "camera2"):
            item = self._latest_frames.get(camera_id)
            if item is not None:
                tiles[camera_id] = self._annotate_frame(camera_id, item[0], now)
        if not tiles:
            return self._last_display

        first = next(iter(tiles.values()))
        source_h, source_w = first.shape[:2]
        available = self.display_width - 12
        tile_w = max(320, available // 2)
        tile_h = max(180, int(round(tile_w * source_h / max(1, source_w))))
        tile_h = min(tile_h, int(tile_w * 0.8))
        panel_h = 196
        gap = 8
        canvas_w = tile_w * 2 + 12
        canvas_h = tile_h + gap + panel_h
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        for index, camera_id in enumerate(("camera1", "camera2")):
            tile = tiles.get(camera_id)
            if tile is None:
                tile = self._placeholder(
                    tile_w, tile_h, f"{camera_id} waiting for frames..."
                )
            else:
                tile = cv2.resize(tile, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            x = 4 + index * (tile_w + 4)
            canvas[0:tile_h, x : x + tile_w] = tile

        panel = canvas[tile_h + gap :, :]
        self._draw_panel(panel, now)
        if self._show_help:
            self._draw_help(canvas)
        return canvas

    def _draw_panel(self, panel: np.ndarray, now: float) -> None:
        height, width = panel.shape[:2]
        cv2.rectangle(panel, (0, 0), (width, height), (18, 18, 18), -1)
        cv2.line(panel, (0, 0), (width, 0), (70, 70, 70), 1)
        decision = self._latest_decision
        if decision is None:
            cv2.putText(
                panel,
                "UNIFIED DECISION  -  waiting for the first ground contact",
                (16, 28),
                FRAME_FONT,
                0.62,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                "WAITING",
                (16, 100),
                FRAME_FONT,
                2.2,
                (170, 170, 170),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                "Both feeds run independently; a call is issued only after the "
                "per-camera observations are paired and fused in court coordinates.",
                (16, 132),
                FRAME_FONT,
                0.46,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            self._draw_status_line(panel, now)
            return

        label = decision.display_technical
        color = COLORS.get(label, DEFAULT_COLOR)
        age = max(0.0, now - self._latest_decision_at)
        header = "UNIFIED DECISION  -  both cameras fused in court feet"
        if age > 8.0:
            header += f"   (last call {age:.0f}s ago)"
        cv2.putText(
            panel,
            header,
            (16, 26),
            FRAME_FONT,
            0.55,
            (205, 205, 205),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            label,
            (16, 102),
            FRAME_FONT,
            2.2,
            color,
            4,
            cv2.LINE_AA,
        )
        text_w = cv2.getTextSize(label, FRAME_FONT, 2.2, 4)[0][0]
        official_color = (0, 200, 0) if decision.official == "IN" else (
            (0, 0, 220) if decision.official == "OUT" else (0, 140, 255)
        )
        cv2.putText(
            panel,
            f"official: {decision.official}",
            (min(width - 250, 34 + text_w), 88),
            FRAME_FONT,
            0.86,
            official_color,
            2,
            cv2.LINE_AA,
        )
        if label == "ON":
            cv2.putText(
                panel,
                "ON counts as IN",
                (min(width - 250, 34 + text_w), 116),
                FRAME_FONT,
                0.52,
                (0, 220, 0),
                1,
                cv2.LINE_AA,
            )

        detail_one = f"{decision.label}   t={decision.timestamp_text}"
        if decision.contact_court_ft is not None:
            x_ft, y_ft = decision.contact_court_ft
            detail_one += f"   contact=({x_ft:.2f}, {y_ft:.2f}) ft"
        if decision.nearest_line:
            detail_one += f"   nearest={decision.nearest_line}"
        if decision.signed_distance_ft is not None:
            detail_one += f"   signed={decision.signed_distance_ft:+.2f} ft"
        detail_one += f"   uncertainty=+/-{decision.uncertainty_ft:.2f} ft"
        cv2.putText(
            panel,
            detail_one,
            (16, 130),
            FRAME_FONT,
            0.46,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        detail_two = (
            f"evidence={decision.evidence_status}   score={decision.evidence_score:.2f}"
            f"   refinement={decision.refinement}"
            f"   cameras={'+'.join(decision.cameras) or 'none'}"
        )
        cv2.putText(
            panel,
            detail_two,
            (16, 150),
            FRAME_FONT,
            0.46,
            (205, 205, 205),
            1,
            cv2.LINE_AA,
        )
        self._draw_status_line(panel, now)

    def _draw_status_line(self, panel: np.ndarray, now: float) -> None:
        height, width = panel.shape[:2]
        delta, sync_label = self._sync_state()
        if delta is None:
            sync_text = f"sync {sync_label}"
        else:
            sync_text = f"sync {sync_label} {delta * 1000.0:.0f} ms"
        fps1, _, _, skip1 = self._camera_metrics("camera1")
        fps2, _, _, skip2 = self._camera_metrics("camera2")
        system_text = ""
        if self._psutil is not None:
            try:
                system_text = (
                    f"   cpu {self._psutil.cpu_percent(interval=None):.0f}%"
                    f"   ram {self._psutil.virtual_memory().percent:.0f}%"
                )
            except Exception:
                system_text = ""
        status = (
            f"{sync_text}   cam1 {fps1:.0f}fps skip {skip1}"
            f"   cam2 {fps2:.0f}fps skip {skip2}{system_text}"
        )
        cv2.putText(
            panel,
            status,
            (16, height - 24),
            FRAME_FONT,
            0.43,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        help_text = "q quit   r replay  1/2 replay camera  p snapshot  h help"
        cv2.putText(
            panel,
            help_text,
            (16, height - 8),
            FRAME_FONT,
            0.40,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )

    def _draw_help(self, canvas: np.ndarray) -> None:
        lines = [
            "q / ESC : quit",
            "r       : replay the latest decision",
            "1 / 2   : choose camera 1 or 2 for the replay",
            "space   : pause / resume inside replay",
            "left/right : step one frame in replay",
            "p       : save a snapshot of this view",
            "h       : toggle this help",
            "Evidence stills, JSON and replays are written for both cameras.",
        ]
        box_w = min(canvas.shape[1] - 30, 560)
        box_h = 34 + 26 * len(lines)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (15, 15), (15 + box_w, 15 + box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
        for index, line in enumerate(lines):
            cv2.putText(
                canvas,
                line,
                (28, 44 + index * 26),
                FRAME_FONT,
                0.5,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )

    # -- display / input ---------------------------------------------------
    def _maybe_render(self, now: float) -> None:
        if self.headless and self.record_path is None:
            return
        if now - self._last_render_at < self._render_interval:
            return
        self._last_render_at = now
        display = self.compose_display(now)
        if display is None:
            return
        self._last_display = display
        self._display_frames += 1
        if self.record_path is not None:
            self._write_video(display)
        if self.headless:
            return
        cv2.imshow(self._window, display)
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            self._handle_key(key, now)

    def _handle_key(self, key: int, now: float) -> None:
        if key in (ord("q"), 27):
            self._exit_requested = True
        elif key == ord("p"):
            self._snapshot()
        elif key == ord("h"):
            self._show_help = not self._show_help
        elif key == ord("1"):
            self._next_replay_camera = "camera1"
            self._print("[gui] replay camera = camera1")
        elif key == ord("2"):
            self._next_replay_camera = "camera2"
            self._print("[gui] replay camera = camera2")
        elif key == ord("r"):
            self._open_replay()

    def _snapshot(self) -> None:
        if self._last_display is None:
            return
        folder = self.session_dir / "snapshots"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"dual_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(str(path), self._last_display)
        self._print(f"[snapshot] {path}")

    def _write_video(self, display: np.ndarray) -> None:
        if self.record_path is None:
            return
        height, width = display.shape[:2]
        if self._writer is None:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = cv2.VideoWriter(
                str(self.record_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self._writer_fps,
                (width, height),
            )
            if not self._writer.isOpened():
                self._print(f"[record] could not open {self.record_path}")
                self._writer = None
                self.record_path = None
                return
            self._writer_size = (width, height)
        elif self._writer_size != (width, height):
            display = cv2.resize(display, self._writer_size)
        self._writer.write(display)

    def _open_replay(self) -> None:
        decision = self._latest_decision
        if decision is None:
            self._print("[gui] no decision yet; nothing to replay")
            return
        paths = dict(decision.replay_paths)
        if not paths:
            self._print("[gui] the latest decision has no replay files")
            return
        camera_id = (
            self._next_replay_camera
            if self._next_replay_camera in paths
            else sorted(paths)[0]
        )
        path = Path(paths[camera_id])
        if not path.exists():
            self._print(f"[gui] replay file not found: {path}")
            return
        if self.headless:
            self._print(f"[gui] replay available: {path}")
            return
        self._play_replay(path, f"Replay {decision.label} - {camera_id}", camera_id)

    def _play_replay(self, path: Path, title: str, camera_id: str) -> None:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            self._print(f"[gui] could not open replay: {path}")
            capture.release()
            return
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 15.0)
        delay = max(10, int(1000.0 / max(1.0, fps)))
        index = 0
        paused = False
        try:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            while True:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                text = (
                    f"{title}   frame {index + 1}/{total or '?'}"
                    f"   {'PAUSED' if paused else 'playing'}"
                    "   space pause   left/right step   q close"
                )
                cv2.putText(
                    frame,
                    text,
                    (10, frame.shape[0] - 12),
                    FRAME_FONT,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(title, frame)
                key = cv2.waitKey(delay if not paused else 30) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                elif key in (81, ord("a")):
                    index = max(0, index - 1)
                    paused = True
                elif key in (83, ord("d")):
                    index = min(max(0, total - 1), index + 1)
                    paused = True
                elif not paused:
                    index += 1
                    if total and index >= total:
                        index = 0
        finally:
            capture.release()
            cv2.destroyWindow(title)

    def _shutdown_display(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if not self.headless:
            cv2.destroyAllWindows()

    # -- summary -----------------------------------------------------------
    def _finalize_stats(self) -> None:
        super()._finalize_stats()
        self.summary["gui"] = {
            "mode": self._mode,
            "display_width": self.display_width,
            "headless": self.headless,
            "record_path": None if self.record_path is None else str(self.record_path),
            "latest_decision": (
                None
                if self._latest_decision is None
                else self._latest_decision.to_dict()
            ),
        }
        self.summary["limitations"] = [
            "Both cameras must be calibrated independently before stereo refinement.",
            "The unified call is an evidence-based estimate, not a certified referee decision.",
            "Synthetic validation is deterministic; real-camera accuracy still needs labelled footage.",
            "A single viewpoint near a boundary is reported UNCERTAIN, never forced.",
        ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser(project_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pickleball-dual-line-caller",
        description=(
            "Dual-camera live line caller. Both feeds are processed at the "
            "same time and fused into one IN / OUT / ON / UNCERTAIN call."
        ),
    )
    parser.add_argument(
        "--config",
        default=str(project_root / "config" / "settings.yaml"),
        help="YAML settings file",
    )
    parser.add_argument("--camera1", type=int, help="Camera 1 device index")
    parser.add_argument("--camera2", type=int, help="Camera 2 device index")
    parser.add_argument("--video1", help="Camera 1 video file or RTSP URL")
    parser.add_argument("--video2", help="Camera 2 video file or RTSP URL")
    parser.add_argument("--cal1", help="Court calibration JSON for camera 1")
    parser.add_argument("--cal2", help="Court calibration JSON for camera 2")
    parser.add_argument("--intrinsics1", help="Camera 1 intrinsics JSON")
    parser.add_argument("--intrinsics2", help="Camera 2 intrinsics JSON")
    parser.add_argument("--model", help="YOLO weights path")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--conf", type=float)
    parser.add_argument("--device", help="auto, cpu, cuda:0, mps")
    parser.add_argument("--width", type=int, help="Capture width for both cameras")
    parser.add_argument("--height", type=int, help="Capture height for both cameras")
    parser.add_argument("--fps", type=int)
    parser.add_argument("--backend", help="Capture backend: auto, dshow, msmf, ...")
    parser.add_argument("--loop", action="store_true", help="Loop video files")
    parser.add_argument(
        "--detector",
        choices=("yolo", "color"),
        default="yolo",
        help="color is only for synthetic smoke tests",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--session-id")
    parser.add_argument("--record", help="Write the composed dual view to an MP4")
    parser.add_argument("--headless", action="store_true", help="No window (tests)")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--display-width", type=int, default=1600)
    parser.add_argument(
        "--ball-radius",
        dest="ball_radius",
        type=float,
        help="Ball radius in feet (synthetic data may differ from the default)",
    )
    parser.add_argument(
        "--no-auto-calibrate",
        dest="auto_calibrate",
        action="store_false",
        default=None,
        help="Do not fall back to automatic court detection",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def _resolve_config_path(value: str, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return (root / path).resolve()


def _apply_source(
    config: SystemConfig,
    camera_id: str,
    device_index: Optional[int],
    video: Optional[str],
    args: argparse.Namespace,
) -> None:
    camera = config.cameras[camera_id]
    if device_index is not None and video is not None:
        raise ValueError(f"give either a device index or a video for {camera_id}")
    if device_index is not None:
        camera.source = int(device_index)
    if video is not None:
        path = Path(video)
        if not path.exists() and not video.lower().startswith(
            ("rtsp://", "rtmp://", "http://", "https://", "udp://")
        ):
            raise ValueError(f"{camera_id} video does not exist: {video}")
        camera.source = str(path.resolve()) if path.exists() else video
    if args.width is not None:
        camera.width = int(args.width)
    if args.height is not None:
        camera.height = int(args.height)
    if args.fps is not None:
        camera.fps = int(args.fps)
    if args.backend is not None:
        camera.backend = str(args.backend)
    if args.loop:
        camera.loop = True


def main(argv: Optional[list[str]] = None, project_root: Optional[Path] = None) -> int:
    root = Path(project_root or Path.cwd()).resolve()
    parser = _build_parser(root)
    args = parser.parse_args(argv)

    config_path = _resolve_config_path(args.config, root)
    if config_path.exists():
        config = load_config(config_path, project_root=root)
    else:
        config = default_config(root)
        print(f"[warn] settings file not found ({config_path}); using defaults")

    try:
        _apply_source(config, "camera1", args.camera1, args.video1, args)
        _apply_source(config, "camera2", args.camera2, args.video2, args)
    except ValueError as exc:
        print(f"[error] {exc}")
        return 2

    if args.cal1:
        config.cameras["camera1"].calibration = str(Path(args.cal1).resolve())
    if args.cal2:
        config.cameras["camera2"].calibration = str(Path(args.cal2).resolve())
    if args.intrinsics1:
        config.cameras["camera1"].intrinsics = str(Path(args.intrinsics1).resolve())
    if args.intrinsics2:
        config.cameras["camera2"].intrinsics = str(Path(args.intrinsics2).resolve())
    if args.model:
        config.model.path = args.model
    if args.imgsz is not None:
        config.model.imgsz = int(args.imgsz)
    if args.conf is not None:
        config.model.conf = float(args.conf)
    if args.device is not None:
        config.model.device = str(args.device)
    if args.output_dir:
        config.evidence.output_dir = str(Path(args.output_dir).resolve())
    if args.max_frames is not None:
        config.processing.max_frames = int(args.max_frames)
    if args.ball_radius is not None:
        config.court.ball_radius_ft = float(args.ball_radius)
    if args.auto_calibrate is not None:
        config.court.auto_detect = bool(args.auto_calibrate)
    if args.quiet:
        config.processing.quiet = True

    if args.detector == "yolo" and not config.model_path.exists():
        print(f"[error] model weights not found: {config.model_path}")
        return 2

    factory = (
        (lambda _cid: ColourThresholdBallDetector())
        if args.detector == "color"
        else None
    )
    session_id = args.session_id or time.strftime("dual_%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else config.output_dir
    caller = DualLiveLineCaller(
        config,
        detector_factory=factory,
        output_dir=output_dir,
        session_id=session_id,
        headless=args.headless,
        record_path=args.record,
        display_width=args.display_width,
        verbose=not config.processing.quiet,
    )
    return caller.run(max_seconds=args.max_seconds)


if __name__ == "__main__":
    raise SystemExit(main())

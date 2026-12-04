"""Single-camera live line caller on top of the existing AI pipeline.

This is the GUI/live entry point that closes the loop missing from the legacy
``pickleball_live`` demo: it shows court lines, ball detections and tracks,
bounce phase, the IN/OUT/ON decision and the estimated ground-contact point,
and it writes an evidence still plus a slow-motion replay per landing.

USB cameras, video files and RTSP URLs all go through the same
``pickleball_live.camera.FrameGrabber`` capture thread.  Two-camera sessions
still belong to ``python -m pickleball_ai.cli``; this app intentionally scores
one camera and marks its evidence as monocular.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from pickleball_live.camera import FrameGrabber

from .calibration.camera_calibration import CameraIntrinsics
from .calibration.court_calibration import CourtCalibration
from .config import SystemConfig, load_config
from .datatypes import BounceCandidate, BounceDecision
from .decision.landing_decision import DecisionContext, LandingDecisionEngine
from .detection.ball_detector import BallDetector, ColourThresholdBallDetector, describe_device
from .evidence.bounce_replay import EvidenceWriter
from .evidence.decision_history import DecisionHistory, format_timestamp
from .processing.dual_camera_processor import CameraPipeline

COLORS = {
    "IN": (0, 180, 0),
    "OUT": (0, 0, 220),
    "ON": (0, 200, 255),
    "UNCERTAIN": (0, 140, 255),
}
PHASE_TTL_S = 0.8
DECISION_TTL_S = 6.0
# Keep the final frame on screen briefly so a decision produced at the end of
# a clip is actually readable instead of dying with the window.
EOF_REVIEW_HOLD_S = 2.0


def _parse_source(value: Optional[str], default: Union[int, str]) -> Union[int, str]:
    if value is None:
        return default
    text = str(value).strip()
    return int(text) if text.isdigit() else text


def _load_calibration(path: Optional[Path]) -> Optional[CourtCalibration]:
    if path is None or not path.exists():
        return None
    return CourtCalibration.load(path)


def _load_intrinsics(path: Optional[Path]) -> Optional[CameraIntrinsics]:
    if path is None or not path.exists():
        return None
    return CameraIntrinsics.load(path)


class LiveLineCaller:
    def __init__(
        self,
        config: SystemConfig,
        source: Union[int, str],
        calibration: Optional[CourtCalibration],
        intrinsics: Optional[CameraIntrinsics],
        output_dir: Path,
        session_id: str,
        detector_name: str = "yolo",
        record_path: Optional[Path] = None,
        headless: bool = False,
    ) -> None:
        self.config = config
        self.source = source
        self.headless = headless
        self.session_dir = (output_dir / session_id).resolve()
        self.session_dir.mkdir(parents=True, exist_ok=True)
        cam = config.cameras["camera1"]
        self.width, self.height = int(cam.width), int(cam.height)
        self.fps = int(cam.fps)

        if detector_name == "color":
            detector = ColourThresholdBallDetector()
            print("[device] ball detector: colour threshold (no neural weights)", flush=True)
        else:
            print(f"[device] ball detector: {describe_device(config.model.device)}", flush=True)
            detector = BallDetector(
                config.model_path,
                imgsz=config.model.imgsz,
                conf=config.model.conf,
                iou=config.model.iou,
                device=config.model.device,
                max_det=config.model.max_det,
                recovery_conf=config.model.recovery_conf,
            )
        spec = config.camera_specs()[0]
        spec = type(spec)(
            camera_id=spec.camera_id,
            source=source,
            width=self.width,
            height=self.height,
            fps=self.fps,
            backend=spec.backend,
            loop=spec.loop,
            time_offset_s=spec.time_offset_s,
        )
        self.calibration = calibration
        self.pipeline = CameraPipeline(
            "camera1",
            spec,
            config,
            calibration,
            detector,
            intrinsics,
            segmenter=None,
        )
        self.pipeline.record_in_process = True
        self.engine = LandingDecisionEngine(config.court_spec(), config.decision.to_params())
        self.evidence = EvidenceWriter(config.evidence.to_params(self.session_dir))
        self.history = DecisionHistory(
            self.session_dir,
            session_id,
            camera_info={
                "camera1": {
                    "source": str(source),
                    "calibration": None
                    if calibration is None
                    else calibration.to_dict(),
                }
            },
            court_info={
                "length_ft": config.court.length_ft,
                "width_ft": config.court.width_ft,
                "line_width_ft": config.court.line_width_ft,
            },
        )
        self.grabber: Optional[FrameGrabber] = None
        self.record_path = record_path
        self._writer: Optional[cv2.VideoWriter] = None
        self._writer_written = 0
        self._last_seq = -1
        self._origin: Optional[float] = None
        self._pending: deque[tuple[float, BounceCandidate, BounceDecision]] = deque()
        self.latest_decision: Optional[BounceDecision] = None
        self.latest_decision_at = 0.0
        self.latest_contact: Optional[BounceCandidate] = None
        self.latest_phase = ""
        self.latest_phase_at = 0.0
        self._next_event = 1
        self._last_display: Optional[np.ndarray] = None
        self._view_times: deque[float] = deque(maxlen=240)
        self._started_at = 0.0
        self._window = "Pickleball Line Caller"
        self._show_help = False
        self._finished = False

    # -- lifecycle ---------------------------------------------------------
    def run(self, max_seconds: float = 0.0) -> int:
        pace = None if isinstance(self.source, int) else float(self.fps)
        self.grabber = FrameGrabber(
            self.source,
            self.width,
            self.height,
            self.fps,
            self.config.cameras["camera1"].backend,
            pace_fps=pace,
            loop=self.config.cameras["camera1"].loop,
            ordered=True,
        )
        if not self.grabber.start():
            print(f"[error] could not open {self.source}: {self.grabber.error}")
            return 2
        actual = self.grabber.resolution
        if actual[0] > 0 and actual[1] > 0:
            self.width, self.height = actual
        if not self.headless:
            cv2.namedWindow(self._window, cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0))
            cv2.resizeWindow(self._window, self.width, self.height)
        self._started_at = time.monotonic()
        print(
            f"[live] source={self.source} calibration="
            f"{'none' if self.calibration is None else self.calibration.source} "
            f"session={self.session_dir}"
        )
        ordered = self.grabber.ordered
        try:
            while True:
                now = time.monotonic()
                frame = None
                if ordered:
                    frame, seq, ts = self.grabber.read_next(timeout=0.05)
                    if frame is not None:
                        self._process(frame, seq, ts, now)
                else:
                    frame, seq, ts = self.grabber.read_latest()
                    if frame is not None and seq != self._last_seq:
                        self._last_seq = seq
                        self._process(frame, seq, ts, now)
                self._drain_pending(force=False)
                display = self._compose(now)
                if display is not None:
                    self._last_display = display
                    if self.record_path is not None:
                        self._write_video(display)
                    if not self.headless:
                        cv2.imshow(self._window, display)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break
                        if key == ord("p"):
                            self._snapshot()
                        if key == ord("h"):
                            self._show_help = not self._show_help
                if max_seconds > 0 and now - self._started_at >= max_seconds:
                    break
                if ordered:
                    if frame is None and self.grabber.eof and self.grabber.pending_frames == 0:
                        break
                elif self.grabber.eof:
                    break
                if self.headless:
                    time.sleep(0.0 if ordered else 0.001)
        except KeyboardInterrupt:
            pass
        finally:
            self._finish_stream()
            self._shutdown()
        return 0

    def _finish_stream(self) -> None:
        """Flush trailing candidates and hold the last decision on screen."""
        if self._finished:
            return
        self._finished = True
        now = time.monotonic()
        for candidate in self.pipeline.flush():
            self._handle_candidate(candidate)
        self._drain_pending(force=True)
        if self.headless or self.latest_decision is None:
            return
        display = self._compose(time.monotonic())
        if display is None:
            return
        self._last_display = display
        cv2.imshow(self._window, display)
        deadline = time.monotonic() + EOF_REVIEW_HOLD_S
        while time.monotonic() < deadline:
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break

    def _shutdown(self) -> None:
        if self.grabber is not None:
            self.grabber.stop()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if not self.headless:
            cv2.destroyAllWindows()
        summary = {
            "session_id": self.session_dir.name,
            "mode": "live-monocular",
            "source": str(self.source),
            "calibration": None
            if self.pipeline.calibration is None
            else self.pipeline.calibration.to_dict(),
            "camera": self.pipeline.stats(),
            "decisions": self.history.summary(),
            "decision_history": str(self.history.path),
            "limitations": [
                "Single-camera decisions use one viewpoint; stereo refinement is unavailable.",
                "Bounce phases are image-space heuristics, not physical measurements.",
                "Only first ground contacts are scored; rolling positions are ignored.",
                "Not a certified referee system; validate on your own court and cameras.",
            ],
        }
        self.history.set_calibration("camera1", self.pipeline.calibration)
        self.history.save()
        path = self.session_dir / "session_summary.json"
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        elapsed = max(1e-6, time.monotonic() - self._started_at) if self._started_at else 0.0
        print(
            f"[live] done frames={self.pipeline.processed_frames} "
            f"bounces={len(self.history.decisions)} "
            f"fps={self.pipeline.processed_frames / elapsed:.2f} "
            f"summary={path}"
        )

    # -- pipeline ----------------------------------------------------------
    def _process(self, frame: np.ndarray, seq: int, ts: float, now: float) -> None:
        if self._origin is None:
            self._origin = ts
        self.pipeline.time_origin = self._origin
        for candidate in self.pipeline.process_frame(frame, seq, ts):
            self._handle_candidate(candidate)
        self._update_phase(now)

    def _handle_candidate(self, candidate: BounceCandidate) -> None:
        if not candidate.is_landing:
            return
        context = DecisionContext(
            event_id=self._next_event,
            timestamp=candidate.timestamp,
            timestamp_text=format_timestamp(candidate.timestamp),
        )
        self._next_event += 1
        decision = self.engine.decide(context, [candidate])
        self._pending.append(
            (candidate.timestamp + self.evidence.params.replay_after_s, candidate, decision)
        )

    def _update_phase(self, now: float) -> None:
        tracks = self.pipeline.tracker.tracks.values()
        best = None
        for track in tracks:
            if track.hits <= 0:
                continue
            if best is None or track.last_ts > best.last_ts:
                best = track
        if best is None:
            return
        phase = self.pipeline.phase_analyzer.state(best.track_id)
        if phase != "airborne" or now - self.latest_phase_at > PHASE_TTL_S:
            self.latest_phase = phase
            self.latest_phase_at = now

    def _drain_pending(self, force: bool) -> None:
        if not self._pending:
            return
        now_ts = self.pipeline.adjust_time(self.grabber.latest_timestamp) if self.grabber else 0.0
        while self._pending and (force or now_ts >= self._pending[0][0]):
            _, candidate, decision = self._pending.popleft()
            self._emit(candidate, decision)

    def _emit(self, candidate: BounceCandidate, decision: BounceDecision) -> None:
        try:
            self.evidence.write(
                decision,
                {"camera1": self.pipeline.recorder},
                {"camera1": self.pipeline.calibration},
            )
        except Exception as exc:
            print(f"[warn] evidence writing failed: {exc}")
        self.history.set_calibration("camera1", self.pipeline.calibration)
        self.history.append(decision)
        self.latest_decision = decision
        self.latest_contact = candidate
        self.latest_decision_at = time.monotonic()
        print(
            f"[decision] {format_timestamp(candidate.timestamp)} "
            f"{decision.display_technical} (official {decision.official}) "
            f"phase={candidate.phase} evidence={decision.evidence_status}"
        )

    # -- rendering ---------------------------------------------------------
    def _compose(self, now: float) -> Optional[np.ndarray]:
        frame, frame_index, frame_ts = (
            self.grabber.read_latest() if self.grabber else (None, 0, 0.0)
        )
        if frame is None:
            return self._last_display
        display = frame.copy()
        calibration = self.pipeline.calibration
        if calibration is not None:
            polygon = np.round(calibration.boundary_polygon_px()).astype(np.int32)
            cv2.polylines(display, [polygon], True, (0, 255, 255), 2, cv2.LINE_AA)
        for detection in self.pipeline.last_detections:
            p1 = (int(round(detection.x1)), int(round(detection.y1)))
            p2 = (int(round(detection.x2)), int(round(detection.y2)))
            cv2.rectangle(display, p1, p2, (0, 220, 0), 2, cv2.LINE_AA)
            cv2.putText(
                display,
                f"{detection.conf:.2f}",
                (p1[0], max(12, p1[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 220, 0),
                1,
                cv2.LINE_AA,
            )
        for track in self.pipeline.tracker.tracks.values():
            if track.hits < max(1, self.pipeline.tracker.min_hits):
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
        if self.latest_contact is not None and now - self.latest_decision_at <= DECISION_TTL_S:
            cu, cv_ = self.latest_contact.contact_px
            cv2.drawMarker(
                display,
                (int(round(cu)), int(round(cv_))),
                (255, 0, 255),
                cv2.MARKER_CROSS,
                22,
                2,
            )
            cv2.putText(
                display,
                "landing",
                (int(round(cu)) + 8, int(round(cv_)) + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )
        self._draw_panel(display, now, frame_index, frame_ts)
        if self._show_help:
            lines = [
                "q / ESC: quit",
                "p: save snapshot",
                "h: help",
                "Evidence stills and replays are written automatically.",
            ]
            for index, line in enumerate(lines):
                cv2.putText(
                    display,
                    line,
                    (16, display.shape[0] - 110 + index * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        return display

    def _draw_panel(
        self,
        display: np.ndarray,
        now: float,
        frame_index: int = 0,
        frame_ts: float = 0.0,
    ) -> None:
        width = display.shape[1]
        panel = display.copy()
        cv2.rectangle(panel, (0, 0), (width, 78), (0, 0, 0), -1)
        cv2.addWeighted(panel, 0.55, display, 0.45, 0, display)
        phase = self.latest_phase if now - self.latest_phase_at <= PHASE_TTL_S else ""
        status = "LIVE" if self.grabber is not None and self.grabber.connected else "WAITING"
        elapsed = frame_ts - self._origin if self._origin is not None else 0.0
        cv2.putText(
            display,
            f"Pickleball line caller  |  {status}  |  f={frame_index}  "
            f"t={format_timestamp(elapsed)}  |  phase: {phase or '-'}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        if self.latest_decision is not None and now - self.latest_decision_at <= DECISION_TTL_S:
            decision = self.latest_decision
            color = COLORS.get(decision.display_technical, (200, 200, 200))
            cv2.putText(
                display,
                f"{decision.display_technical}  |  official {decision.official}",
                (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
                cv2.LINE_AA,
            )
            detail = (
                f"{decision.evidence_status}  score={decision.evidence_score:.2f}  "
                f"uncertainty=+/-{decision.uncertainty_ft:.2f} ft"
            )
            if decision.signed_distance_ft is not None:
                detail += f"  signed_dist={decision.signed_distance_ft:+.2f} ft"
            cv2.putText(
                display,
                detail,
                (12, 74),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                display,
                "watching for the first ground contact...",
                (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

    def _snapshot(self) -> None:
        if self._last_display is None:
            return
        folder = self.session_dir / "snapshots"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imwrite(str(path), self._last_display)
        print(f"[snapshot] {path}")

    def _write_video(self, display: np.ndarray) -> None:
        if self.record_path is None:
            return
        height, width = display.shape[:2]
        if self._writer is None:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = cv2.VideoWriter(
                str(self.record_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                float(self.fps),
                (width, height),
            )
            if not self._writer.isOpened():
                print(f"[record] could not open {self.record_path}")
                self.record_path = None
                self._writer = None
                return
        self._writer.write(display)
        self._writer_written += 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pickleball-line-caller",
        description=(
            "Live single-camera line caller: USB camera, video file or RTSP URL. "
            "Shows ball detections, court lines, bounce phase and IN/OUT/ON; "
            "writes evidence stills and slow-motion replays."
        ),
    )
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--source", help="camera index, video path or RTSP URL")
    parser.add_argument("--video", help="alias for --source")
    parser.add_argument("--calibration", help="court calibration JSON")
    parser.add_argument("--intrinsics", help="camera intrinsics JSON")
    parser.add_argument("--model", help="YOLO weights path")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--conf", type=float)
    parser.add_argument("--device", help="auto, cpu, cuda:0, mps")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--record", default=None, help="write the annotated feed to MP4")
    parser.add_argument("--headless", action="store_true", help="no window (tests/servers)")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument(
        "--detector",
        choices=("yolo", "color"),
        default="yolo",
        help="color is only for synthetic smoke tests",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.model:
        config.model.path = args.model
    if args.imgsz:
        config.model.imgsz = args.imgsz
    if args.conf is not None:
        config.model.conf = args.conf
    if args.device:
        config.model.device = args.device
    cam = config.cameras["camera1"]
    cam.source = _parse_source(args.video or args.source, cam.source)
    if args.width:
        cam.width = args.width
    if args.height:
        cam.height = args.height
    if args.fps:
        cam.fps = args.fps
    calibration_path = (
        Path(args.calibration) if args.calibration else config.calibration_path("camera1")
    )
    intrinsics_path = (
        Path(args.intrinsics) if args.intrinsics else config.intrinsics_path("camera1")
    )
    calibration = _load_calibration(calibration_path)
    intrinsics = _load_intrinsics(intrinsics_path)
    output_dir = Path(args.output_dir) if args.output_dir else config.output_dir
    session_id = args.session_id or datetime.now().strftime("live_%Y%m%d_%H%M%S")
    record_path = Path(args.record) if args.record else None
    caller = LiveLineCaller(
        config,
        cam.source,
        calibration,
        intrinsics,
        output_dir,
        session_id,
        detector_name=args.detector,
        record_path=record_path,
        headless=args.headless,
    )
    return caller.run(max_seconds=args.max_seconds)


if __name__ == "__main__":
    raise SystemExit(main())

"""Dual-camera processing pipeline and session orchestration."""

from __future__ import annotations

import json
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from ..calibration.auto_calibration import AutoCourtCalibrator
from ..calibration.camera_calibration import CameraIntrinsics
from ..calibration.court_calibration import CourtCalibration
from ..calibration.segmentation_calibration import SegmentationCourtCalibrator
from ..camera.camera_manager import CameraManager
from ..camera.video_capture import source_label
from ..config import SystemConfig
from ..datatypes import BounceCandidate, BounceDecision, ContactEstimate, distance_ft
from ..decision.event_fusion import OnlineBounceAssembler, pair_candidates
from ..decision.landing_decision import DecisionContext, LandingDecisionEngine
from ..detection.ball_detector import BallDetector, describe_device
from ..evidence.bounce_replay import EvidenceWriter
from ..evidence.decision_history import DecisionHistory, format_timestamp
from ..evidence.frame_recorder import FrameRecorder
from ..geometry.contact_point_estimator import ContactPointEstimator
from ..geometry.stereo_contact import binocular_contact
from ..segmentation.court_line_geometry import CourtLineGeometryEstimator
from ..segmentation.court_line_segmenter import CourtLineSegmenter
from ..tracking.ball_tracker import BallTracker
from ..tracking.bounce_detector import BounceDetector
from ..tracking.bounce_phases import BouncePhaseAnalyzer

DetectorFactory = Callable[[str], Any]


@dataclass
class CameraHealth:
    """Track one camera's mid-session availability.

    A camera is *lost* when no frame has arrived for ``stall_grace_s`` (live)
    or when its source ends while the other camera is still producing (files).
    Losing a camera never stops the other one from processing: its contact
    observations stay diagnostic, and the ruling layer refuses an official
    label until the camera recovers (see ``automation.ruling``).
    """

    camera_id: str
    stall_grace_s: float = 2.0
    lost: bool = False
    recovered: bool = False
    lost_at_s: Optional[float] = None
    reason: str = ""
    _last_frames: int = -1
    _last_frame_at_s: Optional[float] = None

    def update(self, frames_read: int, now_s: float) -> bool:
        """Feed one poll; return True on the transition to lost."""
        if frames_read != self._last_frames:
            self._last_frames = int(frames_read)
            self._last_frame_at_s = float(now_s)
            if self.lost:
                self.lost = False
                self.recovered = True
            return False
        if self._last_frame_at_s is None:
            self._last_frame_at_s = float(now_s)
            return False
        if (
            not self.lost
            and float(now_s) - self._last_frame_at_s >= float(self.stall_grace_s)
        ):
            return self.mark_lost(now_s, "no frames")
        return False

    def mark_lost(self, now_s: float, reason: str) -> bool:
        if self.lost:
            return False
        self.lost = True
        self.lost_at_s = float(now_s)
        self.reason = str(reason)
        return True

    def to_dict(self) -> dict:
        return {
            "lost": self.lost,
            "recovered": self.recovered,
            "lost_at_s": None
            if self.lost_at_s is None
            else round(float(self.lost_at_s), 3),
            "reason": self.reason,
        }



class CameraPipeline:
    """Detector + tracker + bounce logic for one camera."""

    def __init__(
        self,
        camera_id: str,
        spec,
        config: SystemConfig,
        calibration: Optional[CourtCalibration],
        detector: Any,
        intrinsics: Optional[CameraIntrinsics] = None,
        segmenter: Optional[CourtLineSegmenter] = None,
    ) -> None:
        self.camera_id = camera_id
        self.spec = spec
        self.config = config
        self.calibration = calibration
        self.intrinsics = intrinsics
        self.detector = detector
        self.recorder = FrameRecorder(
            max_frames=config.evidence.record_max_frames,
            jpeg_quality=config.evidence.jpeg_quality,
            max_width=config.evidence.max_width,
        )
        self.tracker = BallTracker(
            min_hits=config.tracking.min_hits,
            max_coast=config.tracking.max_coast,
            gate_px=config.tracking.gate_px,
            gate_radius_factor=config.tracking.gate_radius_factor,
            max_speed_px_s=config.tracking.max_speed_px_s,
            meas_var=config.tracking.meas_var,
            accel_var=config.tracking.accel_var,
            recovery_gate_px=config.tracking.recovery_gate_px,
        )
        self.bounce_detector = BounceDetector(config.bounce.to_params())
        self.phase_analyzer = BouncePhaseAnalyzer()
        self.estimator = ContactPointEstimator(
            pixel_sigma_px=config.decision.pixel_sigma_px,
            ball_radius_ft=config.court.ball_radius_ft,
            max_off_court_ft=config.court.max_off_court_ft,
        )
        self.auto_calibrator = (
            AutoCourtCalibrator(
                court=config.court_spec(),
                name=camera_id,
                intrinsics=intrinsics,
                required_hits=config.court.auto_required_hits,
                min_score=config.court.auto_min_score,
                attempt_every=config.court.auto_detect_every,
            )
            if calibration is None and config.court.auto_detect
            else None
        )
        self.segmentation_calibrator: Optional[SegmentationCourtCalibrator] = None
        if calibration is None and segmenter is not None:
            seg_cfg = config.court_segmentation
            self.segmentation_calibrator = SegmentationCourtCalibrator(
                segmenter=segmenter,
                court=config.court_spec(),
                name=camera_id,
                intrinsics=intrinsics,
                estimator=CourtLineGeometryEstimator(
                    min_confidence=seg_cfg.min_line_confidence,
                    max_alignment_fraction=seg_cfg.max_alignment_fraction,
                    max_internal_error_ft=seg_cfg.max_internal_error_ft,
                    require_internal=seg_cfg.require_internal,
                ),
                every_n_frames=seg_cfg.every_n_frames,
                min_interval_s=seg_cfg.min_interval_s,
                required_hits=seg_cfg.required_hits,
                max_corner_jitter_px=seg_cfg.max_corner_jitter_px,
            )
        self.time_origin = 0.0
        self.record_in_process = True
        self._last_process_ts: Optional[float] = None
        self._process_counter = 0
        self._calibration_checked = False
        self.frames_seen = 0
        self.processed_frames = 0
        self.detections = 0
        self.recovery_detections = 0
        self.last_detections: list = []
        self.bounces = 0
        # Per-pass state is reset between looped playback passes.  Archived
        # summaries keep the session report cumulative across those passes.
        self._bounce_stats_archive: list[dict] = []
        self._phase_counts_archive: Counter[str] = Counter()
        self.auto_calibration_failed = False
        warm = getattr(detector, "warmup", None)
        if callable(warm):
            warm()

    def adjust_time(self, timestamp: float) -> float:
        return max(0.0, float(timestamp) + self.spec.time_offset_s - self.time_origin)

    def record_frame(self, frame, index: int, timestamp: float) -> None:
        if not self.config.evidence.enabled:
            return
        self.recorder.add(frame, index, self.adjust_time(timestamp))

    def _align_calibration(self, frame) -> None:
        if self.calibration is None or self._calibration_checked:
            return
        self._calibration_checked = True
        size = self.calibration.metadata.get("image_size")
        if not size:
            return
        h, w = frame.shape[:2]
        sx, sy = w / float(size[0]), h / float(size[1])
        if abs(sx - 1.0) > 0.01 or abs(sy - 1.0) > 0.01:
            self.calibration = self.calibration.scaled(sx, sy)
            self._calibration_checked = True

    def _should_process(self, timestamp: float) -> bool:
        self._process_counter += 1
        stride = max(1, int(self.config.processing.process_stride))
        if stride > 1 and (self._process_counter - 1) % stride != 0:
            return False
        max_fps = float(self.config.processing.max_process_fps)
        if max_fps > 0 and self._last_process_ts is not None:
            if timestamp - self._last_process_ts < (1.0 / max_fps) - 1e-6:
                return False
        self._last_process_ts = timestamp
        return True

    def process_frame(self, frame, index: int, timestamp: float) -> list[BounceCandidate]:
        if frame is None:
            return []
        adjusted = self.adjust_time(timestamp)
        self.frames_seen += 1
        if self.record_in_process:
            self.record_frame(frame, index, timestamp)
        self._align_calibration(frame)

        if self.calibration is None and self.segmentation_calibrator is not None:
            calibration = self.segmentation_calibrator.update(frame, self.frames_seen, adjusted)
            if calibration is not None:
                self.calibration = calibration

        if self.calibration is None and self.auto_calibrator is not None:
            calibration = self.auto_calibrator.update(frame, self.frames_seen)
            if calibration is not None:
                self.calibration = calibration
                self.auto_calibrator = None

        if not self._should_process(adjusted):
            return []
        self.processed_frames += 1
        detections = self.detector.detect(frame)
        strong = [d for d in detections if not d.recovery_only]
        self.last_detections = strong
        self.detections += len(strong)
        self.recovery_detections += len(detections) - len(strong)
        updates = self.tracker.update(adjusted, detections, index)
        candidates: list[BounceCandidate] = []
        for update in updates:
            for sample in update.samples:
                self.phase_analyzer.update(sample)
                for hit in self.bounce_detector.ingest(sample):
                    phase = self.phase_analyzer.register_contact(hit)
                    candidate = self.estimator.build_candidate(
                        self.camera_id, hit, self.calibration
                    )
                    candidate.phase = phase
                    candidates.append(candidate)
                    self.bounces += 1
        return candidates

    def flush(self) -> list[BounceCandidate]:
        candidates: list[BounceCandidate] = []
        for hit in self.bounce_detector.flush():
            phase = self.phase_analyzer.register_contact(hit)
            candidate = self.estimator.build_candidate(self.camera_id, hit, self.calibration)
            candidate.phase = phase
            candidates.append(candidate)
            self.bounces += 1
        return candidates

    def reset_sequence(self) -> None:
        """Forget temporal state so a new playback pass starts clean.

        Calibration, configuration and cumulative counters are kept.  Only the
        per-sequence state is cleared: tracks, bounce peaks, phase history and
        the evidence ring buffer.  The next frame therefore starts a new track
        with no stale timestamps or overlapping replay frames.
        """
        self._bounce_stats_archive.append(self.bounce_detector.stats())
        self._phase_counts_archive.update(self.phase_analyzer.counts)
        self.tracker.reset()
        self.bounce_detector.reset()
        self.phase_analyzer.reset()
        self.recorder.clear()
        self._last_process_ts = None
        self._process_counter = 0
        self.last_detections = []

    def _cumulative_bounce_stats(self) -> dict:
        parts = self._bounce_stats_archive + [self.bounce_detector.stats()]
        combined = {
            "candidates": 0,
            "accepted": 0,
            "rejected": 0,
            "reasons": Counter(),
            "rejections": [],
            "acceptances": [],
        }
        for part in parts:
            combined["candidates"] += int(part.get("candidates", 0))
            combined["accepted"] += int(part.get("accepted", 0))
            combined["rejected"] += int(part.get("rejected", 0))
            combined["reasons"].update(part.get("reasons", {}))
            combined["rejections"].extend(part.get("rejections", []))
            combined["acceptances"].extend(part.get("acceptances", []))
        combined["reasons"] = dict(combined["reasons"])
        combined["rejections"].sort(key=lambda item: item["timestamp"])
        combined["acceptances"].sort(key=lambda item: item["timestamp"])
        return combined

    def stats(self) -> dict:
        phases = self._phase_counts_archive + Counter(self.phase_analyzer.counts)
        return {
            "source": source_label(self.spec.source),
            "frames_seen": self.frames_seen,
            "processed_frames": self.processed_frames,
            "detections": self.detections,
            "recovery_detections": self.recovery_detections,
            "tracker_recovery_matches": self.tracker.recovery_matches,
            "bounce_candidates": self.bounces,
            "bounce_detector": self._cumulative_bounce_stats(),
            "bounce_phases": dict(phases),
            "corner_hits": 0,
            "calibration": None if self.calibration is None else self.calibration.to_dict(),
            "court_segmentation": (
                None
                if self.segmentation_calibrator is None
                else self.segmentation_calibrator.stats()
            ),
            "frames_recorded": len(self.recorder),
            "recorder_span_s": round(self.recorder.span_s, 3),
        }


class DualCameraProcessor:
    def __init__(
        self,
        config: SystemConfig,
        detector_factory: Optional[DetectorFactory] = None,
        calibrations: Optional[dict[str, Optional[CourtCalibration]]] = None,
        output_dir: Optional[str | Path] = None,
        session_id: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        self.config = config
        self.verbose = bool(verbose) and not config.processing.quiet
        self.session_id = session_id or datetime.now().strftime("session_%Y%m%d_%H%M%S")
        base = Path(output_dir) if output_dir is not None else config.output_dir
        self.session_dir = (base / self.session_id).resolve()
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.intrinsics = self._load_intrinsics()
        loaded = calibrations if calibrations is not None else self._load_calibrations()
        self.calibrations: dict[str, Optional[CourtCalibration]] = {}
        for cid in ("camera1", "camera2"):
            calibration = loaded.get(cid)
            if calibration is not None and self.intrinsics.get(cid) is not None:
                calibration = calibration.with_intrinsics(self.intrinsics[cid])
            self.calibrations[cid] = calibration

        self.camera_info = {
            cid: {
                "source": source_label(cfg.source),
                "configured": {
                    "width": cfg.width,
                    "height": cfg.height,
                    "fps": cfg.fps,
                    "backend": cfg.backend,
                },
                "calibration": None
                if self.calibrations[cid] is None
                else {
                    "source": self.calibrations[cid].source,
                    "pose": self.calibrations[cid].has_pose,
                    "reprojection_error_ft": self.calibrations[cid].reprojection_error_ft,
                    "corners_px": self.calibrations[cid].corners_px.tolist(),
                },
            }
            for cid, cfg in config.cameras.items()
        }

        self.decision_params = config.decision.to_params()
        self.engine = LandingDecisionEngine(config.court_spec(), self.decision_params)
        self.court_segmenter = self._build_court_segmenter()
        if detector_factory is None:
            self._print(f"[device] ball detector: {describe_device(config.model.device)}")
        if self.court_segmenter is not None:
            self._print(f"[device] court segmenter: {describe_device(self.court_segmenter.device)}")
        self.evidence_writer = EvidenceWriter(
            config.evidence.to_params(self.session_dir)
        )
        self.history = DecisionHistory(
            self.session_dir,
            self.session_id,
            camera_info=self.camera_info,
            court_info={
                "length_ft": config.court.length_ft,
                "width_ft": config.court.width_ft,
                "line_width_ft": config.court.line_width_ft,
            },
        )
        self.pipelines: dict[str, CameraPipeline] = {}
        for spec in config.camera_specs():
            detector = (
                detector_factory(spec.camera_id)
                if detector_factory is not None
                else BallDetector(
                    config.model_path,
                    imgsz=config.model.imgsz,
                    conf=config.model.conf,
                    iou=config.model.iou,
                    device=config.model.device,
                    max_det=config.model.max_det,
                    recovery_conf=config.model.recovery_conf,
                )
            )
            self.pipelines[spec.camera_id] = CameraPipeline(
                spec.camera_id,
                spec,
                config,
                self.calibrations[spec.camera_id],
                detector,
                self.intrinsics.get(spec.camera_id),
                segmenter=self.court_segmenter,
            )
            self.calibrations[spec.camera_id] = self.pipelines[spec.camera_id].calibration

        self.decisions: list[BounceDecision] = []
        self.suppressed_contacts = 0
        self._next_event = 1
        self._emitted: list[tuple[float, set[str], Optional[tuple[float, float]]]] = []
        self.summary: dict = {}
        self._runtime_status: dict = {}
        self.camera_health: dict[str, CameraHealth] = {
            cid: CameraHealth(cid) for cid in ("camera1", "camera2")
        }
        self.exit_code = 0
        self._mode = "live" if config.use_threads() else "sync"
        self._print(
            f"Session {self.session_id} -> {self.session_dir}  (mode={self._mode})"
        )
        for cid, cam in self.camera_info.items():
            cal = cam["calibration"]
            if cal is None:
                self._print(f"  {cid}: {cam['source']}  calibration=pending/auto")
            else:
                self._print(
                    f"  {cid}: {cam['source']}  calibration={cal['source']} "
                    f"pose={cal['pose']} reproj={cal['reprojection_error_ft']:.3f} ft"
                )

    # -- setup -------------------------------------------------------------
    def _load_intrinsics(self) -> dict[str, Optional[CameraIntrinsics]]:
        result: dict[str, Optional[CameraIntrinsics]] = {}
        for cid in ("camera1", "camera2"):
            path = self.config.intrinsics_path(cid)
            if path is None or not path.exists():
                result[cid] = None
                continue
            try:
                result[cid] = CameraIntrinsics.load(path)
            except Exception as exc:
                self._print(f"[warn] could not load intrinsics for {cid}: {exc}")
                result[cid] = None
        return result

    def _load_calibrations(self) -> dict[str, Optional[CourtCalibration]]:
        result: dict[str, Optional[CourtCalibration]] = {}
        for cid in ("camera1", "camera2"):
            path = self.config.calibration_path(cid)
            if path is None:
                result[cid] = None
                continue
            if not path.exists():
                self._print(f"[warn] calibration file not found for {cid}: {path}")
                result[cid] = None
                continue
            try:
                result[cid] = CourtCalibration.load(path)
            except Exception as exc:
                self._print(f"[warn] could not load calibration for {cid}: {exc}")
                result[cid] = None
        return result

    def _build_court_segmenter(self) -> Optional[CourtLineSegmenter]:
        cfg = self.config.court_segmentation
        if not cfg.enabled:
            return None
        missing = [cid for cid, cal in self.calibrations.items() if cal is None]
        if not missing:
            return None
        path = cfg.segmenter_path(self.config.project_root)
        if not path.exists():
            self._print(
                f"[warn] court segmentation model not found: {path} "
                "(courts will use classical auto-calibration)"
            )
            return None
        try:
            segmenter = CourtLineSegmenter(
                path,
                imgsz=cfg.imgsz,
                conf=cfg.conf,
                iou=cfg.iou,
                device=cfg.device,
                max_det=cfg.max_det,
            )
        except Exception as exc:
            self._print(
                f"[warn] court segmentation unavailable ({exc}); "
                "using classical auto-calibration"
            )
            return None
        self._print(
            f"court segmentation: {path.name} imgsz={cfg.imgsz} "
            f"for {', '.join(missing)}"
        )
        return segmenter

    def _print(self, text: str) -> None:
        if self.verbose:
            print(text, flush=True)

    # -- decision ----------------------------------------------------------
    def _is_duplicate(self, group: list[BounceCandidate]) -> bool:
        ts = sum(c.timestamp for c in group) / len(group)
        cams = {c.camera_id for c in group}
        points = [c.court_point for c in group if c.court_point is not None]
        point = None
        if points:
            point = (
                sum(p[0] for p in points) / len(points),
                sum(p[1] for p in points) / len(points),
            )
        for prev_ts, prev_cams, prev_point in self._emitted[-6:]:
            if abs(ts - prev_ts) > max(0.30, self.decision_params.max_sync_gap_s * 1.2):
                continue
            if prev_cams != cams:
                continue
            if point is not None and prev_point is not None:
                if distance_ft(point, prev_point) <= 3.0:
                    return True
            elif point is None and prev_point is None:
                return True
        return False

    def _sync_calibrations(self) -> None:
        for cid, pipe in self.pipelines.items():
            self.calibrations[cid] = pipe.calibration
            self.history.set_calibration(cid, pipe.calibration)

    def reset_sequence_state(self) -> None:
        """Reset per-sequence detection state while keeping session history.

        Event numbering, written evidence and the cumulative session counters
        are intentionally preserved so each playback pass gets distinct
        ``bounce_NNN`` evidence directories and a complete history.
        """
        for pipe in self.pipelines.values():
            pipe.reset_sequence()
        self._emitted.clear()

    def _stereo_contact(self, group: list[BounceCandidate]) -> Optional[ContactEstimate]:
        """Refine a paired bounce with 3-D triangulation when both views allow it."""
        if len({c.camera_id for c in group}) < 2:
            return None
        usable = [
            c
            for c in group
            if c.samples and self.calibrations.get(c.camera_id) is not None
        ]
        if len(usable) < 2:
            return None
        usable.sort(key=lambda c: c.camera_id)
        first, second = usable[0], usable[1]
        fit = binocular_contact(
            first.samples,
            second.samples,
            self.calibrations[first.camera_id],
            self.calibrations[second.camera_id],
            ball_radius_ft=self.config.court.ball_radius_ft,
        )
        if fit is None:
            return None
        return fit.contact

    def _emit(self, group: list[BounceCandidate], origin: float = 0.0) -> Optional[BounceDecision]:
        if not group or self._is_duplicate(group):
            return None
        self._sync_calibrations()
        landing = [candidate for candidate in group if candidate.is_landing]
        if not landing:
            self.suppressed_contacts += 1
            if self.verbose:
                self._print(
                    "[phase] ignored subsequent/rolling contact at "
                    f"t={group[0].timestamp:.2f}s (track {group[0].track_id})"
                )
            return None
        group = landing
        ts = sum(c.timestamp for c in group) / len(group)
        relative = max(0.0, ts - origin)
        context = DecisionContext(
            event_id=self._next_event,
            timestamp=ts,
            timestamp_text=format_timestamp(relative),
        )
        stereo = self._stereo_contact(group)
        decision = self.engine.decide(context, group, stereo=stereo)
        try:
            self.evidence_writer.write(
                decision,
                {cid: pipe.recorder for cid, pipe in self.pipelines.items()},
                self.calibrations,
            )
        except Exception as exc:
            self._print(f"[warn] evidence writing failed: {exc}")
            traceback.print_exc()
        self._next_event += 1
        self.history.append(decision)
        self.decisions.append(decision)
        cams = {c.camera_id for c in group}
        points = [c.court_point for c in group if c.court_point is not None]
        point = None
        if points:
            point = (
                sum(p[0] for p in points) / len(points),
                sum(p[1] for p in points) / len(points),
            )
        self._emitted.append((ts, cams, point))
        if self.verbose:
            self.history.print_decision(decision)
        return decision

    # -- public runners ----------------------------------------------------
    def run(self, max_seconds: float = 0.0) -> int:
        try:
            if self._mode == "live":
                return self.run_live(max_seconds=max_seconds)
            return self.run_sync()
        finally:
            self._save_summary()

    def run_sync(self) -> int:
        specs = self.config.camera_specs()
        manager = CameraManager(specs, threaded=False)
        opened = manager.open_synchronous()
        self._print(
            "Sources: "
            + ", ".join(
                f"{cid}={'ok' if ok else 'FAILED'}" for cid, ok in opened.items()
            )
        )
        active: dict[str, Any] = {}
        for cid, ok in opened.items():
            if ok:
                active[cid] = manager.sources[cid]
                pipe = self.pipelines[cid]
                pipe.time_origin = 0.0
                pipe.record_in_process = True
        if not active:
            errors = {cid: manager.sources[cid].status.error for cid in manager.sources}
            self._print(f"[error] no camera source could be opened: {errors}")
            self.exit_code = 1
            manager.stop()
            return 1

        all_candidates: list[BounceCandidate] = []
        last_ts: dict[str, float] = {cid: 0.0 for cid in self.pipelines}
        max_frames = int(self.config.processing.max_frames)
        try:
            while active:
                progressed = False
                for cid in list(active):
                    source = active[cid]
                    pipe = self.pipelines[cid]
                    if max_frames > 0 and pipe.frames_seen >= max_frames:
                        source.close()
                        active.pop(cid, None)
                        continue
                    item = source.read_next()
                    if item is None:
                        active.pop(cid, None)
                        continue
                    frame, index, ts = item
                    last_ts[cid] = float(ts)
                    progressed = True
                    all_candidates.extend(pipe.process_frame(frame, index, ts))
                if not progressed and not active:
                    break
                if self.verbose and all(
                    pipe.frames_seen > 0 and pipe.frames_seen % 300 == 0
                    for pipe in self.pipelines.values()
                ):
                    self._print(
                        "  "
                        + "  ".join(
                            f"{cid}: {pipe.frames_seen} frames, {pipe.processed_frames} processed"
                            for cid, pipe in self.pipelines.items()
                        )
                    )
        except KeyboardInterrupt:
            self._print("[info] interrupted")
        finally:
            self._runtime_status = manager.status()
            for cid, source in list(active.items()):
                source.close()
            manager.stop()

        self._flag_early_ends(last_ts)
        for cid, pipe in self.pipelines.items():
            all_candidates.extend(pipe.flush())
        groups = pair_candidates(all_candidates, self.decision_params)
        for group in groups:
            self._emit(group, origin=0.0)
        self._finalize()
        return self.exit_code

    def run_live(self, max_seconds: float = 0.0) -> int:
        specs = self.config.camera_specs()
        origin = time.monotonic()
        for pipe in self.pipelines.values():
            pipe.time_origin = origin
            pipe.record_in_process = False
        callbacks = {
            cid: (lambda frame, idx, ts, _cid=cid: self.pipelines[_cid].record_frame(frame, idx, ts))
            for cid in self.pipelines
        }
        manager = CameraManager(specs, threaded=True, on_frame=callbacks)
        started = manager.start()
        self._print(
            "Sources: "
            + ", ".join(f"{cid}={'ok' if ok else 'FAILED'}" for cid, ok in started.items())
        )
        if not any(started.values()):
            self._print("[error] neither camera could be opened")
            self._runtime_status = manager.status()
            manager.stop()
            self.exit_code = 1
            return 1

        assembler = OnlineBounceAssembler(params=self.decision_params)
        last_index = {cid: -1 for cid in self.pipelines}
        max_frames = int(self.config.processing.max_frames)
        started_at = time.monotonic()
        last_status = started_at
        try:
            while True:
                now = time.monotonic()
                for cid, pipe in self.pipelines.items():
                    stream = manager.streams.get(cid)
                    if stream is None:
                        continue
                    health = self.camera_health[cid]
                    if health.update(stream.frames_read, now - started_at):
                        self._print(
                            f"[camera] {cid} delivered no frame for "
                            f"{health.stall_grace_s:.1f}s at t={now - started_at:.2f}s; "
                            "stream recovery is retried, observations stay diagnostic"
                        )
                    if max_frames > 0 and pipe.processed_frames >= max_frames:
                        continue
                    frame, index, ts = stream.latest()
                    if frame is None or index == last_index[cid]:
                        continue
                    last_index[cid] = index
                    candidates = pipe.process_frame(frame, index, ts)
                    for candidate in candidates:
                        group = assembler.add(candidate, time.monotonic())
                        if group:
                            self._emit(group)
                for group in assembler.finalize_ready(now):
                    self._emit(group)
                if max_seconds > 0 and now - started_at >= max_seconds:
                    self._print("[info] max_seconds reached")
                    break
                if max_frames > 0 and all(
                    pipe.processed_frames >= max_frames for pipe in self.pipelines.values()
                ):
                    self._print("[info] max_frames reached")
                    break
                if all(
                    manager.streams[cid].eof or not started.get(cid, False)
                    for cid in manager.streams
                ):
                    self._print("[info] both sources ended")
                    break
                if self.verbose and now - last_status >= 5.0:
                    last_status = now
                    parts = []
                    for cid, pipe in self.pipelines.items():
                        stream = manager.streams.get(cid)
                        state = "ok" if stream and stream.connected else (stream.error if stream else "n/a")
                        parts.append(
                            f"{cid}: {pipe.processed_frames} processed, "
                            f"{pipe.detections} det, {pipe.bounces} bounces [{state}]"
                        )
                    self._print("  " + " | ".join(parts))
                time.sleep(0.005)
        except KeyboardInterrupt:
            self._print("[info] interrupted")
        finally:
            self._runtime_status = manager.status()
            manager.stop()

        for cid, pipe in self.pipelines.items():
            self.calibrations[cid] = pipe.calibration
            for candidate in pipe.flush():
                group = assembler.add(candidate, time.monotonic())
                if group:
                    self._emit(group)
        for group in assembler.flush():
            self._emit(group)
        self._finalize()
        return self.exit_code

    # -- finalisation ------------------------------------------------------
    def _flag_early_ends(
        self, last_ts: dict[str, float], min_gap_s: float = 0.5
    ) -> None:
        """Mark a camera whose source ended well before its partner.

        Comparing the final timestamps after the run avoids the false loss a
        per-EOF check produces when two equal-length files end in the same
        iteration.
        """
        if len(last_ts) < 2:
            return
        final = max(last_ts.values())
        for cid, ts in last_ts.items():
            if final - float(ts) <= float(min_gap_s):
                continue
            if self.camera_health[cid].mark_lost(
                ts, "source ended while the other camera ran"
            ):
                self._print(
                    f"[camera] {cid} source ended at t={ts:.2f}s "
                    f"({final - ts:.2f}s before the other camera); "
                    "its observations are diagnostic until recovery"
                )

    def _finalize(self) -> None:
        self._sync_calibrations()
        self.history.save()
        self._finalize_stats()

    def _finalize_stats(self) -> None:
        status = self._runtime_status
        summary = self.history.summary()
        self.summary = {
            "session_id": self.session_id,
            "mode": self._mode,
            "output_dir": str(self.session_dir),
            "model": {
                "path": str(self.config.model_path),
                "imgsz": self.config.model.imgsz,
                "conf": self.config.model.conf,
            },
            "court": {
                "length_ft": self.config.court.length_ft,
                "width_ft": self.config.court.width_ft,
                "line_width_ft": self.config.court.line_width_ft,
            },
            "cameras": {
                cid: {
                    **pipe.stats(),
                    "runtime_status": status.get(cid),
                    "health": self.camera_health[cid].to_dict(),
                }
                for cid, pipe in self.pipelines.items()
            },
            "decisions": summary,
            "suppressed_subsequent_contacts": self.suppressed_contacts,
            "decisions_path": str(self.history.path),
            "limitations": [
                "Monocular contact bias is removed only when intrinsics and pose are calibrated.",
                "Bounce detection needs enough processed frames per second around contact.",
                "Rolling/stopped phases use image-space motion heuristics; only first contacts are scored.",
                "Decisions are evidence-based estimates, not certified referee calls.",
            ],
        }
        self._print("Session summary: " + json.dumps(summary))

    def _save_summary(self) -> None:
        if not self.summary:
            self._finalize_stats()
        path = self.session_dir / "session_summary.json"
        path.write_text(json.dumps(self.summary, indent=2), encoding="utf-8")
        self._print(
            f"Decision history: {self.history.path}\nSession summary: {path}"
        )

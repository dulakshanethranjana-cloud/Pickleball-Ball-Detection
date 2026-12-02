"""Annotated evidence stills, JSON and slow-motion replay clips."""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..calibration.court_calibration import CourtCalibration
from ..datatypes import BounceCandidate, BounceDecision
from .frame_recorder import FrameRecorder, RecordedFrame

_COLORS = {
    "IN": (0, 180, 0),
    "OUT": (0, 0, 220),
    "ON": (0, 200, 255),
    "UNCERTAIN": (0, 140, 255),
}


@dataclass
class EvidenceParams:
    enabled: bool = True
    output_dir: str = "output"
    replay_before_s: float = 1.5
    replay_after_s: float = 1.5
    slowmo_factor: float = 3.0
    max_frames: int = 300
    jpeg_quality: int = 80
    max_width: int = 0


class EvidenceWriter:
    def __init__(self, params: Optional[EvidenceParams] = None) -> None:
        self.params = params or EvidenceParams()
        self.output_dir = Path(self.params.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.failures: list[str] = []

    def write(
        self,
        decision: BounceDecision,
        recorders: dict[str, FrameRecorder],
        calibrations: dict[str, Optional[CourtCalibration]],
    ) -> BounceDecision:
        if not self.params.enabled:
            return decision
        folder = self.output_dir / f"bounce_{decision.event_id:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        decision.evidence_dir = str(folder)
        obs_by_cam: dict[str, BounceCandidate] = {
            obs.camera_id: obs for obs in decision.observations
        }
        evidence_meta: dict = {"cameras": {}, "slowmo_factor": self.params.slowmo_factor}
        t0 = decision.timestamp - self.params.replay_before_s
        t1 = decision.timestamp + self.params.replay_after_s

        for camera_id, recorder in recorders.items():
            calibration = calibrations.get(camera_id)
            observation = obs_by_cam.get(camera_id)
            frames = recorder.frames_between(t0, t1)
            camera_meta: dict = {"frames": len(frames)}
            camera_meta["calibration"] = (
                None
                if calibration is None
                else {
                    "source": calibration.source,
                    "pose": calibration.has_pose,
                    "reprojection_error_ft": round(
                        float(calibration.reprojection_error_ft), 4
                    ),
                    "boundary_polygon_px": [
                        [round(float(x), 2), round(float(y), 2)]
                        for x, y in calibration.boundary_polygon_px()
                    ],
                }
            )
            evidence_meta["cameras"][camera_id] = camera_meta
            if not frames:
                camera_meta["note"] = "no buffered frames around this bounce"
                continue

            contact_frame = min(frames, key=lambda f: abs(f.timestamp - decision.timestamp))
            original_path = folder / f"{camera_id}_contact_original.jpg"
            cv2.imwrite(
                str(original_path), contact_frame.frame, [cv2.IMWRITE_JPEG_QUALITY, 92]
            )
            camera_meta["original_still"] = str(original_path)
            still = self._annotate(
                contact_frame, decision, calibration, observation, camera_id
            )
            still_path = folder / f"{camera_id}_contact.jpg"
            cv2.imwrite(str(still_path), still, [cv2.IMWRITE_JPEG_QUALITY, 92])
            decision.still_paths[camera_id] = str(still_path)

            replay_path = folder / f"{camera_id}_replay.mp4"
            written, playback_fps, duration = self._write_replay(
                frames, replay_path, decision, calibration, observation, camera_id
            )
            camera_meta.update(
                {
                    "replay_frames": written,
                    "playback_fps": round(playback_fps, 3),
                    "source_duration_s": round(duration, 3),
                    "replay_duration_s": round(written / playback_fps, 3)
                    if playback_fps > 0
                    else 0.0,
                }
            )
            if written:
                decision.replay_paths[camera_id] = str(replay_path)
            else:
                camera_meta["note"] = "could not write replay video"

        event = decision.to_dict()
        event["evidence"] = evidence_meta
        (folder / "event.json").write_text(json.dumps(event, indent=2), encoding="utf-8")
        return decision

    # -- drawing -----------------------------------------------------------
    def _annotate(
        self,
        recorded: RecordedFrame,
        decision: BounceDecision,
        calibration: Optional[CourtCalibration],
        observation: Optional[BounceCandidate],
        camera_id: str,
    ) -> np.ndarray:
        frame = recorded.frame.copy()
        h, w = frame.shape[:2]
        color = _COLORS.get(decision.display_technical, (200, 200, 200))

        if calibration is not None:
            polygon = calibration.boundary_polygon_px() * recorded.scale
            cv2.polylines(
                frame,
                [np.round(polygon).astype(np.int32)],
                True,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if observation is not None:
            cu, cv = observation.contact_px
            cu *= recorded.scale
            cv *= recorded.scale
            center_u = observation.center_px[0] * recorded.scale
            center_v = observation.center_px[1] * recorded.scale
            radius = max(3, int(round(observation.radius_px * recorded.scale)))
            trail = [
                (int(round(s.cx * recorded.scale)), int(round(s.cy * recorded.scale)))
                for s in observation.samples
            ]
            if len(trail) >= 2:
                cv2.polylines(
                    frame,
                    [np.array(trail, dtype=np.int32)],
                    False,
                    (0, 210, 255),
                    2,
                    cv2.LINE_AA,
                )
            left = int(round(center_u - radius))
            top = int(round(center_v - radius))
            right = int(round(center_u + radius))
            bottom = int(round(center_v + radius))
            cv2.rectangle(frame, (left, top), (right, bottom), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.drawMarker(
                frame,
                (int(round(center_u)), int(round(center_v))),
                (255, 255, 255),
                cv2.MARKER_TILTED_CROSS,
                10,
                1,
            )
            cv2.putText(
                frame,
                f"ball c=({center_u:.0f},{center_v:.0f}) r={radius}",
                (left, max(12, top - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.circle(frame, (int(round(center_u)), int(round(center_v))), radius, color, 2, cv2.LINE_AA)
            cv2.drawMarker(
                frame,
                (int(round(cu)), int(round(cv))),
                (255, 0, 255),
                cv2.MARKER_CROSS,
                22,
                2,
            )
            cv2.putText(
                frame,
                "ground contact",
                (int(round(cu)) + 8, int(round(cv)) + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )

        panel_h = 108
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cv2.putText(
            frame,
            f"{decision.label}  |  {camera_id}  |  frame {recorded.index}  |  t={decision.timestamp_text}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Technical: {decision.display_technical}   Official: {decision.official}",
            (12, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            color,
            2,
            cv2.LINE_AA,
        )
        detail = (
            f"{decision.evidence_status}  score={decision.evidence_score:.2f}  "
            f"uncertainty=+/-{decision.uncertainty_ft:.2f} ft"
        )
        if observation is not None and observation.phase not in ("", "unknown"):
            detail += f"  phase={observation.phase}"
        if decision.signed_distance_ft is not None:
            detail += f"  signed_dist={decision.signed_distance_ft:+.2f} ft"
        cv2.putText(
            frame,
            detail,
            (12, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        if decision.contact_court_ft is not None:
            x_ft, y_ft = decision.contact_court_ft
            landing = f"landing=({x_ft:.2f}, {y_ft:.2f}) ft"
            if decision.nearest_line:
                landing += f"  nearest={decision.nearest_line}"
            cv2.putText(
                frame,
                landing,
                (12, 98),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
        return frame

    def _write_replay(
        self,
        frames: list[RecordedFrame],
        path: Path,
        decision: BounceDecision,
        calibration: Optional[CourtCalibration],
        observation: Optional[BounceCandidate],
        camera_id: str,
    ) -> tuple[int, float, float]:
        if not frames:
            return 0, 0.0, 0.0
        dt = [b.timestamp - a.timestamp for a, b in zip(frames, frames[1:]) if b.timestamp > a.timestamp]
        source_fps = 1.0 / statistics.median(dt) if dt else 30.0
        source_fps = max(1.0, min(240.0, source_fps))
        playback_fps = max(1.0, source_fps / max(1.0, self.params.slowmo_factor))
        h, w = frames[0].frame.shape[:2]
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), playback_fps, (w, h)
        )
        if not writer.isOpened():
            self.failures.append(f"could not open video writer for {path}")
            return 0, playback_fps, frames[-1].timestamp - frames[0].timestamp
        written = 0
        try:
            for recorded in frames[: self.params.max_frames]:
                annotated = self._annotate(recorded, decision, calibration, observation, camera_id)
                if annotated.shape[1] != w or annotated.shape[0] != h:
                    annotated = cv2.resize(annotated, (w, h))
                writer.write(annotated)
                written += 1
        finally:
            writer.release()
        return written, playback_fps, frames[-1].timestamp - frames[0].timestamp

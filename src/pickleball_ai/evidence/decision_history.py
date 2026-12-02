"""JSON decision history and human-readable console output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ..datatypes import BounceDecision

if TYPE_CHECKING:
    from ..calibration.court_calibration import CourtCalibration


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


class DecisionHistory:
    def __init__(
        self,
        output_dir: str | Path,
        session_id: str,
        camera_info: Optional[dict] = None,
        court_info: Optional[dict] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.camera_info = camera_info or {}
        self.court_info = court_info or {}
        self.decisions: list[BounceDecision] = []
        self.path = self.output_dir / "bounce_decisions.json"

    def set_calibration(
        self, camera_id: str, calibration: Optional["CourtCalibration"]
    ) -> None:
        """Record the calibration actually used, including late auto-detection."""
        entry = self.camera_info.setdefault(camera_id, {})
        if calibration is None:
            entry["calibration"] = None
            return
        info = calibration.to_dict()
        info["pose"] = calibration.has_pose
        entry["calibration"] = info

    def append(self, decision: BounceDecision, write: bool = True) -> None:
        self.decisions.append(decision)
        if write:
            self.save()

    def summary(self) -> dict:
        counts = {"IN": 0, "OUT": 0, "ON": 0, "UNCERTAIN": 0}
        official = {"IN": 0, "OUT": 0, "UNDETERMINED": 0}
        statuses = {"CONFIRMED": 0, "LOW_EVIDENCE": 0, "UNCERTAIN": 0}
        for d in self.decisions:
            label = d.display_technical
            counts[label] = counts.get(label, 0) + 1
            official[d.official] = official.get(d.official, 0) + 1
            statuses[d.evidence_status] = statuses.get(d.evidence_status, 0) + 1
        return {
            "bounces": len(self.decisions),
            "technical": counts,
            "official": official,
            "evidence_status": statuses,
        }

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "cameras": self.camera_info,
            "court": self.court_info,
            "summary": self.summary(),
            "bounces": [d.to_dict() for d in self.decisions],
        }

    def save(self) -> Path:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(self.path)
        return self.path

    def print_decision(self, decision: BounceDecision) -> None:
        print(decision.label)
        print(f"  Timestamp: {decision.timestamp_text}")
        print(f"  Technical Classification: {decision.display_technical}")
        print(f"  Official Ruling: {decision.official}")
        print(
            f"  Evidence: {decision.evidence_status} "
            f"(score {decision.evidence_score:.2f}, uncertainty +/-{decision.uncertainty_ft:.3f} ft)"
        )
        print(f"  Cameras: {', '.join(decision.cameras) if decision.cameras else 'none'}")
        if decision.contact_court_ft is not None:
            x, y = decision.contact_court_ft
            print(
                f"  Contact: ({x:.2f}, {y:.2f}) ft  "
                f"signed distance {decision.signed_distance_ft:+.3f} ft  "
                f"nearest {decision.nearest_line}"
            )
        print(f"  Detail: {decision.explanation}")
        if decision.replay_paths:
            for cam, path in decision.replay_paths.items():
                print(f"  Replay [{cam}]: {path}")
        print()

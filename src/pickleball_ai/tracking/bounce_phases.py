"""Classify each ball-ground interaction, not just the bounce peak.

The bounce detector answers "is there a contact here?".  A line call also needs
to know whether that contact is the first landing of a flight, a subsequent
micro-bounce, a rolling ball or a stopped ball.  Only ``first_contact`` may be
used as a landing position; the final rolling spot must never replace it.

The analyzer is deliberately monocular and heuristic: it uses image-space
motion plus the fitted contact, so it makes no metric claims.  Court geometry
still comes from calibration.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

from ..datatypes import TrackSample
from .bounce_detector import BounceHit

PHASE_UNKNOWN = "unknown"
PHASE_AIRBORNE = "airborne"
PHASE_FIRST_CONTACT = "first_contact"
PHASE_BOUNCING_UP = "bouncing_up"
PHASE_SUBSEQUENT_CONTACT = "subsequent_contact"
PHASE_ROLLING = "rolling"
PHASE_STOPPED = "stopped"

LANDING_PHASES = frozenset({PHASE_FIRST_CONTACT, PHASE_UNKNOWN})


@dataclass
class BouncePhaseParams:
    rebound_window_s: float = 0.60
    interaction_gap_s: float = 0.70
    min_upward_speed_px_s: float = 35.0
    rolling_max_vertical_speed_px_s: float = 30.0
    rolling_min_horizontal_speed_px_s: float = 45.0
    stop_speed_px_s: float = 25.0
    stopped_hold_s: float = 0.50
    ground_tolerance_radii: float = 1.5
    airborne_clearance_radii: float = 3.0
    max_reasonable_dt_s: float = 0.50


@dataclass
class _TrackPhaseState:
    last_sample: Optional[TrackSample] = None
    last_contact_ts: Optional[float] = None
    contact_px: Optional[tuple[float, float]] = None
    contact_center: Optional[tuple[float, float]] = None
    clearance_px: float = 0.0
    stopped_since: Optional[float] = None
    phase: str = PHASE_AIRBORNE
    contact_count: int = 0


class BouncePhaseAnalyzer:
    def __init__(self, params: Optional[BouncePhaseParams] = None) -> None:
        self.params = params or BouncePhaseParams()
        self._states: dict[int, _TrackPhaseState] = {}
        self.counts: Counter[str] = Counter()

    def reset(self) -> None:
        self._states.clear()
        self.counts.clear()

    def state(self, track_id: int) -> str:
        state = self._states.get(int(track_id))
        return state.phase if state is not None else PHASE_AIRBORNE

    def _track(self, track_id: int) -> _TrackPhaseState:
        return self._states.setdefault(int(track_id), _TrackPhaseState())

    def update(self, sample: TrackSample) -> str:
        """Return the per-sample phase for HUD/event display."""

        state = self._track(sample.track_id)
        previous = state.last_sample
        state.last_sample = sample
        if state.last_contact_ts is None:
            state.phase = PHASE_AIRBORNE
            return state.phase

        dt = sample.timestamp - previous.timestamp if previous is not None else 0.0
        if dt <= 0.0 or dt > self.params.max_reasonable_dt_s:
            return state.phase
        vx = (sample.cx - previous.cx) / dt
        vy = (sample.cy - previous.cy) / dt
        speed = (vx * vx + vy * vy) ** 0.5
        age = sample.timestamp - state.last_contact_ts
        radius = max(1.0, sample.radius_px)
        ground_y = state.contact_px[1] if state.contact_px is not None else sample.cy + radius
        bottom_y = sample.cy + sample.radius_px
        near_ground = bottom_y >= ground_y - self.params.ground_tolerance_radii * radius
        if state.contact_center is not None:
            state.clearance_px = max(state.clearance_px, state.contact_center[1] - sample.cy)

        p = self.params
        if vy < -p.min_upward_speed_px_s and age <= p.rebound_window_s:
            state.phase = PHASE_BOUNCING_UP
            state.stopped_since = None
        elif near_ground and speed <= p.stop_speed_px_s:
            if state.stopped_since is None:
                state.stopped_since = sample.timestamp
            if sample.timestamp - state.stopped_since >= p.stopped_hold_s:
                state.phase = PHASE_STOPPED
            else:
                state.phase = PHASE_ROLLING
        elif (
            near_ground
            and abs(vy) <= p.rolling_max_vertical_speed_px_s
            and abs(vx) >= p.rolling_min_horizontal_speed_px_s
        ):
            state.phase = PHASE_ROLLING
            state.stopped_since = None
        else:
            state.phase = PHASE_AIRBORNE
            state.stopped_since = None
        return state.phase

    def register_contact(self, hit: BounceHit) -> str:
        """Label a detector hit and return ``first_contact``/``subsequent_contact``."""

        state = self._track(hit.track_id)
        p = self.params
        clearance_needed = p.airborne_clearance_radii * max(1.0, hit.radius_px)
        new_flight = (
            state.last_contact_ts is None
            or hit.timestamp - state.last_contact_ts > p.interaction_gap_s
            or state.clearance_px >= clearance_needed
        )
        phase = PHASE_FIRST_CONTACT if new_flight else PHASE_SUBSEQUENT_CONTACT
        state.last_contact_ts = hit.timestamp
        state.contact_px = hit.contact_px
        state.contact_center = hit.center_px
        state.clearance_px = 0.0
        state.stopped_since = None
        state.phase = phase
        state.contact_count += 1
        self.counts[phase] += 1
        return phase

    def is_landing(self, phase: str) -> bool:
        return phase in LANDING_PHASES

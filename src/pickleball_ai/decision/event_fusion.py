"""Group per-camera bounce observations into single bounce events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from ..datatypes import BounceCandidate, distance_ft
from .landing_decision import DecisionParams


def _compatible(a: BounceCandidate, b: BounceCandidate, params: DecisionParams) -> bool:
    if a.camera_id == b.camera_id:
        return False
    if abs(a.timestamp - b.timestamp) > params.max_sync_gap_s:
        return False
    if a.court_point is not None and b.court_point is not None:
        if distance_ft(a.court_point, b.court_point) > params.max_pair_distance_ft:
            return False
    return True


def pair_candidates(
    candidates: Iterable[BounceCandidate], params: Optional[DecisionParams] = None
) -> list[list[BounceCandidate]]:
    """Offline clustering (sorted by timestamp, at most one per camera)."""
    p = params or DecisionParams()
    groups: list[list[BounceCandidate]] = []
    for candidate in sorted(candidates, key=lambda c: c.timestamp):
        best_idx = None
        best_dt = float("inf")
        for idx, group in enumerate(groups):
            if any(c.camera_id == candidate.camera_id for c in group):
                continue
            if not _compatible(group[0], candidate, p):
                continue
            dt = abs(candidate.timestamp - group[0].timestamp)
            if dt < best_dt:
                best_dt = dt
                best_idx = idx
        if best_idx is None:
            groups.append([candidate])
        else:
            groups[best_idx].append(candidate)
    groups.sort(key=lambda g: min(c.timestamp for c in g))
    return groups


@dataclass
class _Pending:
    candidate: BounceCandidate
    arrival_wall: float


@dataclass
class OnlineBounceAssembler:
    params: DecisionParams = field(default_factory=DecisionParams)
    _pending: list[_Pending] = field(default_factory=list)

    def add(self, candidate: BounceCandidate, arrival_wall: float) -> Optional[list[BounceCandidate]]:
        """Add one candidate; return a completed group if it paired immediately."""
        for idx, pending in enumerate(self._pending):
            if _compatible(pending.candidate, candidate, self.params):
                del self._pending[idx]
                group = [pending.candidate, candidate]
                group.sort(key=lambda c: c.timestamp)
                return group
        self._pending.append(_Pending(candidate, float(arrival_wall)))
        return None

    def finalize_ready(self, now_wall: float, wait_s: Optional[float] = None) -> list[list[BounceCandidate]]:
        wait = self.params.pair_wait_s if wait_s is None else float(wait_s)
        ready: list[list[BounceCandidate]] = []
        keep: list[_Pending] = []
        for pending in self._pending:
            if now_wall - pending.arrival_wall >= wait:
                ready.append([pending.candidate])
            else:
                keep.append(pending)
        self._pending = keep
        ready.sort(key=lambda g: g[0].timestamp)
        return ready

    def flush(self) -> list[list[BounceCandidate]]:
        groups = pair_candidates([p.candidate for p in self._pending], self.params)
        self._pending.clear()
        return groups

    @property
    def pending(self) -> int:
        return len(self._pending)

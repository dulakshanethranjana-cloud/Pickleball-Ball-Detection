"""Software synchronization measurement.

This module measures timestamp pairing between the two capture streams.  It is
software synchronization only: it never claims hardware synchronization.
Pairs that are too far apart are rejected, and the measured skew is reported so
the ruling layer can convert it into a distance uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def required_sync_tolerance_s(ball_speed_ft_s: float, contact_accuracy_ft: float) -> float:
    """Pairing error that moves a ball by ``contact_accuracy_ft`` in flight.

    A ball travelling ``v`` ft/s shifts ``v * dt`` feet when the two views are
    paired ``dt`` apart, so the maximum tolerable skew for a required contact
    accuracy is ``accuracy / v``.  This is derived, not chosen: at 45 ft/s a
    0.083 ft (1 in) accuracy needs an 1.8 ms pairing, far below what USB
    software capture can guarantee - which is exactly why the per-event skew
    is also carried into the ruling uncertainty.
    """
    speed = float(ball_speed_ft_s)
    accuracy = float(contact_accuracy_ft)
    if not np.isfinite(speed) or speed <= 0 or not np.isfinite(accuracy) or accuracy <= 0:
        return float("nan")
    return accuracy / speed


def sync_gate(skew_s: float, ball_speed_ft_s: float, contact_accuracy_ft: float) -> tuple[bool, float]:
    """Per-event gate: is the pairing skew small enough for this ball speed?"""
    required = required_sync_tolerance_s(ball_speed_ft_s, contact_accuracy_ft)
    if not np.isfinite(required):
        return False, required
    return abs(float(skew_s)) <= required, required


@dataclass(frozen=True)
class SyncReport:
    source: str
    tolerance_s: float
    pairs: int
    accepted: int
    rejected: int
    median_skew_s: float
    p95_skew_s: float
    max_skew_s: float
    ok: bool
    reason: str
    ruling_tolerance_s: float = float("nan")
    ruling_ok: bool = True
    derivation: str = ""

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "tolerance_s": self.tolerance_s,
            "pairs": self.pairs,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "median_skew_s": round(self.median_skew_s, 4),
            "p95_skew_s": round(self.p95_skew_s, 4),
            "max_skew_s": round(self.max_skew_s, 4),
            "ok": self.ok,
            "reason": self.reason,
            "ruling_tolerance_s": None
            if not np.isfinite(self.ruling_tolerance_s)
            else round(self.ruling_tolerance_s, 6),
            "ruling_ok": self.ruling_ok,
            "derivation": self.derivation,
        }

    @classmethod
    def shared_timeline(
        cls,
        tolerance_s: float = 0.30,
        ruling_tolerance_s: float = float("nan"),
        derivation: str = "",
    ) -> "SyncReport":
        """Recorded video files share one media clock by construction."""
        return cls(
            source="recorded files (shared media timeline)",
            tolerance_s=tolerance_s,
            pairs=0,
            accepted=0,
            rejected=0,
            median_skew_s=0.0,
            p95_skew_s=0.0,
            max_skew_s=0.0,
            ok=True,
            reason="file mode: both streams advance on the same media timestamps",
            ruling_tolerance_s=ruling_tolerance_s,
            ruling_ok=True,
            derivation=derivation,
        )


def evaluate_sync(
    skews_s: list[float],
    tolerance_s: float = 0.30,
    min_pairs: int = 5,
    min_accept_ratio: float = 0.9,
    source: str = "live pairing",
    ruling_tolerance_s: float = float("nan"),
    derivation: str = "",
) -> SyncReport:
    values = np.asarray([abs(float(v)) for v in skews_s if np.isfinite(v)])
    if values.size == 0:
        return SyncReport(
            source=source,
            tolerance_s=tolerance_s,
            pairs=0,
            accepted=0,
            rejected=0,
            median_skew_s=float("nan"),
            p95_skew_s=float("nan"),
            max_skew_s=float("nan"),
            ok=False,
            reason="no timestamp pairs measured",
            ruling_tolerance_s=ruling_tolerance_s,
            ruling_ok=False,
            derivation=derivation,
        )
    accepted = int(np.sum(values <= tolerance_s))
    pairs = int(values.size)
    ratio = accepted / pairs
    median = float(np.median(values))
    p95 = float(np.percentile(values, 95))
    maximum = float(values.max())
    ok = pairs >= min_pairs and ratio >= min_accept_ratio and p95 <= tolerance_s
    if ok:
        reason = "software sync within tolerance"
    elif pairs < min_pairs:
        reason = f"only {pairs} timestamp pairs measured (need {min_pairs})"
    elif p95 > tolerance_s:
        reason = f"p95 skew {p95 * 1000:.0f} ms exceeds {tolerance_s * 1000:.0f} ms"
    else:
        reason = f"{pairs - accepted} of {pairs} pairs exceeded the tolerance"
    ruling_ok = True
    if np.isfinite(ruling_tolerance_s):
        ruling_ok = p95 <= float(ruling_tolerance_s)
        if not ruling_ok:
            reason = (
                f"{reason}; p95 skew {p95 * 1000:.1f} ms exceeds the derived "
                f"ruling tolerance {ruling_tolerance_s * 1000:.1f} ms"
            )
    return SyncReport(
        source=source,
        tolerance_s=tolerance_s,
        pairs=pairs,
        accepted=accepted,
        rejected=pairs - accepted,
        median_skew_s=median,
        p95_skew_s=p95,
        max_skew_s=maximum,
        ok=bool(ok),
        reason=reason,
        ruling_tolerance_s=ruling_tolerance_s,
        ruling_ok=bool(ruling_ok),
        derivation=derivation,
    )


class SyncMonitor:
    """Accumulates timestamp skews for both capture streams."""

    def __init__(
        self,
        tolerance_s: float = 0.30,
        min_pairs: int = 5,
        ruling_tolerance_s: float = float("nan"),
        derivation: str = "",
    ) -> None:
        self.tolerance_s = float(tolerance_s)
        self.min_pairs = int(min_pairs)
        self.ruling_tolerance_s = float(ruling_tolerance_s)
        self.derivation = str(derivation)
        self._skews_s: list[float] = []

    def observe(self, timestamp_a_s: float, timestamp_b_s: float) -> float:
        skew = abs(float(timestamp_a_s) - float(timestamp_b_s))
        self._skews_s.append(skew)
        return skew

    def report(self, source: str = "live pairing") -> SyncReport:
        return evaluate_sync(
            self._skews_s,
            tolerance_s=self.tolerance_s,
            min_pairs=self.min_pairs,
            source=source,
            ruling_tolerance_s=self.ruling_tolerance_s,
            derivation=self.derivation,
        )

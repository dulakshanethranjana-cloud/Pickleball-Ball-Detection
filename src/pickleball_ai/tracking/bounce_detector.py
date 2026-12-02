"""Temporal bounce detection from a ball track.

A bounce is the instant the ball's vertical motion reverses at the ground:
in image coordinates the ball centre reaches a local maximum in ``y`` (lowest
point on screen), the vertical velocity changes from downward (positive dy/dt)
to upward (negative dy/dt), and the ball loses energy.  A parabola is fitted to
the samples around the peak to estimate the contact time at sub-frame
resolution; the contact pixel is the fitted centre plus the fitted apparent
radius.

The detector never looks at a single frame.  It requires a full falling branch,
a full rising branch and a quadratic fit whose vertex sits on the candidate.
Isolated detector dropouts are tolerated up to ``max_sample_gap_s`` so that a
brief loss of confidence at the moment of contact does not erase a real bounce,
while long gaps are still rejected so occlusions cannot manufacture one.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..datatypes import TrackSample

Reason = str


@dataclass
class BounceParams:
    peak_window: int = 3
    slope_window: int = 4
    lookahead: int = 2
    # Instantaneous vertical speed at the contact is near zero, so this is only
    # a sanity floor; the falling/rising shape and travel carry the decision.
    min_pre_speed_px_s: float = 25.0
    min_post_speed_px_s: float = 35.0
    min_vertical_travel_px: float = 7.0
    min_interval_s: float = 0.30
    max_fit_residual_px: float = 10.0
    max_energy_ratio: float = 5.0
    history: int = 40
    # One or two missed detections are common around ground contact (low
    # confidence, motion blur); a longer gap must not be bridged by a fit.
    max_sample_gap_s: float = 0.15
    max_vertex_offset_s: float = 0.12
    # A longer dropout may still be bridged when the fitted apex lands inside
    # the gap and below every observed centre; otherwise it is rejected.
    max_bridge_gap_s: float = 0.25
    bridge_vertex_margin_px: float = 1.0
    # Small, distant balls move fewer pixels for the same physical drop.
    travel_radius_factor: float = 0.6
    min_travel_floor_px: float = 3.0
    max_rejection_log: int = 200


@dataclass
class BounceHit:
    track_id: int
    timestamp: float
    frame_index: int
    center_px: tuple[float, float]
    radius_px: float
    contact_px: tuple[float, float]
    detection_conf: float
    support: int
    fit_residual_px: float
    pre_speed_px_s: float
    post_speed_px_s: float
    vertex_y_px: float
    bridged_gap_s: float = 0.0
    samples: list[TrackSample] = field(default_factory=list, repr=False)

    @property
    def bottom_center_px(self) -> tuple[float, float]:
        return self.contact_px


@dataclass
class _TrackState:
    samples: deque = field(default_factory=lambda: deque(maxlen=40))
    last_bounce_ts: float = -1e9
    seen: set[float] = field(default_factory=set)
    candidates: int = 0
    accepted: int = 0
    rejected: int = 0
    reasons: Counter = field(default_factory=Counter)
    rejections: list[dict] = field(default_factory=list)
    acceptances: list[dict] = field(default_factory=list)


class BounceDetector:
    def __init__(self, params: Optional[BounceParams] = None) -> None:
        self.params = params or BounceParams()
        self._states: dict[int, _TrackState] = {}

    def reset(self) -> None:
        self._states.clear()

    def drop_track(self, track_id: int) -> None:
        self._states.pop(int(track_id), None)

    def stats(self) -> dict:
        """Counts and rejection reasons for validation reports."""
        candidates = sum(s.candidates for s in self._states.values())
        accepted = sum(s.accepted for s in self._states.values())
        rejected = sum(s.rejected for s in self._states.values())
        reasons: Counter[str] = Counter()
        rejections: list[dict] = []
        acceptances: list[dict] = []
        for state in self._states.values():
            reasons.update(state.reasons)
            rejections.extend(state.rejections)
            acceptances.extend(state.acceptances)
        rejections.sort(key=lambda item: item["timestamp"])
        acceptances.sort(key=lambda item: item["timestamp"])
        return {
            "candidates": candidates,
            "accepted": accepted,
            "rejected": rejected,
            "reasons": dict(reasons),
            "rejections": rejections,
            "acceptances": acceptances,
        }

    def ingest(self, sample: TrackSample) -> list[BounceHit]:
        if not sample.detected:
            return []
        if not (np.isfinite(sample.cx) and np.isfinite(sample.cy)):
            return []
        state = self._states.setdefault(
            int(sample.track_id), _TrackState(samples=deque(maxlen=self.params.history))
        )
        if state.samples and sample.timestamp <= state.samples[-1].timestamp:
            return []
        state.samples.append(sample)
        p = self.params
        # The candidate must have ``peak_window`` samples on both sides.  The
        # look-ahead may not be shorter than the half-window, otherwise the
        # right edge of the fitted window would fall past the newest sample.
        lookahead = max(int(p.lookahead), int(p.peak_window))
        needed = int(p.peak_window) + lookahead + 1
        if len(state.samples) < needed:
            return []
        candidate_index = len(state.samples) - 1 - lookahead
        return self._check_peak(state, candidate_index)

    def flush(self) -> list[BounceHit]:
        """Check the last candidates that now have a complete fitting window."""
        hits: list[BounceHit] = []
        for state in self._states.values():
            p = self.params
            n = len(state.samples)
            half = int(p.peak_window)
            if n < 2 * half + 1:
                continue
            start = max(half, n - 1 - half - 2 * half)
            for idx in range(start, n - half):
                hits.extend(self._check_peak(state, idx))
        return hits

    # -- internals ---------------------------------------------------------
    def _check_peak(self, state: _TrackState, candidate_index: int) -> list[BounceHit]:
        p = self.params
        samples = list(state.samples)
        n = len(samples)
        half = p.peak_window
        start = candidate_index - half
        stop = candidate_index + half
        if start < 0 or stop >= n:
            return []

        window = samples[start : stop + 1]
        candidate = samples[candidate_index]
        ys = np.array([s.cy for s in window], dtype=np.float64)
        if candidate.cy < float(np.max(ys)) - 1e-6:
            return []
        if candidate.timestamp in state.seen:
            return []
        state.seen.add(candidate.timestamp)
        state.candidates += 1

        p = self.params
        ts = np.array([s.timestamp for s in window], dtype=np.float64)
        xs = np.array([s.cx for s in window], dtype=np.float64)
        radii = np.array([s.radius_px for s in window], dtype=np.float64)
        order = np.argsort(ts)
        ts_sorted = ts[order]
        gaps = np.diff(ts_sorted)
        if np.any(gaps <= 0):
            return self._reject(state, candidate, "duplicate_timestamp")
        median_gap = float(np.median(gaps))
        gap_limit = max(float(p.max_sample_gap_s), 2.5 * median_gap)
        max_gap = float(np.max(gaps))
        bridge: Optional[tuple[float, float]] = None
        if max_gap > gap_limit:
            if max_gap > float(p.max_bridge_gap_s):
                return self._reject(state, candidate, "gap")
            bridge_index = int(np.argmax(gaps))
            bridge = (float(ts_sorted[bridge_index]), float(ts_sorted[bridge_index + 1]))

        t0 = float(ts_sorted[0])
        tt = ts_sorted - t0
        try:
            coeff_y = np.polyfit(tt, ys[order], 2)
            coeff_x = np.polyfit(tt, xs[order], 2)
            coeff_r = np.polyfit(tt, radii[order], 1)
        except Exception:
            return self._reject(state, candidate, "fit_failed")
        a, b, _ = coeff_y
        if a >= -1e-9:
            return self._reject(state, candidate, "no_apex")
        vertex_t = -b / (2.0 * a)
        vertex_ts = float(t0 + vertex_t)
        if not (ts_sorted[0] - 1e-6 <= vertex_ts <= ts_sorted[-1] + 1e-6):
            return self._reject(state, candidate, "vertex_outside")
        vertex_y = float(np.polyval(coeff_y, vertex_t))
        vertex_x = float(np.polyval(coeff_x, vertex_t))
        vertex_r = float(max(0.5, np.polyval(coeff_r, vertex_t)))

        fitted = np.polyval(coeff_y, tt)
        residual = float(np.sqrt(np.mean((fitted - ys[order]) ** 2)))
        if residual > p.max_fit_residual_px:
            return self._reject(state, candidate, "residual")
        if abs(vertex_ts - candidate.timestamp) > p.max_vertex_offset_s:
            if bridge is None or not (bridge[0] + 1e-6 < vertex_ts < bridge[1] - 1e-6):
                return self._reject(state, candidate, "vertex_offset")
            # Bridging is only allowed when the fitted contact is at least as
            # low as every observed sample.  Otherwise the polynomial is just
            # interpolating a dropout, not recovering a hidden ground contact.
            if vertex_y < float(np.max(ys)) - float(p.bridge_vertex_margin_px):
                return self._reject(state, candidate, "bridged_above")

        pre_start = max(0, candidate_index - p.slope_window)
        post_stop = min(n, candidate_index + p.slope_window + 1)
        pre = samples[pre_start : candidate_index + 1]
        post = samples[candidate_index:post_stop]
        if len(pre) < 3 or len(post) < 3:
            return self._reject(state, candidate, "support")

        pre_ys = np.array([s.cy for s in pre], dtype=np.float64)
        jitter = max(1.5, 0.35 * float(candidate.radius_px))
        if np.any(np.diff(pre_ys) < -jitter):
            return self._reject(state, candidate, "pre_not_falling")
        travel = float(candidate.cy - pre[0].cy)
        travel_min = min(
            float(p.min_vertical_travel_px),
            max(float(p.min_travel_floor_px), float(p.travel_radius_factor) * candidate.radius_px),
        )
        if travel < travel_min:
            return self._reject(state, candidate, "travel")

        pre_speed = self._slope(pre, require_positive=True)
        post_speed = self._slope(post, require_positive=False)
        if pre_speed < p.min_pre_speed_px_s:
            return self._reject(state, candidate, "pre_speed")
        if post_speed < p.min_post_speed_px_s:
            return self._reject(state, candidate, "post_speed")
        if post_speed > p.max_energy_ratio * max(pre_speed, p.min_pre_speed_px_s):
            return self._reject(state, candidate, "energy_ratio")
        if vertex_ts - state.last_bounce_ts < p.min_interval_s:
            return self._reject(state, candidate, "duplicate_event")

        state.last_bounce_ts = vertex_ts
        state.accepted += 1
        conf = float(np.mean([s.conf for s in window]))
        if len(state.acceptances) < p.max_rejection_log:
            state.acceptances.append(
                {
                    "track_id": int(candidate.track_id),
                    "timestamp": round(float(vertex_ts), 4),
                    "frame_index": int(candidate.frame_index),
                    "detection_conf": round(conf, 3),
                    "support": int(len(window)),
                    "fit_residual_px": round(residual, 3),
                    "pre_speed_px_s": round(pre_speed, 2),
                    "post_speed_px_s": round(post_speed, 2),
                    "bridged_gap_s": round(max_gap if bridge is not None else 0.0, 4),
                }
            )
        hit = BounceHit(
            track_id=candidate.track_id,
            timestamp=vertex_ts,
            frame_index=candidate.frame_index,
            center_px=(vertex_x, vertex_y),
            radius_px=vertex_r,
            contact_px=(vertex_x, vertex_y + vertex_r),
            detection_conf=conf,
            support=len(window),
            fit_residual_px=residual,
            pre_speed_px_s=pre_speed,
            post_speed_px_s=post_speed,
            vertex_y_px=vertex_y,
            bridged_gap_s=max_gap if bridge is not None else 0.0,
            samples=window,
        )
        return [hit]

    def _reject(self, state: _TrackState, candidate: TrackSample, reason: Reason) -> list:
        state.rejected += 1
        state.reasons[reason] += 1
        if len(state.rejections) < self.params.max_rejection_log:
            state.rejections.append(
                {
                    "track_id": int(candidate.track_id),
                    "timestamp": round(float(candidate.timestamp), 4),
                    "frame_index": int(candidate.frame_index),
                    "reason": reason,
                    "cy": round(float(candidate.cy), 2),
                    "radius_px": round(float(candidate.radius_px), 2),
                }
            )
        return []

    @staticmethod
    def _slope(samples: list[TrackSample], require_positive: bool) -> float:
        ts = np.array([s.timestamp for s in samples], dtype=np.float64)
        ys = np.array([s.cy for s in samples], dtype=np.float64)
        if len(ts) < 2 or np.ptp(ts) <= 0:
            return 0.0
        slope = float(np.polyfit(ts, ys, 1)[0])
        if require_positive:
            return max(0.0, slope)
        # Ascending motion means y decreases, so report the positive magnitude.
        return max(0.0, -slope)

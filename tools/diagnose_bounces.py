"""Visual and numerical diagnostics for every bounce candidate.

This tool replays the real detection, tracking and bounce components on a clip
and writes, for every accepted or rejected candidate:

* a raw contact frame and an annotated wide still;
* a 3x3 sequence of cropped original frames around the candidate;
* a trajectory plot with the fitted parabola, samples, gaps and thresholds;
* an event JSON with the window samples and every gate value.

It does not decide whether a candidate is a real bounce; the reviewer
assessment is recorded separately.  The public clips have no frame-accurate
manual ground truth.

Example:
    python tools/diagnose_bounces.py
    python tools/diagnose_bounces.py --clips demo demo2 --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.camera.video_capture import VideoSource  # noqa: E402
from pickleball_ai.config import load_config  # noqa: E402
from pickleball_ai.datatypes import BallDetection, TrackSample  # noqa: E402
from pickleball_ai.detection.ball_detector import BallDetector  # noqa: E402
from pickleball_ai.evidence.decision_history import format_timestamp  # noqa: E402
from pickleball_ai.tracking.ball_tracker import BallTracker  # noqa: E402
from pickleball_ai.tracking.bounce_detector import BounceDetector  # noqa: E402

DEFAULT_VIDEO_DIR = ROOT / "data/public/good_pickleball/videos"
DEFAULT_OUTPUT = ROOT / "output/bounce_diagnostics"
STRONG = (80, 200, 80)
WEAK = (60, 170, 255)
TRACK = (255, 80, 255)
CONTACT = (0, 0, 255)
WHITE = (245, 245, 245)


def _fmt_time(ts: float) -> str:
    return format_timestamp(ts).replace(":", "-").replace(".", "-")


def _reason_text(reason: Optional[str]) -> str:
    return "ACCEPTED" if reason is None else f"REJECTED: {reason}"


def _nearest_sample(samples: list[TrackSample], sample: TrackSample) -> int:
    return min(range(len(samples)), key=lambda i: abs(samples[i].timestamp - sample.timestamp))


def _window(samples: list[TrackSample], center: int, half: int) -> list[TrackSample]:
    lo, hi = center - half, center + half
    if lo < 0 or hi >= len(samples):
        return []
    return samples[lo : hi + 1]


def _metrics(
    window: list[TrackSample],
    candidate: TrackSample,
    params,
    conf_threshold: float,
) -> dict:
    """Recompute the same gates used by BounceDetector for one window."""
    ts = np.array([s.timestamp for s in window], dtype=np.float64)
    ys = np.array([s.cy for s in window], dtype=np.float64)
    xs = np.array([s.cx for s in window], dtype=np.float64)
    radii = np.array([s.radius_px for s in window], dtype=np.float64)
    order = np.argsort(ts)
    ts_sorted, ys_sorted = ts[order], ys[order]
    gaps = np.diff(ts_sorted)
    median_gap = float(np.median(gaps)) if len(gaps) else 0.0
    gap_limit = max(float(params.max_sample_gap_s), 2.5 * median_gap)
    max_gap = float(np.max(gaps)) if len(gaps) else 0.0

    t0 = float(ts_sorted[0])
    tt = ts_sorted - t0
    coeff_y = np.polyfit(tt, ys_sorted, 2)
    coeff_x = np.polyfit(tt, xs[order], 2)
    coeff_r = np.polyfit(tt, radii[order], 1)
    a, b, _ = coeff_y
    vertex_t = -b / (2.0 * a) if a < -1e-9 else float("nan")
    vertex_ts = float(t0 + vertex_t) if math.isfinite(vertex_t) else float("nan")
    vertex_y = float(np.polyval(coeff_y, vertex_t)) if math.isfinite(vertex_t) else float("nan")
    vertex_x = float(np.polyval(coeff_x, vertex_t)) if math.isfinite(vertex_t) else float("nan")
    vertex_r = float(max(0.5, np.polyval(coeff_r, vertex_t))) if math.isfinite(vertex_t) else float("nan")
    residual = float(np.sqrt(np.mean((np.polyval(coeff_y, tt) - ys_sorted) ** 2)))

    idx = int(np.argmin(np.abs(ts - candidate.timestamp)))
    pre = window[max(0, idx - params.slope_window) : idx + 1]
    post = window[idx : min(len(window), idx + params.slope_window + 1)]

    def slope(seq: list[TrackSample], positive: bool) -> float:
        t = np.array([s.timestamp for s in seq], dtype=np.float64)
        y = np.array([s.cy for s in seq], dtype=np.float64)
        if len(t) < 2 or np.ptp(t) <= 0:
            return 0.0
        value = float(np.polyfit(t, y, 1)[0])
        return max(0.0, value) if positive else max(0.0, -value)

    pre_speed = slope(pre, True)
    post_speed = slope(post, False)
    jitter = max(1.5, 0.35 * float(candidate.radius_px))
    travel = float(candidate.cy - pre[0].cy) if pre else 0.0
    travel_min = min(
        float(params.min_vertical_travel_px),
        max(float(params.min_travel_floor_px), float(params.travel_radius_factor) * candidate.radius_px),
    )
    detection_confs = [s.conf for s in window]
    return {
        "window_start_s": round(float(ts_sorted[0]), 4),
        "window_end_s": round(float(ts_sorted[-1]), 4),
        "support": len(window),
        "max_gap_s": round(max_gap, 4),
        "median_gap_s": round(median_gap, 4),
        "gap_limit_s": round(gap_limit, 4),
        "gap_exceeded": bool(max_gap > gap_limit),
        "gap_bridgeable": bool(max_gap <= float(params.max_bridge_gap_s)),
        "linearity": round(float(np.corrcoef(tt, ys_sorted)[0, 1]), 4) if len(tt) > 2 else 0.0,
        "vertex_ts": None if not math.isfinite(vertex_ts) else round(vertex_ts, 4),
        "vertex_y_px": None if not math.isfinite(vertex_y) else round(vertex_y, 3),
        "vertex_x_px": None if not math.isfinite(vertex_x) else round(vertex_x, 3),
        "vertex_radius_px": None if not math.isfinite(vertex_r) else round(vertex_r, 3),
        "vertex_offset_s": (
            None if not math.isfinite(vertex_ts) else round(abs(vertex_ts - candidate.timestamp), 4)
        ),
        "vertex_in_window": bool(
            math.isfinite(vertex_ts)
            and ts_sorted[0] - 1e-6 <= vertex_ts <= ts_sorted[-1] + 1e-6
        ),
        "fit_residual_px": round(residual, 3),
        "pre_speed_px_s": round(pre_speed, 3),
        "post_speed_px_s": round(post_speed, 3),
        "energy_ratio": round(post_speed / max(pre_speed, 1e-6), 3),
        "travel_px": round(travel, 3),
        "travel_min_px": round(travel_min, 3),
        "falling_branch_ok": bool(np.all(np.diff([s.cy for s in pre]) >= -jitter)),
        "detection_conf_mean": round(float(np.mean(detection_confs)), 3),
        "weak_samples": int(sum(1 for c in detection_confs if c < conf_threshold)),
        "strong_samples": int(sum(1 for c in detection_confs if c >= conf_threshold)),
        "samples": [
            {
                "frame_index": int(s.frame_index),
                "timestamp": round(float(s.timestamp), 4),
                "cx": round(float(s.cx), 2),
                "cy": round(float(s.cy), 2),
                "radius_px": round(float(s.radius_px), 2),
                "conf": round(float(s.conf), 3),
            }
            for s in window
        ],
    }


def _draw_text(image, lines: list[str], origin=(12, 24), scale=0.55) -> None:
    x, y = origin
    for line in lines:
        cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)
        y += int(22 * scale / 0.55)


def _annotate_frame(
    frame: np.ndarray,
    detections: list[BallDetection],
    sample: Optional[TrackSample],
    trail: list[TrackSample],
    event: dict,
    contact: Optional[tuple[float, float]],
) -> np.ndarray:
    image = frame.copy()
    for det in detections:
        color = WEAK if det.recovery_only else STRONG
        cv2.rectangle(
            image,
            (int(det.x1), int(det.y1)),
            (int(det.x2), int(det.y2)),
            color,
            1 if det.recovery_only else 2,
        )
    if len(trail) > 1:
        pts = np.array([[int(s.cx), int(s.cy)] for s in trail], dtype=np.int32)
        cv2.polylines(image, [pts], False, TRACK, 1, cv2.LINE_AA)
    if sample is not None:
        center = (int(round(sample.cx)), int(round(sample.cy)))
        cv2.circle(image, center, max(3, int(round(sample.radius_px))), TRACK, 2, cv2.LINE_AA)
        cv2.putText(
            image,
            f"id {sample.track_id} conf {sample.conf:.2f}",
            (center[0] + 8, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            TRACK,
            1,
            cv2.LINE_AA,
        )
    if contact is not None and np.isfinite(contact[0]) and np.isfinite(contact[1]):
        point = (int(round(contact[0])), int(round(contact[1])))
        cv2.drawMarker(image, point, CONTACT, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
        cv2.putText(
            image,
            "contact",
            (point[0] + 9, point[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            CONTACT,
            1,
            cv2.LINE_AA,
        )
    status = _reason_text(event.get("reason"))
    lines = [
        f"{Path(event['clip']).name}  track {event['track_id']}  frame {event['frame_index']}  t={event['timestamp']:.3f}s",
        status,
        f"conf {event['metrics']['detection_conf_mean']:.2f}  support {event['metrics']['support']}  "
        f"res {event['metrics']['fit_residual_px']:.2f}px  gap {event['metrics']['max_gap_s']:.3f}s",
        f"pre {event['metrics']['pre_speed_px_s']:.1f}  post {event['metrics']['post_speed_px_s']:.1f}  "
        f"ratio {event['metrics']['energy_ratio']:.2f}",
    ]
    _draw_text(image, lines)
    return image


def _crop_box(
    frames: list[tuple[int, Optional[TrackSample], list[BallDetection]]],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    xs, ys, radii = [], [], []
    for _, sample, dets in frames:
        if sample is not None:
            xs.append(sample.cx)
            ys.append(sample.cy)
            radii.append(sample.radius_px)
        for det in dets:
            xs.extend([det.cx, det.cx])
            ys.extend([det.cy, det.cy])
    if not xs:
        return 0, 0, width, height
    pad = max(90.0, 5.0 * max(radii or [10.0]))
    x0, x1 = min(xs) - pad, max(xs) + pad
    y0, y1 = min(ys) - pad, max(ys) + pad
    aspect = 4.0 / 3.0
    if (x1 - x0) / max(1.0, y1 - y0) < aspect:
        grow = ((y1 - y0) * aspect - (x1 - x0)) / 2.0
        x0, x1 = x0 - grow, x1 + grow
    else:
        grow = ((x1 - x0) / aspect - (y1 - y0)) / 2.0
        y0, y1 = y0 - grow, y1 + grow
    x0 = max(0, int(x0))
    y0 = max(0, int(y0))
    x1 = min(width, int(x1))
    y1 = min(height, int(y1))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def _sequence(
    frame_indices: list[int],
    frames: dict[int, np.ndarray],
    detections_by_index: dict[int, list[BallDetection]],
    samples_by_index: dict[int, list[TrackSample]],
    track_id: int,
    event: dict,
    contact: Optional[tuple[float, float]],
    width: int,
    height: int,
    output: Path,
) -> bool:
    tiles = []
    selected = frame_indices[:9]
    while len(selected) < 9:
        selected.append(selected[-1])
    raw = []
    for idx in selected:
        frame = frames.get(idx)
        if frame is None:
            return False
        dets = detections_by_index.get(idx, [])
        tid_samples = [s for s in samples_by_index.get(idx, []) if s.track_id == track_id]
        sample = tid_samples[0] if tid_samples else None
        raw.append((idx, sample, dets))
    x, y, w, h = _crop_box(raw, width, height)
    for idx, sample, dets in raw:
        frame = frames[idx]
        annotated = _annotate_frame(frame, dets, sample, [], event, contact)
        crop = annotated[y : y + h, x : x + w]
        tile = cv2.resize(crop, (480, 360), interpolation=cv2.INTER_LINEAR)
        ts = event["timestamp"] + (idx - event["frame_index"]) / max(1.0, event["fps"])
        _draw_text(
            tile,
            [f"f{idx}  {format_timestamp(ts)}  {'det' if sample is not None else 'no detection'}"],
            origin=(8, 18),
            scale=0.5,
        )
        tiles.append(tile)
    rows = [np.hstack(tiles[i : i + 3]) for i in range(0, 9, 3)]
    grid = np.vstack(rows)
    cv2.imwrite(str(output), grid)
    return True


def _trajectory_plot(
    track_samples: list[TrackSample],
    window: list[TrackSample],
    candidate: TrackSample,
    metrics: dict,
    event: dict,
    conf_threshold: float,
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rel = np.array([s.timestamp - candidate.timestamp for s in track_samples])
    ys = np.array([s.cy for s in track_samples])
    confs = np.array([s.conf for s in track_samples])
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=130)
    ax.plot(rel, ys, color="#888888", lw=1.0, zorder=1)
    strong = confs >= conf_threshold
    ax.scatter(rel[strong], ys[strong], s=34, color="#2e7d32", zorder=3, label="strong detection")
    ax.scatter(rel[~strong], ys[~strong], s=34, color="#ef6c00", zorder=3, label="recovery detection")
    for s in window:
        ax.axvline(s.timestamp - candidate.timestamp, color="#dddddd", lw=0.7, zorder=0)
    if len(window) >= 3:
        t = np.array([s.timestamp for s in window]) - candidate.timestamp
        y = np.array([s.cy for s in window])
        coeff = np.polyfit(t, y, 2)
        grid = np.linspace(t.min() - 0.05, t.max() + 0.05, 100)
        ax.plot(grid, np.polyval(coeff, grid), color="#1565c0", lw=1.6, label="fitted parabola")
        if metrics["vertex_ts"] is not None:
            ax.axvline(metrics["vertex_ts"] - candidate.timestamp, color="#1565c0", ls="--", lw=1.0)
            ax.scatter(
                [metrics["vertex_ts"] - candidate.timestamp],
                [metrics["vertex_y_px"]],
                marker="x",
                s=60,
                color="#1565c0",
                zorder=4,
                label="fitted apex",
            )
    for i in range(len(window) - 1):
        gap = window[i + 1].timestamp - window[i].timestamp
        if gap > metrics["gap_limit_s"]:
            ax.axvspan(
                window[i].timestamp - candidate.timestamp,
                window[i + 1].timestamp - candidate.timestamp,
                color="#ffcdd2",
                alpha=0.6,
                zorder=0,
            )
    ax.axvline(0.0, color="#c62828", lw=1.2)
    ax.scatter([0.0], [candidate.cy], marker="o", s=70, facecolors="none", edgecolors="#c62828", zorder=5, label="candidate")
    ax.invert_yaxis()
    ax.set_xlabel("time relative to candidate (s)")
    ax.set_ylabel("ball centre cy (px, increasing downward)")
    ax.grid(alpha=0.2)
    title = _reason_text(event.get("reason"))
    lines = [
        title,
        f"track {event['track_id']}  frame {event['frame_index']}  t={event['timestamp']:.3f}s  conf {metrics['detection_conf_mean']:.2f}",
        f"support {metrics['support']}  gap {metrics['max_gap_s']:.3f}s (limit {metrics['gap_limit_s']:.3f})  "
        f"residual {metrics['fit_residual_px']:.2f}px",
        f"pre {metrics['pre_speed_px_s']:.1f}px/s  post {metrics['post_speed_px_s']:.1f}px/s  "
        f"ratio {metrics['energy_ratio']:.2f}  travel {metrics['travel_px']:.1f}px",
    ]
    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.4,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#999999"),
    )
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _event_record(
    clip: Path,
    sample: TrackSample,
    kind: str,
    reason: Optional[str],
    samples: list[TrackSample],
    params,
    conf_threshold: float,
    fps: float,
) -> Optional[dict]:
    center = _nearest_sample(samples, sample)
    window = _window(samples, center, int(params.peak_window))
    if len(window) != 2 * int(params.peak_window) + 1:
        return None
    metrics = _metrics(window, sample, params, conf_threshold)
    return {
        "clip": str(clip),
        "kind": kind,
        "reason": reason,
        "track_id": int(sample.track_id),
        "timestamp": round(float(sample.timestamp), 4),
        "frame_index": int(sample.frame_index),
        "fps": round(float(fps), 3),
        "candidate": {
            "cx": round(float(sample.cx), 2),
            "cy": round(float(sample.cy), 2),
            "radius_px": round(float(sample.radius_px), 2),
            "conf": round(float(sample.conf), 3),
        },
        "metrics": metrics,
    }


def _process_clip(
    video: Path,
    config,
    output_root: Path,
    detector: BallDetector,
) -> list[dict]:
    spec = config.camera_specs()[0]
    source = VideoSource(
        str(video),
        width=int(config.cameras["camera1"].width),
        height=int(config.cameras["camera1"].height),
        fps=int(config.cameras["camera1"].fps),
        backend=config.cameras["camera1"].backend,
    )
    if not source.open():
        raise RuntimeError(f"cannot open {video}: {source.status.error}")
    tracker = BallTracker(
        min_hits=config.tracking.min_hits,
        max_coast=config.tracking.max_coast,
        gate_px=config.tracking.gate_px,
        gate_radius_factor=config.tracking.gate_radius_factor,
        max_speed_px_s=config.tracking.max_speed_px_s,
        meas_var=config.tracking.meas_var,
        accel_var=config.tracking.accel_var,
        recovery_gate_px=config.tracking.recovery_gate_px,
    )
    params = config.bounce.to_params()
    bounce = BounceDetector(params)
    track_samples: dict[int, list[TrackSample]] = defaultdict(list)
    samples_by_index: dict[int, list[TrackSample]] = defaultdict(list)
    detections_by_index: dict[int, list[BallDetection]] = {}
    frames_seen = 0
    width = height = 0
    while True:
        item = source.read_next()
        if item is None:
            break
        frame, index, ts = item
        height, width = frame.shape[:2]
        adjusted = float(ts) + float(spec.time_offset_s)
        detections = detector.detect(frame)
        detections_by_index[index] = detections
        updates = tracker.update(adjusted, detections, index)
        for update in updates:
            for sample in update.samples:
                track_samples[sample.track_id].append(sample)
                samples_by_index[sample.frame_index].append(sample)
                bounce.ingest(sample)
        frames_seen += 1
    for hit in bounce.flush():
        track_samples[hit.track_id].append(hit.samples[-1])
    stats = bounce.stats()

    events: list[dict] = []
    for item in stats["acceptances"]:
        track_id = int(item["track_id"])
        samples = track_samples.get(track_id, [])
        match = next(
            (s for s in samples if int(s.frame_index) == int(item["frame_index"])),
            None,
        )
        if match is None:
            continue
        record = _event_record(video, match, "accepted", None, samples, params, config.model.conf, source.media_fps)
        if record is not None:
            events.append(record)
    for item in stats["rejections"]:
        track_id = int(item["track_id"])
        samples = track_samples.get(track_id, [])
        match = next(
            (s for s in samples if int(s.frame_index) == int(item["frame_index"])),
            None,
        )
        if match is None:
            continue
        record = _event_record(
            video,
            match,
            "rejected",
            item["reason"],
            samples,
            params,
            config.model.conf,
            source.media_fps,
        )
        if record is not None:
            events.append(record)
    events.sort(key=lambda e: e["timestamp"])

    needed = set()
    for event in events:
        for offset in range(-24, 25):
            idx = event["frame_index"] + offset
            if 0 <= idx < frames_seen:
                needed.add(idx)
    frames: dict[int, np.ndarray] = {}
    source.close()
    source = VideoSource(
        str(video),
        width=int(config.cameras["camera1"].width),
        height=int(config.cameras["camera1"].height),
        fps=int(config.cameras["camera1"].fps),
        backend=config.cameras["camera1"].backend,
    )
    if not source.open():
        raise RuntimeError(f"cannot reopen {video}: {source.status.error}")
    while True:
        item = source.read_next()
        if item is None:
            break
        frame, index, _ = item
        if index in needed:
            frames[index] = frame
    source.close()

    clip_dir = output_root / video.stem
    clip_dir.mkdir(parents=True, exist_ok=True)
    for number, event in enumerate(events, start=1):
        tag = (
            f"c{number:02d}_{event['kind']}_"
            f"{_fmt_time(event['timestamp'])}_f{event['frame_index']:03d}_t{event['track_id']:02d}"
        )
        case_dir = clip_dir / tag
        case_dir.mkdir(parents=True, exist_ok=True)
        event["case_dir"] = str(case_dir.relative_to(ROOT))
        event["id"] = f"{video.stem}_c{number:02d}"
        metrics = event["metrics"]
        contact = None
        if metrics["vertex_x_px"] is not None:
            contact = (
                float(metrics["vertex_x_px"]),
                float(metrics["vertex_y_px"]) + float(metrics["vertex_radius_px"]),
            )
        frame = frames.get(event["frame_index"])
        if frame is not None:
            cv2.imwrite(str(case_dir / "contact_original.jpg"), frame)
            annotated = _annotate_frame(
                frame,
                detections_by_index.get(event["frame_index"], []),
                next(
                    (
                        s
                        for s in samples_by_index.get(event["frame_index"], [])
                        if s.track_id == event["track_id"]
                    ),
                    None,
                ),
                [],
                event,
                contact,
            )
            cv2.imwrite(str(case_dir / "contact_annotated.jpg"), annotated)
        sequence_indices = [
            event["frame_index"] + offset
            for offset in (-15, -12, -9, -6, -3, 0, 3, 6, 9)
        ]
        sequence_indices = [i for i in sequence_indices if i in frames]
        if sequence_indices:
            _sequence(
                sequence_indices,
                frames,
                detections_by_index,
                samples_by_index,
                event["track_id"],
                event,
                contact,
                width,
                height,
                case_dir / "sequence.jpg",
            )
        track_id = event["track_id"]
        keep = [
            s
            for s in track_samples.get(track_id, [])
            if abs(s.timestamp - event["timestamp"]) <= 0.90
        ]
        window = [
            event["metrics"]["samples"][0],
        ]
        actual_window = _window(
            track_samples.get(track_id, []),
            _nearest_sample(
                track_samples.get(track_id, []),
                next(
                    s
                    for s in track_samples.get(track_id, [])
                    if int(s.frame_index) == event["frame_index"]
                ),
            ),
            int(params.peak_window),
        )
        _trajectory_plot(
            keep,
            actual_window,
            next(
                s
                for s in track_samples.get(track_id, [])
                if int(s.frame_index) == event["frame_index"]
            ),
            metrics,
            event,
            config.model.conf,
            case_dir / "trajectory.png",
        )
        (case_dir / "event.json").write_text(
            json.dumps(event, indent=2), encoding="utf-8"
        )

    summary = {
        "clip": str(video),
        "frames": frames_seen,
        "fps": round(source.media_fps, 3),
        "events": events,
    }
    (clip_dir / "candidates.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return events


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--clips", nargs="*", default=None, help="clip stems")
    parser.add_argument("--config", type=Path, default=ROOT / "config/settings.yaml")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=None)
    args = parser.parse_args(argv)

    stems = args.clips
    if stems:
        videos = [args.videos / f"{stem}.mp4" for stem in stems]
    else:
        videos = sorted(args.videos.glob("*.mp4"))
    missing = [str(path) for path in videos if not path.exists()]
    if missing:
        print(f"[error] missing clips: {missing}")
        return 2
    if not videos:
        print(f"[error] no mp4 clips in {args.videos}")
        return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = args.output_dir / stamp
    output_root.mkdir(parents=True, exist_ok=True)
    all_events: list[dict] = []
    for video in videos:
        config = load_config(args.config)
        if args.device:
            config.model.device = args.device
        if args.conf is not None:
            config.model.conf = args.conf
        detector = BallDetector(
            config.model_path,
            imgsz=config.model.imgsz,
            conf=config.model.conf,
            iou=config.model.iou,
            device=config.model.device,
            max_det=config.model.max_det,
            recovery_conf=config.model.recovery_conf,
        )
        print(f"[diagnose] {video.name}")
        events = _process_clip(video, config, output_root, detector)
        all_events.extend(events)
        print(f"[diagnose] {video.name}: {len(events)} candidate(s)")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": str(args.config.relative_to(ROOT)),
        "scope": "public clips; visual review of system candidates, no manual ground truth",
        "candidates": all_events,
    }
    (output_root / "diagnostics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    lines = [
        "# Bounce candidate diagnostics",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "This folder contains original frames, annotated stills, 3x3 frame strips, "
        "trajectory fits and the exact gate values for every candidate produced by "
        "the current detector.  Assessments are visual review, not manual "
        "frame-accurate ground truth.",
        "",
        "| ID | Clip | Time | Frame | Track | Status | Support | Conf | Gap s | Residual px | Pre/Post px/s | Ratio |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for event in all_events:
        m = event["metrics"]
        lines.append(
            f"| {event['id']} | {Path(event['clip']).name} | {format_timestamp(event['timestamp'])} | "
            f"{event['frame_index']} | {event['track_id']} | {_reason_text(event['reason'])} | "
            f"{m['support']} | {m['detection_conf_mean']:.2f} | {m['max_gap_s']:.3f} | "
            f"{m['fit_residual_px']:.2f} | {m['pre_speed_px_s']:.1f}/{m['post_speed_px_s']:.1f} | "
            f"{m['energy_ratio']:.2f} |"
        )
    lines += [
        "",
        "Each candidate folder contains `contact_original.jpg`, "
        "`contact_annotated.jpg`, `sequence.jpg`, `trajectory.png` and `event.json`.",
        "",
    ]
    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[diagnose] output={output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

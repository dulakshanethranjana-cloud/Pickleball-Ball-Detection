"""Compare manual ball annotations with recorded bounce decisions.

The report keeps three things separate:

* manual ground truth (this module only reads reviewed annotation files),
* model predictions (``bounce_decisions.json`` from a live/demo session),
* the synthetic flag, when the caller says the footage is synthetic.

Nothing here treats a prediction as a label.  When an annotation file is not
marked reviewed the evaluator refuses to run unless the caller explicitly opts
in; even then the report is flagged ``preliminary``.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..annotation.schema import Annotation, AnnotationError, load_annotations

# The model speaks in pipeline phases; reviewers use the simpler vocabulary.
MODEL_PHASE_MAP = {
    "airborne": "flying",
    "first_contact": "first_contact",
    "bouncing_up": "bouncing",
    "subsequent_contact": "bouncing",
    "rolling": "rolling",
    "stopped": "stopped",
    "unknown": "unknown",
}

TRUTH_PHASES = ("flying", "first_contact", "bouncing", "rolling", "stopped", "unknown")

NOTE = (
    "Ground truth is limited to frames a human annotated. Predictions are model "
    "output, not labels. Localization compares the model's ball centre with the "
    "manually marked ball centre in pixels; no court-feet accuracy is measured."
)


@dataclass
class TruthEvent:
    frame: int
    timestamp: float
    phase: str
    center: Optional[tuple[float, float]]
    notes: str = ""


@dataclass
class PredictionEvent:
    index: int
    event_id: Optional[int]
    timestamp: float
    frame: Optional[int]
    phase: str
    center: Optional[tuple[float, float]]
    contact: Optional[tuple[float, float]]
    technical: Optional[str]


@dataclass
class Match:
    prediction: PredictionEvent
    truth: TruthEvent
    time_error_s: float
    frame_error: Optional[int]
    center_error_px: Optional[float]


def _as_point(value) -> Optional[tuple[float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        return float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None


def collect_truth_events(annotations, rolling_gap_s: float = 5.0) -> dict:
    first: list[TruthEvent] = []
    subsequent: list[TruthEvent] = []
    rolling_frames: list[int] = []
    stopped_frames: list[int] = []
    visible_frames = 0
    for item in annotations.sorted_annotations():
        center = None
        if item.ball_visible and item.ball_center_x is not None and item.ball_center_y is not None:
            visible_frames += 1
            center = (float(item.ball_center_x), float(item.ball_center_y))
        event = TruthEvent(
            frame=item.frame_number,
            timestamp=item.timestamp,
            phase=item.phase,
            center=center,
            notes=item.notes,
        )
        if item.phase == "first_contact":
            first.append(event)
        elif item.phase == "bouncing":
            subsequent.append(event)
        elif item.phase == "rolling":
            rolling_frames.append(item.frame_number)
        elif item.phase == "stopped":
            stopped_frames.append(item.frame_number)
    fps = annotations.fps
    gap_frames = max(1, int(round(fps * float(rolling_gap_s))))
    rolling = _intervals(rolling_frames, gap_frames, fps)
    stopped = _intervals(stopped_frames, gap_frames, fps)
    return {
        "first_contacts": first,
        "subsequent_bounces": subsequent,
        "all_bounces": sorted(first + subsequent, key=lambda e: e.timestamp),
        "rolling_intervals": rolling,
        "rolling_frames": rolling_frames,
        "stopped_intervals": stopped,
        "stopped_frames": stopped_frames,
        "visible_frames": visible_frames,
        "annotated_frames": len(annotations.annotations),
    }


def _intervals(frames: Sequence[int], max_gap_frames: int, fps: float) -> list[dict]:
    """Group sparse phase marks into start/end spans.

    Reviewers are asked to mark the first and the last frame of a rolling
    phase, so two marks several seconds apart still describe one interval.
    """
    ordered = sorted({int(frame) for frame in frames})
    intervals: list[list[int]] = []
    for frame in ordered:
        if intervals and frame - intervals[-1][1] <= max_gap_frames:
            intervals[-1][1] = frame
        else:
            intervals.append([frame, frame])
    return [
        {
            "start_frame": start,
            "end_frame": end,
            "start_s": round(start / fps, 4),
            "end_s": round(end / fps, 4),
        }
        for start, end in intervals
    ]


def load_predictions(path: str | Path) -> list[PredictionEvent]:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    bounces = data.get("bounces", []) if isinstance(data, dict) else data
    if not isinstance(bounces, list):
        raise ValueError(f"{path}: bounces must be a list")

    events: list[PredictionEvent] = []
    for index, bounce in enumerate(bounces):
        if not isinstance(bounce, dict):
            continue
        observations = bounce.get("observations") or []
        observation = observations[0] if observations and isinstance(observations[0], dict) else {}
        timestamp = bounce.get("timestamp_s", observation.get("timestamp"))
        if timestamp is None:
            continue
        frame = observation.get("frame_index")
        frame = int(frame) if isinstance(frame, int) else None
        events.append(
            PredictionEvent(
                index=index,
                event_id=bounce.get("event_id"),
                timestamp=float(timestamp),
                frame=frame,
                phase=str(observation.get("phase", "unknown")),
                center=_as_point(observation.get("center_px")),
                contact=_as_point(observation.get("contact_px")),
                technical=bounce.get("technical_classification"),
            )
        )
    return events


def annotation_phase_at(annotations, frame: int, window: int) -> Optional[dict]:
    best: Optional[Annotation] = None
    best_distance: Optional[int] = None
    for number in range(frame - window, frame + window + 1):
        item = annotations.get(number)
        if item is None:
            continue
        distance = abs(number - frame)
        if best_distance is None or distance < best_distance:
            best, best_distance = item, distance
    if best is None:
        return None
    return {
        "phase": best.phase,
        "frame_number": best.frame_number,
        "distance_frames": best_distance,
    }


def _in_interval(frame: int, intervals: Sequence[dict]) -> Optional[dict]:
    for interval in intervals:
        if interval["start_frame"] <= frame <= interval["end_frame"]:
            return interval
    return None


def match_first_contacts(
    predictions: Sequence[PredictionEvent],
    truths: Sequence[TruthEvent],
    time_tolerance_s: float,
) -> tuple[list[Match], list[PredictionEvent], list[TruthEvent], list[PredictionEvent]]:
    pairs: list[tuple[float, int, int]] = []
    for p_index, prediction in enumerate(predictions):
        for t_index, truth in enumerate(truths):
            delta = abs(prediction.timestamp - truth.timestamp)
            if delta <= time_tolerance_s:
                pairs.append((delta, p_index, t_index))
    pairs.sort()

    used_predictions: set[int] = set()
    used_truths: set[int] = set()
    matches: list[Match] = []
    for delta, p_index, t_index in pairs:
        if p_index in used_predictions or t_index in used_truths:
            continue
        used_predictions.add(p_index)
        used_truths.add(t_index)
        prediction = predictions[p_index]
        truth = truths[t_index]
        center_error = None
        if prediction.center is not None and truth.center is not None:
            center_error = float(
                np.hypot(prediction.center[0] - truth.center[0], prediction.center[1] - truth.center[1])
            )
        matches.append(
            Match(
                prediction=prediction,
                truth=truth,
                time_error_s=delta,
                frame_error=None if prediction.frame is None else prediction.frame - truth.frame,
                center_error_px=center_error,
            )
        )

    matched_truths = {m.truth.frame for m in matches}
    extras = [p for i, p in enumerate(predictions) if i not in used_predictions]
    duplicates = [
        p
        for p in extras
        if any(abs(p.timestamp - truth.timestamp) <= time_tolerance_s for truth in truths)
    ]
    false_positives = [p for p in extras if p not in duplicates]
    missed = [t for t in truths if t.frame not in matched_truths]
    matches.sort(key=lambda m: m.prediction.timestamp)
    return matches, false_positives, missed, duplicates


def _stats(values: Sequence[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "max": None}
    return {
        "count": len(values),
        "mean": round(float(statistics.fmean(values)), 4),
        "median": round(float(statistics.median(values)), 4),
        "max": round(float(max(values)), 4),
    }


def _event_row(prediction: PredictionEvent, truth: Optional[TruthEvent], match: Optional[Match]) -> dict:
    return {
        "event_id": prediction.event_id,
        "predicted_frame": prediction.frame,
        "predicted_time_s": round(prediction.timestamp, 4),
        "predicted_phase": prediction.phase,
        "truth_frame": None if truth is None else truth.frame,
        "truth_time_s": None if truth is None else round(truth.timestamp, 4),
        "truth_phase": None if truth is None else truth.phase,
        "time_error_s": None if match is None else round(match.time_error_s, 4),
        "frame_error": None if match is None else match.frame_error,
        "center_error_px": None
        if match is None or match.center_error_px is None
        else round(match.center_error_px, 2),
    }


def evaluate_case(
    video_id: str,
    annotations_path: str | Path,
    predictions_path: str | Path,
    time_tolerance_s: float = 0.35,
    localization_tolerance_px: float = 15.0,
    phase_window_frames: int = 3,
    rolling_gap_s: float = 5.0,
    allow_unreviewed: bool = False,
    synthetic: bool = False,
) -> dict:
    annotations_path = Path(annotations_path)
    predictions_path = Path(predictions_path)
    annotations = load_annotations(annotations_path)
    if annotations.video_id != video_id:
        raise AnnotationError(
            f"{annotations_path}: video_id={annotations.video_id!r} does not match {video_id!r}"
        )
    if not annotations.reviewed and not allow_unreviewed:
        raise AnnotationError(
            f"{annotations_path} is not marked reviewed; finish the manual review and press 'm' "
            "in the annotation tool, or pass --allow-unreviewed for a preliminary check"
        )

    truth = collect_truth_events(annotations, rolling_gap_s=rolling_gap_s)
    predictions = load_predictions(predictions_path)
    matches, false_positives, missed, duplicates = match_first_contacts(
        predictions, truth["first_contacts"], time_tolerance_s
    )

    time_errors = [m.time_error_s for m in matches]
    center_errors = [m.center_error_px for m in matches if m.center_error_px is not None]
    frame_errors = [m.frame_error for m in matches if m.frame_error is not None]

    phase_rows = []
    phase_comparable = 0
    phase_correct = 0
    for match in matches:
        predicted_phase = MODEL_PHASE_MAP.get(match.prediction.phase, match.prediction.phase)
        truth_phase = match.truth.phase
        comparable = predicted_phase in TRUTH_PHASES and truth_phase in TRUTH_PHASES
        if comparable:
            phase_comparable += 1
            if predicted_phase == truth_phase:
                phase_correct += 1
        phase_rows.append(
            {
                "event_id": match.prediction.event_id,
                "predicted_phase": match.prediction.phase,
                "predicted_phase_mapped": predicted_phase,
                "truth_phase": truth_phase,
                "match": predicted_phase == truth_phase,
            }
        )

    rolling_as_landing = []
    stopped_as_landing = []
    phase_context_missing = 0
    for prediction in predictions:
        frame = prediction.frame
        if frame is None:
            frame = annotations.frame_for_timestamp(prediction.timestamp)
        rolling_hit = _in_interval(frame, truth["rolling_intervals"])
        stopped_hit = _in_interval(frame, truth["stopped_intervals"])
        context = annotation_phase_at(annotations, frame, phase_window_frames)
        if context is None:
            phase_context_missing += 1
        if rolling_hit is not None or (context is not None and context["phase"] == "rolling"):
            rolling_as_landing.append(
                {
                    "event_id": prediction.event_id,
                    "predicted_time_s": round(prediction.timestamp, 4),
                    "predicted_frame": prediction.frame,
                    "rolling_interval": rolling_hit,
                    "labelled_phase_near": None if context is None else context["phase"],
                }
            )
        elif stopped_hit is not None or (context is not None and context["phase"] == "stopped"):
            stopped_as_landing.append(
                {
                    "event_id": prediction.event_id,
                    "predicted_time_s": round(prediction.timestamp, 4),
                    "predicted_frame": prediction.frame,
                    "stopped_interval": stopped_hit,
                    "labelled_phase_near": None if context is None else context["phase"],
                }
            )

    subsequent_hits = [
        p
        for p in predictions
        if any(
            abs(p.timestamp - event.timestamp) <= time_tolerance_s
            for event in truth["subsequent_bounces"]
        )
    ]

    first_truth = truth["first_contacts"]
    report = {
        "video_id": video_id,
        "synthetic": bool(synthetic),
        "preliminary": not annotations.reviewed,
        "sources": {
            "ground_truth": "manual annotations (reviewed)"
            if annotations.reviewed
            else "manual annotations (NOT reviewed)",
            "predictions": "model session; not ground truth",
        },
        "note": NOTE,
        "inputs": {
            "annotations": str(annotations_path),
            "predictions": str(predictions_path),
            "fps": annotations.fps,
            "frame_count": annotations.frame_count,
            "time_tolerance_s": float(time_tolerance_s),
            "localization_tolerance_px": float(localization_tolerance_px),
            "phase_window_frames": int(phase_window_frames),
        },
        "labels": {
            "annotated_frames": truth["annotated_frames"],
            "ball_marked_frames": truth["visible_frames"],
            "first_contacts": len(first_truth),
            "subsequent_bounces": len(truth["subsequent_bounces"]),
            "rolling_intervals": truth["rolling_intervals"],
            "stopped_intervals": truth["stopped_intervals"],
        },
        "predictions": {
            "count": len(predictions),
            "phases": _count_by(p.phase for p in predictions),
            "technical": _count_by(str(p.technical) for p in predictions if p.technical is not None),
        },
        "matching": {
            "matched": len(matches),
            "missed": len(missed),
            "false_positives": len(false_positives),
            "duplicates": len(duplicates),
            "precision": round(len(matches) / len(predictions), 4) if predictions else None,
            "recall": round(len(matches) / len(first_truth), 4) if first_truth else None,
            "missed_events": [_event_row_truth(event) for event in missed],
            "false_positive_events": [_event_row(p, None, None) for p in false_positives],
            "duplicate_events": [_event_row(p, None, None) for p in duplicates],
        },
        "time_error_s": {**_stats(time_errors), "tolerance_s": float(time_tolerance_s)},
        "frame_error": _stats([float(v) for v in frame_errors]),
        "localization_px": {
            **_stats(center_errors),
            "within_tolerance": sum(1 for value in center_errors if value <= localization_tolerance_px),
            "tolerance_px": float(localization_tolerance_px),
            "quantity": "model ball centre vs manually marked ball centre",
        },
        "phase_agreement": {
            "comparable": phase_comparable,
            "correct": phase_correct,
            "ratio": round(phase_correct / phase_comparable, 4) if phase_comparable else None,
            "rows": phase_rows,
            "events_without_nearby_label": phase_context_missing,
        },
        "rolling": {
            "predictions_during_rolling": rolling_as_landing,
            "predictions_during_stopped": stopped_as_landing,
        },
        "diagnostics": {
            "predictions_near_subsequent_bounces": len(subsequent_hits),
            "subsequent_bounce_note": (
                "The current pipeline scores only first contacts; predictions that "
                "coincide with labelled subsequent bounces are still counted as false "
                "positives against first-contact labels."
            ),
        },
        "events": [
            _event_row(m.prediction, m.truth, m)
            for m in matches
        ],
    }
    return report


def _event_row_truth(event: TruthEvent) -> dict:
    return {
        "truth_frame": event.frame,
        "truth_time_s": round(event.timestamp, 4),
        "truth_phase": event.phase,
        "notes": event.notes,
    }


def _count_by(values) -> dict:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def combine_reports(reports: Sequence[dict]) -> dict:
    """Aggregate per-video reports; pooled source errors, summed counts."""
    if not reports:
        raise ValueError("no reports to combine")
    time_errors = []
    center_errors = []
    frame_errors = []
    matched = missed = false_positives = duplicates = predictions = first_contacts = 0
    phase_comparable = phase_correct = 0
    rolling_hits = stopped_hits = 0
    for report in reports:
        matching = report["matching"]
        matched += matching["matched"]
        missed += matching["missed"]
        false_positives += matching["false_positives"]
        duplicates += matching["duplicates"]
        predictions += report["predictions"]["count"]
        first_contacts += report["labels"]["first_contacts"]
        phase_comparable += report["phase_agreement"]["comparable"]
        phase_correct += report["phase_agreement"]["correct"]
        rolling_hits += len(report["rolling"]["predictions_during_rolling"])
        stopped_hits += len(report["rolling"]["predictions_during_stopped"])
        for row in report["events"]:
            if row["time_error_s"] is not None:
                time_errors.append(row["time_error_s"])
            if row["center_error_px"] is not None:
                center_errors.append(row["center_error_px"])
            if row["frame_error"] is not None:
                frame_errors.append(float(row["frame_error"]))
    return {
        "videos": [report["video_id"] for report in reports],
        "synthetic": all(report["synthetic"] for report in reports),
        "preliminary": any(report["preliminary"] for report in reports),
        "sources": {
            "ground_truth": "summary of per-video manual annotations",
            "predictions": "summary of per-video model sessions; not ground truth",
        },
        "note": NOTE,
        "counts": {
            "videos": len(reports),
            "first_contacts": first_contacts,
            "predictions": predictions,
            "matched": matched,
            "missed": missed,
            "false_positives": false_positives,
            "duplicates": duplicates,
            "predictions_during_rolling": rolling_hits,
            "predictions_during_stopped": stopped_hits,
        },
        "detection": {
            "precision": round(matched / predictions, 4) if predictions else None,
            "recall": round(matched / first_contacts, 4) if first_contacts else None,
        },
        "time_error_s": _stats(time_errors),
        "frame_error": _stats(frame_errors),
        "localization_px": _stats(center_errors),
        "phase_agreement": {
            "comparable": phase_comparable,
            "correct": phase_correct,
            "ratio": round(phase_correct / phase_comparable, 4) if phase_comparable else None,
        },
        "per_video": [
            {
                "video_id": report["video_id"],
                "labels": report["labels"]["first_contacts"],
                "predictions": report["predictions"]["count"],
                "matched": report["matching"]["matched"],
                "missed": report["matching"]["missed"],
                "false_positives": report["matching"]["false_positives"],
                "duplicates": report["matching"]["duplicates"],
                "phase_ratio": report["phase_agreement"]["ratio"],
                "rolling_as_landing": len(report["rolling"]["predictions_during_rolling"]),
            }
            for report in reports
        ],
    }


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value}"


def to_markdown(report: dict, combined: bool = False) -> str:
    title = "Combined annotation evaluation" if combined else f"Annotation evaluation: {report['video_id']}"
    lines = [f"# {title}", ""]
    lines.append(
        "> Ground truth: manual annotations. Predictions: model output. "
        "Predictions are never used as labels."
    )
    if report.get("preliminary"):
        lines.append(">")
        lines.append("> **PRELIMINARY:** the annotation file is not marked reviewed.")
    if report.get("synthetic"):
        lines.append(">")
        lines.append("> Data source: **synthetic footage**; these numbers do not describe real play.")
    lines.append("")

    if combined:
        lines.extend(["## Counts", "", "| metric | value |", "| --- | --- |"])
        for key, value in report["counts"].items():
            lines.append(f"| {key} | {value} |")
        lines.extend(["", "## Detection", "", "| metric | value |", "| --- | --- |"])
        lines.append(f"| precision (matched/predictions) | {_fmt(report['detection']['precision'])} |")
        lines.append(f"| recall (matched/labelled first contacts) | {_fmt(report['detection']['recall'])} |")
        lines.append(f"| time error mean / max (s) | {_fmt(report['time_error_s']['mean'])} / {_fmt(report['time_error_s']['max'])} |")
        lines.append(f"| ball-centre error mean / max (px) | {_fmt(report['localization_px']['mean'])} / {_fmt(report['localization_px']['max'])} |")
        lines.append(f"| phase agreement | {_fmt(report['phase_agreement']['ratio'])} |")
        lines.extend(["", "## Per video", "", "| video | labels | predictions | matched | missed | false pos | duplicates | phase ratio | rolling as landing |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for row in report["per_video"]:
            lines.append(
                f"| {row['video_id']} | {row['labels']} | {row['predictions']} | {row['matched']} | "
                f"{row['missed']} | {row['false_positives']} | {row['duplicates']} | "
                f"{_fmt(row['phase_ratio'])} | {row['rolling_as_landing']} |"
            )
    else:
        labels = report["labels"]
        lines.extend(
            [
                "## Manual labels",
                "",
                f"- annotated frames: {labels['annotated_frames']}",
                f"- frames with a marked ball: {labels['ball_marked_frames']}",
                f"- first contacts: {labels['first_contacts']}",
                f"- subsequent bounces: {labels['subsequent_bounces']}",
                f"- rolling intervals: {len(labels['rolling_intervals'])}",
                f"- stopped intervals: {len(labels['stopped_intervals'])}",
                "",
                "## Predictions",
                "",
                f"- bounce predictions: {report['predictions']['count']}",
                f"- phases: {report['predictions']['phases']}",
                "",
                "## First-contact matching",
                "",
                "| metric | value |",
                "| --- | --- |",
                f"| matched | {report['matching']['matched']} |",
                f"| missed | {report['matching']['missed']} |",
                f"| false positives | {report['matching']['false_positives']} |",
                f"| duplicates | {report['matching']['duplicates']} |",
                f"| precision | {_fmt(report['matching']['precision'])} |",
                f"| recall | {_fmt(report['matching']['recall'])} |",
                f"| time error mean / median / max (s) | {_fmt(report['time_error_s']['mean'])} / {_fmt(report['time_error_s']['median'])} / {_fmt(report['time_error_s']['max'])} |",
                f"| frame error mean / max | {_fmt(report['frame_error']['mean'])} / {_fmt(report['frame_error']['max'])} |",
                f"| ball-centre error mean / median / max (px) | {_fmt(report['localization_px']['mean'])} / {_fmt(report['localization_px']['median'])} / {_fmt(report['localization_px']['max'])} |",
                f"| within {report['localization_px']['tolerance_px']} px | {report['localization_px']['within_tolerance']} / {report['localization_px']['count']} |",
                "",
                "## Phase agreement",
                "",
                f"- comparable matched events: {report['phase_agreement']['comparable']}",
                f"- correct phase: {report['phase_agreement']['correct']} "
                f"({_fmt(report['phase_agreement']['ratio'])})",
                "",
                "## Rolling",
                "",
                f"- predictions during labelled rolling: {len(report['rolling']['predictions_during_rolling'])}",
                f"- predictions during labelled stopped: {len(report['rolling']['predictions_during_stopped'])}",
                "",
                "## Events",
                "",
                "| event | pred frame | truth frame | dt (s) | dpx | pred phase | truth phase |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in report["events"]:
            lines.append(
                f"| {_fmt(row['event_id'])} | {_fmt(row['predicted_frame'])} | {_fmt(row['truth_frame'])} | "
                f"{_fmt(row['time_error_s'])} | {_fmt(row['center_error_px'])} | "
                f"{row['predicted_phase']} | {_fmt(row['truth_phase'])} |"
            )
        lines.extend(
            [
                "",
                "## Missed and extra predictions",
                "",
                f"- missed labelled contacts: {report['matching']['missed']}",
                f"- false positives: {report['matching']['false_positives']}",
                f"- duplicates: {report['matching']['duplicates']}",
                "",
                "## Limits",
                "",
                f"- {report['note']}",
                f"- {report['diagnostics']['subsequent_bounce_note']}",
                "",
            ]
        )
    return "\n".join(lines)

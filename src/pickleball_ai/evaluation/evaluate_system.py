"""Compare recorded bounce decisions with ground-truth annotations.

The evaluator is intentionally explicit about what it measures: bounce
detection (time matching), landing-position error in court feet, and the
technical / official labels.  No accuracy is claimed for footage that has no
ground truth, and synthetic results are labelled as such.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


@dataclass
class Match:
    prediction: dict
    truth: dict
    time_error_s: float
    landing_error_ft: Optional[float]


def _load_bounces(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        bounces = data.get("bounces", [])
    else:
        bounces = data
    return [item for item in bounces if isinstance(item, dict)]


def _landing_error(prediction: dict, truth: dict) -> Optional[float]:
    predicted = prediction.get("contact_court_ft")
    expected = truth.get("court_point_ft")
    if predicted is None or expected is None:
        return None
    return float(np.hypot(predicted[0] - expected[0], predicted[1] - expected[1]))


def match_bounces(
    predictions: Sequence[dict],
    truths: Sequence[dict],
    time_tolerance_s: float = 0.35,
) -> tuple[list[Match], list[int], list[int], list[int]]:
    """One-to-one nearest-time matching.

    Returns ``(matches, unmatched_predictions, missed_truths, duplicates)``.
    A prediction beyond the time tolerance is unmatched; a second prediction
    inside the tolerance of an already matched truth is a duplicate.
    """
    pending = sorted(range(len(truths)), key=lambda idx: float(truths[idx]["timestamp"]))
    pairs: list[tuple[float, int, int]] = []
    for p_idx, prediction in enumerate(predictions):
        ts = float(prediction["timestamp_s"])
        for t_idx in pending:
            dt = abs(ts - float(truths[t_idx]["timestamp"]))
            if dt <= time_tolerance_s:
                pairs.append((dt, p_idx, t_idx))
    pairs.sort()
    used_predictions: set[int] = set()
    used_truths: set[int] = set()
    matches: list[Match] = []
    for dt, p_idx, t_idx in pairs:
        if p_idx in used_predictions or t_idx in used_truths:
            continue
        used_predictions.add(p_idx)
        used_truths.add(t_idx)
        matches.append(
            Match(
                prediction=predictions[p_idx],
                truth=truths[t_idx],
                time_error_s=dt,
                landing_error_ft=_landing_error(predictions[p_idx], truths[t_idx]),
            )
        )
    duplicates = [
        idx
        for idx, prediction in enumerate(predictions)
        if idx not in used_predictions
        and any(
            abs(float(prediction["timestamp_s"]) - float(truths[t_idx]["timestamp"]))
            <= time_tolerance_s
            for t_idx in range(len(truths))
        )
    ]
    false_positives = [
        idx
        for idx, prediction in enumerate(predictions)
        if idx not in used_predictions and idx not in duplicates
    ]
    missed = [idx for idx in range(len(truths)) if idx not in used_truths]
    matches.sort(key=lambda item: float(item.prediction["timestamp_s"]))
    return matches, false_positives, missed, duplicates


def _technical_key(label: str | None) -> str | None:
    """The internal label stays "ON LINE"; the rulebook/UI label is "ON"."""
    return "ON" if label == "ON LINE" else label


def evaluate_session(
    session_dir: str | Path,
    ground_truth_path: str | Path,
    time_tolerance_s: float = 0.35,
    position_tolerance_ft: float = 1.0,
) -> dict:
    session_dir = Path(session_dir)
    truth_data = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    truths = [item for item in truth_data.get("bounces", []) if isinstance(item, dict)]
    decisions_path = session_dir / "bounce_decisions.json"
    if not decisions_path.exists():
        raise FileNotFoundError(f"missing decision history: {decisions_path}")
    predictions = _load_bounces(decisions_path)
    matches, false_positives, missed, duplicates = match_bounces(
        predictions, truths, time_tolerance_s
    )

    errors = [
        match.landing_error_ft
        for match in matches
        if match.landing_error_ft is not None
    ]
    technical_correct = 0
    official_correct = 0
    for match in matches:
        predicted = match.prediction.get("technical_classification")
        expected = match.truth.get("technical")
        if _technical_key(predicted) == _technical_key(expected):
            technical_correct += 1
        if match.prediction.get("official_ruling") == match.truth.get("official"):
            official_correct += 1

    rows = []
    for match in matches:
        rows.append(
            {
                "event_id": match.prediction.get("event_id"),
                "truth_time_s": round(float(match.truth["timestamp"]), 4),
                "predicted_time_s": round(float(match.prediction["timestamp_s"]), 4),
                "time_error_s": round(float(match.time_error_s), 4),
                "truth_point_ft": match.truth.get("court_point_ft"),
                "predicted_point_ft": match.prediction.get("contact_court_ft"),
                "landing_error_ft": None
                if match.landing_error_ft is None
                else round(float(match.landing_error_ft), 3),
                "truth_technical": match.truth.get("technical"),
                "predicted_technical": match.prediction.get("technical_classification"),
                "truth_official": match.truth.get("official"),
                "predicted_official": match.prediction.get("official_ruling"),
                "evidence_status": match.prediction.get("evidence_status"),
                "refinement": match.prediction.get("refinement"),
            }
        )

    tolerance_pass = sum(1 for error in errors if error <= position_tolerance_ft)
    report = {
        "session": str(session_dir),
        "ground_truth": str(ground_truth_path),
        "synthetic": bool(truth_data.get("synthetic", False)),
        "note": "Bounce matching uses timestamps; labels and landing errors are "
        "reported only for matched bounces.",
        "counts": {
            "ground_truth": len(truths),
            "predictions": len(predictions),
            "matched": len(matches),
            "missed": len(missed),
            "false_positives": len(false_positives),
            "duplicates": len(duplicates),
        },
        "detection": {
            "precision": round(len(matches) / max(1, len(predictions)), 4),
            "recall": round(len(matches) / max(1, len(truths)), 4),
        },
        "landing_error_ft": {
            "mean": None if not errors else round(float(statistics.fmean(errors)), 3),
            "median": None if not errors else round(float(statistics.median(errors)), 3),
            "max": None if not errors else round(float(max(errors)), 3),
            "within_tolerance": tolerance_pass,
            "tolerance_ft": float(position_tolerance_ft),
        },
        "classification": {
            "technical_correct": technical_correct,
            "official_correct": official_correct,
            "matched": len(matches),
        },
        "status_counts": _status_counts(predictions),
        "bounces": rows,
    }
    report["passed"] = bool(
        truths
        and not missed
        and not false_positives
        and not duplicates
        and errors
        and max(errors) <= position_tolerance_ft
        and official_correct == len(matches)
    )
    return report


def _status_counts(predictions: Sequence[dict]) -> dict:
    counts: dict[str, int] = {}
    for prediction in predictions:
        status = str(prediction.get("evidence_status", "UNKNOWN"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def format_report(report: dict) -> str:
    counts = report["counts"]
    landing = report["landing_error_ft"]
    lines = [
        f"Session: {report['session']}",
        f"Ground truth: {report['ground_truth']} "
        f"({'synthetic' if report['synthetic'] else 'real footage'})",
        f"Bounces: {counts['ground_truth']} truth, {counts['predictions']} predicted, "
        f"{counts['matched']} matched, {counts['missed']} missed, "
        f"{counts['false_positives']} false positives, {counts['duplicates']} duplicates",
        f"Detection: precision {report['detection']['precision']:.3f}, "
        f"recall {report['detection']['recall']:.3f}",
        "Landing error: "
        f"mean {landing['mean']} ft, median {landing['median']} ft, max {landing['max']} ft "
        f"({landing['within_tolerance']}/{counts['matched']} within {landing['tolerance_ft']:.2f} ft)",
        "Classification: "
        f"technical {report['classification']['technical_correct']}/{counts['matched']}, "
        f"official {report['classification']['official_correct']}/{counts['matched']}",
        f"Evidence status: {report['status_counts']}",
        f"Result: {'PASS' if report['passed'] else 'FAIL'}",
    ]
    if report["bounces"]:
        lines.append("")
        lines.append("Per bounce:")
        for row in report["bounces"]:
            lines.append(
                f"  {row['event_id']:>3} t={row['predicted_time_s']:.3f}s "
                f"(truth {row['truth_time_s']:.3f}) "
                f"point={row['predicted_point_ft']} truth={row['truth_point_ft']} "
                f"err={row['landing_error_ft']} ft "
                f"{row['predicted_technical']}/{row['predicted_official']} "
                f"(truth {row['truth_technical']}/{row['truth_official']}) "
                f"{row['evidence_status']}"
            )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a session against ground-truth bounce annotations"
    )
    parser.add_argument("--session", required=True, help="Session output directory")
    parser.add_argument("--ground-truth", required=True, help="ground_truth.json path")
    parser.add_argument("--time-tolerance", type=float, default=0.35)
    parser.add_argument("--position-tolerance", type=float, default=1.0)
    parser.add_argument("--json-output", default=None, help="Optional report path")
    args = parser.parse_args(argv)
    report = evaluate_session(
        args.session,
        args.ground_truth,
        time_tolerance_s=args.time_tolerance,
        position_tolerance_ft=args.position_tolerance,
    )
    print(format_report(report))
    if args.json_output:
        Path(args.json_output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON report: {args.json_output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

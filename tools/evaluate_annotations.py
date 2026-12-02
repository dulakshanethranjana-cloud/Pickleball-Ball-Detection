"""Evaluate model bounce predictions against reviewed manual annotations.

Expected layout (video id must match between annotation and prediction dirs)::

    data/annotations/demo.json
    output/public_predictions/demo/bounce_decisions.json

Example::

    python tools/evaluate_annotations.py \
        --annotations-dir data/annotations \
        --predictions-dir output/public_predictions \
        --reports-dir reports/annotation_eval

The evaluator refuses unreviewed annotation files unless
``--allow-unreviewed`` is passed; the resulting report is then marked
preliminary.  Model predictions are never treated as ground truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.annotation.schema import AnnotationError, AnnotationFile, load_annotations  # noqa: E402
from pickleball_ai.evaluation.annotation_evaluation import (  # noqa: E402
    combine_reports,
    evaluate_case,
    to_markdown,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _print_case(report: dict) -> None:
    matching = report["matching"]
    phase = report["phase_agreement"]
    print(
        f"[case] {report['video_id']}: labels={report['labels']['first_contacts']} "
        f"predictions={report['predictions']['count']} matched={matching['matched']} "
        f"missed={matching['missed']} fp={matching['false_positives']} "
        f"dup={matching['duplicates']} phase={phase['correct']}/{phase['comparable']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--annotations-dir", default="data/annotations")
    parser.add_argument("--predictions-dir", default="output/public_predictions")
    parser.add_argument("--reports-dir", default="reports/annotation_eval")
    parser.add_argument(
        "--video-id",
        action="append",
        help="restrict evaluation to this id (repeatable); default: every annotation file",
    )
    parser.add_argument("--time-tolerance-s", type=float, default=0.35)
    parser.add_argument("--localization-tolerance-px", type=float, default=15.0)
    parser.add_argument("--phase-window-frames", type=int, default=3)
    parser.add_argument("--rolling-gap-s", type=float, default=5.0)
    parser.add_argument(
        "--allow-unreviewed",
        action="store_true",
        help="run a preliminary check on annotation files not marked reviewed",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="mark the report as synthetic footage (used by the workflow tests)",
    )
    parser.add_argument("--no-write", action="store_true", help="print only, do not write reports")
    args = parser.parse_args(argv)

    annotations_dir = Path(args.annotations_dir)
    predictions_dir = Path(args.predictions_dir)
    if not annotations_dir.is_dir():
        print(f"[error] annotations directory not found: {annotations_dir}")
        return 2
    annotation_files = sorted(annotations_dir.glob("*.json"))
    if not annotation_files:
        print(f"[error] no annotation files in {annotations_dir}")
        return 2
    loaded: list[tuple[Path, AnnotationFile]] = []
    for annotation_path in annotation_files:
        try:
            annotations = load_annotations(annotation_path)
        except (OSError, AnnotationError) as exc:
            print(f"[error] {exc}")
            return 2
        if args.video_id and annotations.video_id not in set(args.video_id):
            continue
        loaded.append((annotation_path, annotations))
    if args.video_id:
        missing = set(args.video_id) - {annotations.video_id for _, annotations in loaded}
        if missing:
            print(f"[error] no annotation file for: {', '.join(sorted(missing))}")
            return 2
    if not loaded:
        print(f"[error] no annotation files selected in {annotations_dir}")
        return 2

    reports: list[dict] = []
    for annotation_path, annotations in loaded:
        video_id = annotations.video_id
        predictions_path = predictions_dir / video_id / "bounce_decisions.json"
        if not predictions_path.exists():
            print(f"[error] missing predictions for {video_id}: {predictions_path}")
            return 2
        if not annotations.reviewed and not args.allow_unreviewed:
            print(
                f"[error] {annotation_path} is not marked reviewed. Finish the manual review "
                "and press 'm' in the annotation tool, or pass --allow-unreviewed."
            )
            return 2
        try:
            report = evaluate_case(
                video_id,
                annotation_path,
                predictions_path,
                time_tolerance_s=args.time_tolerance_s,
                localization_tolerance_px=args.localization_tolerance_px,
                phase_window_frames=args.phase_window_frames,
                rolling_gap_s=args.rolling_gap_s,
                allow_unreviewed=args.allow_unreviewed,
                synthetic=args.synthetic,
            )
        except (OSError, ValueError, AnnotationError) as exc:
            print(f"[error] {video_id}: {exc}")
            return 2
        reports.append(report)
        _print_case(report)
        if not args.no_write:
            reports_dir = Path(args.reports_dir)
            _write(reports_dir / f"{video_id}.json", json.dumps(report, indent=2))
            _write(reports_dir / f"{video_id}.md", to_markdown(report))

    combined = combine_reports(reports)
    print(
        f"[combined] videos={combined['counts']['videos']} "
        f"labels={combined['counts']['first_contacts']} "
        f"predictions={combined['counts']['predictions']} "
        f"matched={combined['counts']['matched']} "
        f"missed={combined['counts']['missed']} "
        f"fp={combined['counts']['false_positives']} "
        f"dup={combined['counts']['duplicates']} "
        f"rolling_as_landing={combined['counts']['predictions_during_rolling']}"
    )
    if combined["preliminary"]:
        print("[warning] preliminary: unreviewed annotations included")
    if not args.no_write:
        reports_dir = Path(args.reports_dir)
        _write(reports_dir / "combined.json", json.dumps(combined, indent=2))
        _write(reports_dir / "combined.md", to_markdown(combined, combined=True))
        print(f"[reports] {reports_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

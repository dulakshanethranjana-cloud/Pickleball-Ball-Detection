"""Run the line caller over public clips and report bounce evidence.

This tool does not claim accuracy: the public clips in this repository have no
frame-accurate manual bounce ground truth.  It reports what the system
measured (frames, detections, candidate/confirmed/rejected apexes, decisions)
and lists rejected apex candidates that may be missed bounces for human review.

Example:
    python tools/validate_bounces.py
    python tools/validate_bounces.py --clips demo1 demo2 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.config import load_config  # noqa: E402
from pickleball_ai.evidence.decision_history import format_timestamp  # noqa: E402
from pickleball_ai.live_cli import LiveLineCaller  # noqa: E402

DEFAULT_VIDEO_DIR = ROOT / "data/public/good_pickleball/videos"
# Every rejected local apex is reviewable except cases that are explicitly
# not a contact (no apex) or a duplicate of one already reported.
SKIP_REASONS = {"no_apex", "duplicate_event", "duplicate_timestamp"}
DECISION_LABELS = ("IN", "OUT", "ON", "UNCERTAIN")


def _decision_map(decisions) -> dict[float, object]:
    return {round(float(d.timestamp), 4): d for d in decisions}


def _summarize_clip(video: Path, caller: LiveLineCaller) -> dict:
    stats = caller.pipeline.stats()
    detector = stats["bounce_detector"]
    decisions = list(caller.history.decisions)
    by_time = _decision_map(decisions)
    accepted = detector["acceptances"]
    accepted_times = [item["timestamp"] for item in accepted]

    bounces = []
    for item in accepted:
        decision = by_time.get(item["timestamp"])
        bounces.append(
            {
                **item,
                "time": format_timestamp(item["timestamp"]),
                "decision": None if decision is None else decision.display_technical,
                "official": None if decision is None else decision.official,
                "evidence_status": None if decision is None else decision.evidence_status,
            }
        )

    possible = []
    for item in detector["rejections"]:
        if item["reason"] in SKIP_REASONS:
            continue
        nearest = min(
            (abs(item["timestamp"] - ts) for ts in accepted_times),
            default=float("inf"),
        )
        if nearest < 0.40:
            continue
        possible.append(
            {
                "start_s": round(float(item["timestamp"]) - 0.10, 3),
                "end_s": round(float(item["timestamp"]) + 0.10, 3),
                "timestamp": item["timestamp"],
                "frame_index": item["frame_index"],
                "track_id": item["track_id"],
                "reason": item["reason"],
                "nearest_confirmed_s": None if nearest == float("inf") else round(nearest, 3),
            }
        )

    return {
        "video": str(video.relative_to(ROOT)),
        "session": str(caller.session_dir.relative_to(ROOT)),
        "frames_processed": int(stats["processed_frames"]),
        "frames_seen": int(stats["frames_seen"]),
        "detections": int(stats["detections"]),
        "recovery_detections": int(stats["recovery_detections"]),
        "tracker_recovery_matches": int(stats["tracker_recovery_matches"]),
        "candidate_bounces": int(detector["candidates"]),
        "confirmed_bounces": int(detector["accepted"]),
        "rejected_candidates": int(detector["rejected"]),
        "rejection_reasons": detector["reasons"],
        "bounces": bounces,
        "decisions": [decision.to_dict() for decision in decisions],
        "possible_missed_intervals": possible,
    }


def _totals(clips: list[dict]) -> dict:
    technical = {label: 0 for label in DECISION_LABELS}
    for clip in clips:
        for decision in clip["decisions"]:
            technical[decision["technical_classification"]] = (
                technical.get(decision["technical_classification"], 0) + 1
            )
    return {
        "clips": len(clips),
        "frames_processed": sum(clip["frames_processed"] for clip in clips),
        "detections": sum(clip["detections"] for clip in clips),
        "recovery_detections": sum(clip["recovery_detections"] for clip in clips),
        "candidate_bounces": sum(clip["candidate_bounces"] for clip in clips),
        "confirmed_bounces": sum(clip["confirmed_bounces"] for clip in clips),
        "rejected_candidates": sum(clip["rejected_candidates"] for clip in clips),
        "decisions": sum(len(clip["decisions"]) for clip in clips),
        "technical": technical,
        "possible_missed_intervals": sum(
            len(clip["possible_missed_intervals"]) for clip in clips
        ),
    }


def _markdown(report: dict) -> str:
    lines = [
        "# Bounce detection validation",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "## Scope and method",
        "",
        "The real pipeline (`live_cli` -> YOLO -> tracker -> bounce detector -> "
        "decision engine) ran headless on every selected public clip with the "
        "deployment weights and `config/settings.yaml`.  Weak detections are used "
        "only to keep an already-confirmed track alive; they cannot start a track.  "
        "No bounce timestamp or decision is hardcoded.",
        "",
        "The public clips have **no frame-accurate manual bounce ground truth** in "
        "this repository.  The counts below measure system output, not accuracy.  "
        "Rejected apex candidates are listed as *possible* missed intervals for "
        "review; they are not claimed to be real bounces.",
        "",
        "## Totals",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Clips | {report['totals']['clips']} |",
        f"| Frames processed | {report['totals']['frames_processed']} |",
        f"| Ball detections (strong) | {report['totals']['detections']} |",
        f"| Recovery detections (weak) | {report['totals']['recovery_detections']} |",
        f"| Candidate bounces | {report['totals']['candidate_bounces']} |",
        f"| Confirmed bounces | {report['totals']['confirmed_bounces']} |",
        f"| Rejected candidates | {report['totals']['rejected_candidates']} |",
        f"| Landing decisions | {report['totals']['decisions']} |",
        f"| Possible missed intervals | {report['totals']['possible_missed_intervals']} |",
        "",
        "Decisions: "
        + ", ".join(f"{key} {value}" for key, value in report["totals"]["technical"].items()),
        "",
    ]
    for clip in report["clips"]:
        lines += [
            f"## {Path(clip['video']).name}",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Frames processed | {clip['frames_processed']} |",
            f"| Strong detections | {clip['detections']} |",
            f"| Recovery detections | {clip['recovery_detections']} |",
            f"| Tracker recovery matches | {clip['tracker_recovery_matches']} |",
            f"| Candidate bounces | {clip['candidate_bounces']} |",
            f"| Confirmed bounces | {clip['confirmed_bounces']} |",
            f"| Rejected candidates | {clip['rejected_candidates']} |",
            f"| Session | `{clip['session']}` |",
            "",
            "Confirmed bounces:",
            "",
            "| Time | Frame | Track | Conf | Support | Residual px | Bridged gap s | Decision | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
        if not clip["bounces"]:
            lines.append("| - | - | - | - | - | - | - | _none_ | - |")
        for bounce in clip["bounces"]:
            lines.append(
                f"| {bounce['time']} | {bounce['frame_index']} | {bounce['track_id']} | "
                f"{bounce['detection_conf']:.2f} | {bounce['support']} | "
                f"{bounce['fit_residual_px']:.2f} | {bounce.get('bridged_gap_s', 0.0):.2f} | "
                f"{bounce['decision'] or '-'} | {bounce['evidence_status'] or '-'} |"
            )
        lines += ["", "Decisions:", ""]
        if not clip["decisions"]:
            lines.append("_none_")
        for decision in clip["decisions"]:
            lines.append(
                f"- {decision['timestamp']} — **{decision['technical_classification']}** "
                f"(official {decision['official_ruling']}, {decision['evidence_status']}, "
                f"contact {decision['contact_court_ft']} ft, "
                f"uncertainty ±{decision['uncertainty_ft']:.2f} ft)"
            )
        lines += ["", "Rejected candidates / possible missed intervals:", ""]
        if not clip["possible_missed_intervals"]:
            lines.append("_none_")
        for item in clip["possible_missed_intervals"]:
            lines.append(
                f"- {format_timestamp(item['timestamp'])} (frame {item['frame_index']}, "
                f"track {item['track_id']}, reason `{item['reason']}`) — review only"
            )
        lines.append("")
    lines += [
        "## Notes",
        "",
        "- `candidate_bounces` counts local vertical maxima that had a complete "
        "fitting window.",
        "- `confirmed_bounces` are parabola-confirmed contacts; only "
        "`first_contact` events are sent to the decision engine.",
        "- `Bridged gap s` > 0 means the contact time was interpolated across a "
        "detection dropout; the event JSON carries the same note.",
        "- A rejected candidate can be ball-like clutter or a real contact that "
        "lacked enough evidence.  None of them is reported as a decision.",
        "- Re-run on your own footage with known contact times to measure recall "
        "and precision; this report alone is not an accuracy claim.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--clips", nargs="*", default=None, help="clip stems")
    parser.add_argument("--config", type=Path, default=ROOT / "config/settings.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/validation")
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
    sessions = args.output_dir / "sessions" / stamp
    report_clips: list[dict] = []
    for video in videos:
        config = load_config(args.config)
        if args.device:
            config.model.device = args.device
        if args.conf is not None:
            config.model.conf = args.conf
        caller = LiveLineCaller(
            config=config,
            source=str(video),
            calibration=None,
            intrinsics=None,
            output_dir=sessions,
            session_id=f"validation_{video.stem}",
            detector_name="yolo",
            record_path=None,
            headless=True,
        )
        config_path = config.calibration_path("camera1")
        if config_path is not None and config_path.exists():
            from pickleball_ai.live_cli import _load_calibration

            caller.calibration = _load_calibration(config_path)
            caller.pipeline.calibration = caller.calibration
        print(f"\n[validate] {video.name}")
        code = caller.run()
        if code != 0:
            print(f"[error] {video.name} failed with code {code}")
            return code
        report_clips.append(_summarize_clip(video, caller))

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": str(args.config.relative_to(ROOT)),
        "model": str(load_config(args.config).model_path.relative_to(ROOT)),
        "scope": "public clips; system output only, no manual bounce ground truth",
        "clips": report_clips,
        "totals": _totals(report_clips),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "bounce_validation_report.json"
    md_path = args.output_dir / "bounce_validation_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_markdown(report), encoding="utf-8")
    print(f"\n[validate] report={json_path}")
    print(f"[validate] markdown={md_path}")
    totals = report["totals"]
    print(
        f"[validate] frames={totals['frames_processed']} "
        f"candidates={totals['candidate_bounces']} "
        f"confirmed={totals['confirmed_bounces']} "
        f"rejected={totals['rejected_candidates']} "
        f"decisions={totals['decisions']} "
        f"possible_missed={totals['possible_missed_intervals']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

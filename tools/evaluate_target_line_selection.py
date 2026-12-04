"""Evaluate automatic single-line target selection on synthetic scenes.

No physical cameras are needed.  Each scene renders two paired views of the
same 20 x 44 ft court with a known *intended* line, runs the production
selection (``select_joint_target_lines``) on the two frames and compares the
result with the ground-truth label.  The label is used only for scoring and for
placing the synthetic camera rig aimed at that line; it is never passed to the
detection or selection code.

The camera pose is known exactly (it defines the rendered view), so the
calibration supplied to selection is the synthetic equivalent of a perfectly
calibrated rig.  These numbers are synthetic-selection numbers, not claims
about real USB cameras.

Example:
    python tools/evaluate_target_line_selection.py --out output/target_line_eval
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import synth_court_video  # noqa: E402
from synth_court_video import SceneEffects  # noqa: E402

from pickleball_ai.automation.line_detection import (  # noqa: E402
    draw_line_diagnostics,
    select_joint_target_lines,
)
from pickleball_ai.calibration.court_calibration import CourtCalibration  # noqa: E402
from pickleball_ai.geometry.court_geometry import CourtSpec  # noqa: E402

WIDTH, HEIGHT, FOV = 960, 540, 50.0
BALL_RADIUS_FT = 0.2
UNCERTAIN = "TARGET_LINE_UNCERTAIN"

TARGET_ORDER = ("baseline y=0", "baseline y=max", "sideline x=0", "sideline x=max")
STANDARD_CONDITIONS = (
    "clean",
    "shadow",
    "occluded",
    "broken_paint",
    "faded",
    "low_light",
    "distractors",
    "perspective",
)


@dataclass(frozen=True)
class Rig:
    eyes: tuple[tuple[float, float, float], tuple[float, float, float]]
    aims: tuple[tuple[float, float, float], tuple[float, float, float]]


RIGS = {
    "baseline y=0": Rig(((5.0, -11.0, 7.0), (15.0, -11.0, 7.0)), ((10.0, 0.5, 0.7), (10.0, 0.5, 0.7))),
    "baseline y=max": Rig(((5.0, 55.0, 7.0), (15.0, 55.0, 7.0)), ((10.0, 43.5, 0.7), (10.0, 43.5, 0.7))),
    "sideline x=0": Rig(((-11.0, 5.0, 7.0), (-11.0, 15.0, 7.0)), ((0.5, 10.0, 0.7), (0.5, 10.0, 0.7))),
    "sideline x=max": Rig(((31.0, 5.0, 7.0), (31.0, 15.0, 7.0)), ((19.5, 10.0, 0.7), (19.5, 10.0, 0.7))),
}

PERSPECTIVE_RIGS = {
    "baseline y=0": Rig(((0.0, -16.0, 9.0), (20.0, -16.0, 9.0)), ((10.0, 1.0, 0.8), (10.0, 1.0, 0.8))),
    "baseline y=max": Rig(((0.0, 60.0, 9.0), (20.0, 60.0, 9.0)), ((10.0, 43.0, 0.8), (10.0, 43.0, 0.8))),
    "sideline x=0": Rig(((-16.0, 0.0, 9.0), (-16.0, 20.0, 9.0)), ((1.0, 10.0, 0.8), (1.0, 10.0, 0.8))),
    "sideline x=max": Rig(((36.0, 0.0, 9.0), (36.0, 20.0, 9.0)), ((19.0, 10.0, 0.8), (19.0, 10.0, 0.8))),
}

SHADOWS = (
    ((-6.0, -6.0), (8.0, -6.0), (6.0, 12.0), (-6.0, 10.0)),
    ((4.0, 6.0), (24.0, 6.0), (24.0, 10.0), (4.0, 12.0)),
    ((14.0, -8.0), (22.0, -8.0), (26.0, 6.0), (16.0, 4.0)),
)

DISTRACTORS = (
    (((11.5, 4.0), (12.5, 4.0), (12.5, 5.5), (11.5, 5.5)), (242, 242, 242)),
    (((3.0, 7.0), (5.0, 7.0), (5.0, 8.0), (3.0, 8.0)), (238, 238, 238)),
    (((-3.0, 18.0), (-1.0, 18.0), (-1.0, 19.5), (-3.0, 19.5)), (245, 245, 245)),
)


def _target_occluder(target: str) -> tuple[tuple[float, float], ...]:
    if target == "baseline y=0":
        return ((8.5, -1.6), (11.5, -1.6), (11.5, 1.6), (8.5, 1.6))
    if target == "baseline y=max":
        return ((8.5, 42.4), (11.5, 42.4), (11.5, 45.6), (8.5, 45.6))
    if target == "sideline x=0":
        return ((-1.6, 8.5), (1.6, 8.5), (1.6, 11.5), (-1.6, 11.5))
    return ((18.4, 8.5), (21.6, 8.5), (21.6, 11.5), (18.4, 11.5))


def _target_gaps(target: str) -> tuple[tuple[tuple[float, float], tuple[float, float], float], ...]:
    if target.startswith("baseline"):
        y = 0.0 if target == "baseline y=0" else 44.0
        return (((6.0, y), (8.0, y), 0.45), ((12.5, y), (14.0, y), 0.45))
    x = 0.0 if target == "sideline x=0" else 20.0
    return (((x, 6.0), (x, 8.0), 0.45), ((x, 26.0), (x, 28.5), 0.45))


def _full_target_gap(target: str) -> tuple[tuple[float, float], tuple[float, float], float]:
    if target.startswith("baseline"):
        y = 0.0 if target == "baseline y=0" else 44.0
        return ((0.0, y), (20.0, y), 0.6)
    x = 0.0 if target == "sideline x=0" else 20.0
    return ((x, 0.0), (x, 44.0), 0.6)


def effects_for(target: str, condition: str) -> SceneEffects:
    if condition == "shadow":
        return SceneEffects(shadows=SHADOWS)
    if condition == "occluded":
        return SceneEffects(occluders=((_target_occluder(target), (35, 35, 40)),))
    if condition == "broken_paint":
        return SceneEffects(gaps=_target_gaps(target))
    if condition == "faded":
        return SceneEffects(line_value=190)
    if condition == "low_light":
        return SceneEffects(gain=0.60)
    if condition == "distractors":
        return SceneEffects(distractors=DISTRACTORS)
    return SceneEffects()


@dataclass(frozen=True)
class Scene:
    target: str
    condition: str
    rig: Rig
    effects: SceneEffects
    expected: str  # target name, or TARGET_LINE_UNCERTAIN for absent paint

    @property
    def slug(self) -> str:
        return f"{self.target.replace(' ', '_').replace('=', '')}__{self.condition}"


def build_scenes(
    targets: Optional[Sequence[str]] = None,
    conditions: Optional[Sequence[str]] = None,
) -> list[Scene]:
    chosen_targets = list(targets) if targets else list(TARGET_ORDER)
    chosen_conditions = list(conditions) if conditions else list(STANDARD_CONDITIONS)
    scenes: list[Scene] = []
    for target in chosen_targets:
        for condition in [c for c in chosen_conditions if c != "target_absent"]:
            rig = PERSPECTIVE_RIGS[target] if condition == "perspective" else RIGS[target]
            scenes.append(Scene(target, condition, rig, effects_for(target, condition), expected=target))
    # An erased target line must never be silently replaced by another line.
    want_absent = conditions is None or "target_absent" in chosen_conditions
    absent_targets = [t for t in chosen_targets if t in ("baseline y=0", "sideline x=0")]
    for target in (absent_targets if want_absent else []):
        scenes.append(
            Scene(
                target,
                "target_absent",
                RIGS[target],
                SceneEffects(gaps=(_full_target_gap(target),)),
                expected=UNCERTAIN,
            )
        )
    return scenes


def _make_cameras(scene: Scene) -> list[synth_court_video.VirtualCamera]:
    cameras = []
    for index in range(2):
        cameras.append(
            synth_court_video.make_camera(
                f"camera{index + 1}",
                scene.rig.eyes[index],
                scene.rig.aims[index],
                WIDTH,
                HEIGHT,
                FOV,
            )
        )
    return cameras


def _calibration(camera: synth_court_video.VirtualCamera) -> CourtCalibration:
    return CourtCalibration.from_pose(
        camera.intrinsics,
        camera.rotation,
        camera.translation,
        court=CourtSpec(),
        name=camera.name,
        ball_radius_ft=BALL_RADIUS_FT,
    )


def _rate(numerator: int, denominator: int) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _summarize(rows: Sequence[dict]) -> dict:
    count = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    false = sum(1 for row in rows if row["false_selection"])
    uncertain = sum(1 for row in rows if row["status"] == UNCERTAIN)
    missed = sum(1 for row in rows if not (row["target_viable_a"] and row["target_viable_b"]))
    confidence = [row["score"] for row in rows if row["score"] is not None]
    return {
        "scenes": count,
        "correct": correct,
        "selection_accuracy": round(_rate(correct, count), 3),
        "false_selection_rate": round(_rate(false, count), 3),
        "uncertain_rate": round(_rate(uncertain, count), 3),
        "missed_detection_rate": round(_rate(missed, count), 3),
        "mean_selection_score": round(float(np.mean(confidence)), 3) if confidence else None,
    }


def evaluate_scene(scene: Scene, diagnostics_dir: Optional[Path] = None) -> dict:
    court = CourtSpec()
    cameras = _make_cameras(scene)
    calibrations = [_calibration(camera) for camera in cameras]
    frames = [
        synth_court_video.render_scene(camera, court, WIDTH, HEIGHT, scene.effects)
        for camera in cameras
    ]
    selection = select_joint_target_lines(
        calibrations[0], [frames[0]], calibrations[1], [frames[1]], court
    )
    selected_a = selection.target_a.name if selection.target_a is not None else None
    selected_b = selection.target_b.name if selection.target_b is not None else None
    score = selection.score_a if np.isfinite(selection.score_a) else None
    target_viable_a = any(
        line.name == scene.target and line.viable for line in selection.candidates_a
    )
    target_viable_b = any(
        line.name == scene.target and line.viable for line in selection.candidates_b
    )
    if scene.expected == UNCERTAIN:
        correct = not selection.ok
        false_selection = selection.ok
    else:
        correct = bool(
            selection.ok
            and selected_a == scene.expected
            and selected_b == scene.expected
        )
        false_selection = bool(selection.ok and not correct)

    images: dict[str, str] = {}
    if diagnostics_dir is not None:
        scene_dir = Path(diagnostics_dir) / scene.slug
        scene_dir.mkdir(parents=True, exist_ok=True)
        for index, (cid, frame) in enumerate(zip(("camera1", "camera2"), frames)):
            cv2.imwrite(str(scene_dir / f"{cid}_frame.png"), frame)
            observed = selection.observed_a if index == 0 else selection.observed_b
            target = selection.target_a if index == 0 else selection.target_b
            title = f"{scene.target} / {scene.condition} / {selection.status}"
            annotated = draw_line_diagnostics(frame, observed, target, title)
            path = scene_dir / f"{cid}_diagnostics.png"
            cv2.imwrite(str(path), annotated)
            images[f"{cid}_diagnostics"] = str(path.relative_to(Path(diagnostics_dir).parent))

    row = {
        "target": scene.target,
        "condition": scene.condition,
        "expected": scene.expected,
        "status": selection.status,
        "ok": selection.ok,
        "correct": correct,
        "false_selection": false_selection,
        "selected_a": selected_a,
        "selected_b": selected_b,
        "symmetry": selection.symmetry,
        "reason": selection.reason,
        "score": None if score is None else round(float(score), 3),
        "target_viable_a": target_viable_a,
        "target_viable_b": target_viable_b,
        "paint_offset_px": [
            None if not np.isfinite(selection.paint_offset_a_px) else round(selection.paint_offset_a_px, 2),
            None if not np.isfinite(selection.paint_offset_b_px) else round(selection.paint_offset_b_px, 2),
        ],
        "detail": {
            "camera1": [
                {
                    "line": line.name or "unmatched",
                    "quality": round(line.quality, 3),
                    "coverage": round(line.coverage, 3),
                    "viable": line.viable,
                    "reason": line.rejection,
                }
                for line in selection.observed_a
            ],
            "camera2": [
                {
                    "line": line.name or "unmatched",
                    "quality": round(line.quality, 3),
                    "coverage": round(line.coverage, 3),
                    "viable": line.viable,
                    "reason": line.rejection,
                }
                for line in selection.observed_b
            ],
        },
        "images": images,
    }
    return row


def run_suite(
    out_dir: Path,
    targets: Optional[Sequence[str]] = None,
    conditions: Optional[Sequence[str]] = None,
    write_images: bool = True,
    quiet: bool = False,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir = out_dir / "diagnostics" if write_images else None
    scenes = build_scenes(targets, conditions)
    rows = []
    for scene in scenes:
        row = evaluate_scene(scene, diagnostics_dir)
        rows.append(row)
        if not quiet:
            print(
                f"[{scene.slug:<42}] expected={row['expected']:<18} "
                f"status={row['status']:<22} selected={row['selected_a']}/{row['selected_b']}"
            )
    normal = [row for row in rows if row["expected"] != UNCERTAIN]
    absent = [row for row in rows if row["expected"] == UNCERTAIN]
    by_condition = {
        condition: _summarize([row for row in normal if row["condition"] == condition])
        for condition in sorted({row["condition"] for row in normal})
    }
    by_target = {
        target: _summarize([row for row in normal if row["target"] == target])
        for target in sorted({row["target"] for row in normal})
    }
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "synthetic": True,
        "note": (
            "Ground-truth target labels score the result and place the synthetic "
            "camera rig; they are never passed to detection or selection. Camera "
            "pose is the exact rendering pose, i.e. an ideal calibration. These "
            "are synthetic selection numbers, not physical-camera accuracy."
        ),
        "overall": _summarize(normal),
        "by_condition": by_condition,
        "by_target": by_target,
        "absent_target_scenes": {
            **_summarize(absent),
            "correct_uncertain": sum(1 for row in absent if row["correct"]),
            "false_selections": sum(1 for row in absent if row["false_selection"]),
        },
        "scenes": rows,
    }
    (out_dir / "target_line_selection_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if not quiet:
        print("\nOverall target-line selection")
        for key, value in report["overall"].items():
            print(f"  {key}: {value}")
        print("Absent-paint scenes")
        for key, value in report["absent_target_scenes"].items():
            print(f"  {key}: {value}")
        print(f"\nReport: {out_dir / 'target_line_selection_report.json'}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "output" / "target_line_eval"))
    parser.add_argument(
        "--targets",
        default="",
        help="comma-separated subset of: " + ", ".join(TARGET_ORDER),
    )
    parser.add_argument(
        "--conditions",
        default="",
        help="comma-separated subset of: " + ", ".join(STANDARD_CONDITIONS + ("target_absent",)),
    )
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    targets = [item.strip() for item in args.targets.split(",") if item.strip()] or None
    conditions = [item.strip() for item in args.conditions.split(",") if item.strip()] or None
    if targets:
        unknown = [item for item in targets if item not in RIGS]
        if unknown:
            parser.error(f"unknown target(s): {unknown}")
    run_suite(
        Path(args.out),
        targets=targets,
        conditions=conditions,
        write_images=not args.no_images,
        quiet=bool(args.quiet),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

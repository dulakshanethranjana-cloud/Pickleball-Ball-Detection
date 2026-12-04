"""Gate and package a court-line checkpoint as a separate integration candidate.

This tool never edits ``config/settings.yaml``, never replaces the ball detector,
and never enables the model in production.  It copies the training checkpoint
into an experiment directory, evaluates the evidence you pass in, and only then
creates a candidate package with checksums and dataset/licence provenance.

Example
-------
    python tools/promote_court_line_model.py \
        --checkpoint runs/segment/court_lines/weights/best.pt \
        --eval-report output/court_lines_eval/model_eval_report.json \
        --geometry-report output/court_lines_geometry_benchmark/geometry_benchmark.json \
        --dataset-manifest data/court_lines/raw/dataset_manifest.json \
        --config config/court_lines_training.yaml \
        --name yolo11m_seg_v1
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from court_line_sources import read_json, sha256_file, slug, write_json  # noqa: E402

REQUIRED_SOURCE_CLASSES = ("baseline", "sideline", "kitchen_line", "centerline")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _number(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def metrics_from_eval(report: dict) -> dict:
    metrics = report.get("metrics") or {}
    results = metrics.get("results_dict") or {}
    per_class = metrics.get("per_class") or {}

    def pick(include: tuple[str, ...], exclude: tuple[str, ...] = ()) -> Optional[float]:
        for key, value in results.items():
            lowered = str(key).lower()
            if all(term in lowered for term in include) and not any(
                term in lowered for term in exclude
            ):
                number = _number(value)
                if number is not None:
                    return number
        return None

    return {
        "mask_map50": pick(("map50(m)",), exclude=("95",)),
        "mask_map50_95": pick(("map50-95(m)",)),
        "mask_precision": pick(("precision(m)",)),
        "mask_recall": pick(("recall(m)",)),
        "box_map50": pick(("map50(b)",), exclude=("95",)),
        "box_map50_95": pick(("map50-95(b)",)),
        "per_class": per_class,
        "results_dict": results,
    }


def geometry_from_report(report: dict) -> dict:
    summary = report.get("summary") or {}
    return summary


def gate_results(
    *,
    eval_metrics: dict,
    geometry: dict,
    min_map50: float,
    min_map50_95: float,
    min_class_recall: float,
    min_reliability: float,
    max_corner_fraction: float,
    max_kitchen_error_ft: float,
    max_failure_rate: float,
) -> tuple[list[dict], bool]:
    gates: list[dict] = []

    def add(name: str, actual: Any, threshold: float, passed: bool, note: str = "") -> None:
        gates.append(
            {
                "gate": name,
                "actual": actual,
                "threshold": threshold,
                "passed": bool(passed),
                "note": note,
            }
        )

    map50 = eval_metrics.get("mask_map50")
    add("mask mAP50", map50, min_map50, map50 is not None and map50 >= min_map50)
    map50_95 = eval_metrics.get("mask_map50_95")
    add(
        "mask mAP50-95",
        map50_95,
        min_map50_95,
        map50_95 is not None and map50_95 >= min_map50_95,
    )
    per_class = eval_metrics.get("per_class") or {}
    for name in REQUIRED_SOURCE_CLASSES:
        recall = _number((per_class.get(name) or {}).get("r"))
        add(
            f"recall {name}",
            recall,
            min_class_recall,
            recall is not None and recall >= min_class_recall,
            "required source class",
        )
    other_recall = _number((per_class.get("other_court_line") or {}).get("r"))
    if other_recall is not None:
        add(
            "recall other_court_line (advisory)",
            other_recall,
            min_class_recall * 0.5,
            other_recall >= min_class_recall * 0.5,
            "advisory only; class 4 is rare and must still be reviewed",
        )
    reliability = _number(geometry.get("segmentation_reliability"))
    add(
        "geometry reliability",
        reliability,
        min_reliability,
        reliability is not None and reliability >= min_reliability,
    )
    corner = _number(geometry.get("corner_error_fraction_mean"))
    add(
        "corner error fraction",
        corner,
        max_corner_fraction,
        corner is not None and corner <= max_corner_fraction,
    )
    kitchen = _number(geometry.get("kitchen_error_ft_median"))
    add(
        "kitchen error ft",
        kitchen,
        max_kitchen_error_ft,
        kitchen is not None and kitchen <= max_kitchen_error_ft,
    )
    failure = _number(geometry.get("segmentation_failure_rate"))
    add(
        "geometry failure rate",
        failure,
        max_failure_rate,
        failure is not None and failure <= max_failure_rate,
    )
    return gates, all(gate["passed"] for gate in gates if "advisory" not in gate["gate"])


def _git_commit() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip() or None if result.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval-report", required=True)
    parser.add_argument("--geometry-report", required=True)
    parser.add_argument("--dataset-manifest", default="")
    parser.add_argument("--config", default="config/court_lines_training.yaml")
    parser.add_argument("--name", default="")
    parser.add_argument("--out-root", default="models/experiments/court_lines")
    parser.add_argument("--min-map50", type=float, default=0.60)
    parser.add_argument("--min-map50-95", type=float, default=0.30)
    parser.add_argument("--min-class-recall", type=float, default=0.40)
    parser.add_argument("--min-reliability", type=float, default=0.80)
    parser.add_argument("--max-corner-fraction", type=float, default=0.03)
    parser.add_argument("--max-kitchen-error-ft", type=float, default=1.0)
    parser.add_argument("--max-failure-rate", type=float, default=0.10)
    parser.add_argument("--force", action="store_true", help="overwrite this experiment folder only")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    checkpoint = Path(args.checkpoint)
    eval_report_path = Path(args.eval_report)
    geometry_report_path = Path(args.geometry_report)
    for label, path in (
        ("checkpoint", checkpoint),
        ("eval report", eval_report_path),
        ("geometry report", geometry_report_path),
    ):
        if not path.exists():
            print(f"{label} not found: {path}", file=sys.stderr)
            return 2
    eval_report = read_json(eval_report_path) or {}
    geometry_report = read_json(geometry_report_path) or {}
    if not eval_report.get("metrics"):
        print("evaluation report has no successful metrics; refusing promotion", file=sys.stderr)
        return 2
    if not geometry_report.get("summary"):
        print("geometry report has no summary; refusing promotion", file=sys.stderr)
        return 2

    name = args.name or f"court_lines_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    experiment_dir = Path(args.out_root) / slug(name)
    final_dir = experiment_dir / "candidate"
    if experiment_dir.exists() and any(experiment_dir.iterdir()) and not args.force:
        print(f"experiment directory already exists: {experiment_dir} (use --force)", file=sys.stderr)
        return 2
    experiment_dir.mkdir(parents=True, exist_ok=True)
    original_dir = experiment_dir / "original"
    original_dir.mkdir(parents=True, exist_ok=True)
    original_copy = original_dir / checkpoint.name
    if not original_copy.exists():
        shutil.copy2(checkpoint, original_copy)

    eval_metrics = metrics_from_eval(eval_report)
    geometry = geometry_from_report(geometry_report)
    gates, passed = gate_results(
        eval_metrics=eval_metrics,
        geometry=geometry,
        min_map50=args.min_map50,
        min_map50_95=args.min_map50_95,
        min_class_recall=args.min_class_recall,
        min_reliability=args.min_reliability,
        max_corner_fraction=args.max_corner_fraction,
        max_kitchen_error_ft=args.max_kitchen_error_ft,
        max_failure_rate=args.max_failure_rate,
    )

    manifest_path = Path(args.dataset_manifest) if args.dataset_manifest else None
    manifest = read_json(manifest_path) if manifest_path else {}
    entries = (manifest or {}).get("images", []) if isinstance(manifest, dict) else []
    licenses: dict[str, int] = {}
    for entry in entries:
        license_value = str(entry.get("license") or "unknown")
        licenses[license_value] = licenses.get(license_value, 0) + 1

    config_path = Path(args.config)
    provenance = {
        "created_at": _now(),
        "name": name,
        "kind": "court-line-segmentation integration candidate",
        "production_enabled": False,
        "requires_separate_approval": True,
        "source_checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "original_checkpoint_copy": str(original_copy.resolve()),
        "original_checkpoint_sha256": sha256_file(original_copy),
        "git_commit": _git_commit(),
        "config": {
            "path": str(config_path.resolve()) if config_path.exists() else None,
            "sha256": sha256_file(config_path) if config_path.exists() else None,
        },
        "dataset": {
            "manifest_path": str(manifest_path.resolve()) if manifest_path else None,
            "manifest_sha256": sha256_file(manifest_path) if manifest_path else None,
            "images": len(entries),
            "licenses": licenses,
            "unknown_license_images": licenses.get("unknown", 0) + licenses.get("", 0),
            "court_ids": sorted(
                {
                    str(entry.get("court_id"))
                    for entry in entries
                    if str(entry.get("court_id") or "").strip()
                }
            ),
        },
        "evaluation": {
            "report_path": str(eval_report_path.resolve()),
            "report_sha256": sha256_file(eval_report_path),
            "model_sha256_in_report": eval_report.get("model_sha256"),
            "metrics": eval_metrics,
            "thin_lines": eval_report.get("thin_lines"),
            "inference": eval_report.get("inference"),
            "failed_predictions": (eval_report.get("predictions") or {}).get("failed_count"),
        },
        "geometry": {
            "report_path": str(geometry_report_path.resolve()),
            "report_sha256": sha256_file(geometry_report_path),
            "summary": geometry,
        },
        "gates": gates,
        "gates_passed": passed,
        "notes": [
            "This package does not change config/settings.yaml.",
            "The ball detector and existing weights are untouched.",
            "Do not enable segmentation in production without a separate approval.",
            "Class 4 (other_court_line) must still be reviewed; it is not required for primary gates.",
        ],
    }

    if passed:
        final_dir.mkdir(parents=True, exist_ok=True)
        candidate = final_dir / "court_lines_best.pt"
        if candidate.exists() and not args.force:
            print(f"candidate already exists: {candidate}", file=sys.stderr)
            return 2
        shutil.copy2(checkpoint, candidate)
        provenance["candidate_checkpoint"] = str(candidate.resolve())
        provenance["candidate_sha256"] = sha256_file(candidate)
        provenance["candidate_status"] = "created"
        if config_path.exists():
            shutil.copy2(config_path, final_dir / "training_config.yaml")
        write_json(final_dir / "provenance.json", provenance)
        write_promotion_markdown(final_dir / "PROMOTION.md", provenance)
        write_json(final_dir / "promotion_gates.json", gates)
    else:
        provenance["candidate_status"] = "not_created_gates_failed"
        write_json(experiment_dir / "provenance_rejected.json", provenance)
        write_json(experiment_dir / "promotion_gates.json", gates)

    ledger_dir = Path(args.out_root)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    with (ledger_dir / "promotions.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "at": provenance["created_at"],
                    "name": name,
                    "checkpoint_sha256": provenance["checkpoint_sha256"],
                    "gates_passed": passed,
                    "candidate": provenance.get("candidate_checkpoint"),
                }
            )
            + "\n"
        )

    if args.json:
        print(json.dumps(provenance, indent=2))
    else:
        print(f"gates: {'PASS' if passed else 'FAIL'}")
        for gate in gates:
            print(
                f"  {'PASS' if gate['passed'] else 'FAIL'} {gate['gate']}: "
                f"{gate['actual']} (threshold {gate['threshold']})"
            )
        print(f"experiment: {experiment_dir}")
        if passed:
            print(f"candidate:  {final_dir / 'court_lines_best.pt'}")
        print("production was NOT enabled; separate approval is required.")
    return 0 if passed else 1


def write_promotion_markdown(path: Path, provenance: dict) -> None:
    lines = [
        "# Court-line model candidate provenance",
        "",
        f"Created: {provenance['created_at']}",
        f"Name: `{provenance['name']}`",
        "",
        "## Status",
        "",
        "* Integration candidate created: **yes**",
        "* Production enabled: **no**",
        "* Separate approval required: **yes**",
        "* Existing ball detector changed: **no**",
        "* `config/settings.yaml` changed: **no**",
        "",
        "## Checksums",
        "",
        f"* Checkpoint: `{provenance['checkpoint_sha256']}`",
        f"* Candidate: `{provenance.get('candidate_sha256')}`",
        f"* Evaluation report: `{provenance['evaluation']['report_sha256']}`",
        f"* Geometry report: `{provenance['geometry']['report_sha256']}`",
        f"* Dataset manifest: `{provenance['dataset']['manifest_sha256']}`",
        f"* Config: `{provenance['config']['sha256']}`",
        "",
        "## Dataset",
        "",
        f"* Images: {provenance['dataset']['images']}",
        f"* Court ids: {provenance['dataset']['court_ids']}",
        f"* Licences: {provenance['dataset']['licenses']}",
        f"* Unknown-licence images: {provenance['dataset']['unknown_license_images']}",
        "",
        "## Gates",
        "",
        "| gate | actual | threshold | result |",
        "|------|--------|-----------|--------|",
    ]
    for gate in provenance["gates"]:
        lines.append(
            f"| {gate['gate']} | {gate['actual']} | {gate['threshold']} | "
            f"{'PASS' if gate['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Enabling (not done automatically)",
            "",
            "1. Obtain explicit approval for the integration stage.",
            "2. Point only the court-line segmentation setting at this candidate",
            "   in a separate change; do not touch ball detection or IN/OUT logic.",
            "3. Keep the classical fallback available.",
            "4. Record the approval and rollback checkpoint.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

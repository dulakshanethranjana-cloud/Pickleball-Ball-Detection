"""Combine the four benchmark reports into one machine-readable summary."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
WEIGHTS = HERE / "weights"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> int:
    classical = load("classical_benchmark.json")
    pickleball = load("pickleball_yolopose_benchmark.json")
    tennis = load("tennis_baselines_benchmark.json")
    transfer = load("tennis_transfer_analysis.json")
    evidence = load("line_evidence.json")

    pb_evidence = {r["image"] for r in evidence["pickleball_yolopose"]
                   if r["hit_fraction"] >= 0.45 and (r["median_contrast"] or 0) >= 10}
    rn_evidence = {r["image"] for r in evidence["tennis_transfer"]
                   if r["model"] == "tennis_resnet50" and r["mode"] == "full14"
                   and r["hit_fraction"] >= 0.45 and (r["median_contrast"] or 0) >= 10}
    rn_strict = {
        r["image"] for r in tennis["records"]
        if r.get("ok") and r["models"]["tennis_resnet50"].get("reliable")
    }
    rn_geometry_only = set(
        transfer["summary"]["tennis_resnet50"]["full14"]["reliable_images"]
    )
    pb_strict = {r["image"] for r in pickleball["records"] if r.get("reliable")}
    bt_strict = {
        r["image"] for r in tennis["records"]
        if r.get("ok") and r["models"]["tennis_court_detector"].get("reliable")
    }

    weights = {
        p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(WEIGHTS.glob("*")) if p.is_file()
    }

    summary = {
        "report": "court model survey comparison",
        "images": 57,
        "device": "cpu",
        "weights": weights,
        "models": {
            "classical_opencv": {
                "detected": classical["summary"]["success"],
                "total": classical["summary"]["total"],
                "detection_rate": classical["summary"]["success_rate"],
                "by_method": classical["by_method"],
                "latency_ms": classical["timing"],
                "strict_reliable": classical["summary"]["success"],
                "line_evidence_supported": None,
                "intersection_geometry_and_line_evidence": None,
                "note": "classical baseline; no neural weights",
            },
            "pickleball_yolov8pose": {
                "detected_any_conf": pickleball["summary"]["detected_any_conf"],
                "detected_conf_ge_0_25": pickleball["summary"]["detected_conf_ge_threshold"],
                "geometry_computed": pickleball["summary"]["geometry_computed"],
                "strict_reliable": len(pb_strict),
                "strict_reliable_images": sorted(pb_strict),
                "line_evidence_supported": len(pb_evidence),
                "line_evidence_images": sorted(pb_evidence),
                "intersection_geometry_and_line_evidence": len(pb_strict & pb_evidence),
                "latency_ms": pickleball["timing"],
                "reasons": pickleball["summary"]["reasons"],
            },
            "tennis_court_detector": {
                "geometry_computed": tennis["summary"]["tennis_court_detector"]["homography_computed"],
                "strict_reliable": len(bt_strict),
                "strict_reliable_images": sorted(bt_strict),
                "line_evidence_supported": None,
                "intersection_geometry_and_line_evidence": 0,
                "latency_ms": tennis["summary"]["tennis_court_detector"]["timing"],
                "note": "refuses on pickleball images; no upstream LICENSE; research-only",
            },
            "tennis_resnet50": {
                "geometry_computed": tennis["summary"]["tennis_resnet50"]["homography_computed"],
                "strict_reliable": len(rn_strict),
                "strict_reliable_images": sorted(rn_strict),
                "geometry_only_reliable": len(rn_geometry_only),
                "geometry_only_reliable_images": sorted(rn_geometry_only),
                "line_evidence_supported": len(rn_evidence),
                "line_evidence_images": sorted(rn_evidence),
                "intersection_strict_and_line_evidence": len(rn_strict & rn_evidence),
                "intersection_geometry_only_and_line_evidence": len(
                    rn_geometry_only & rn_evidence
                ),
                "latency_ms": tennis["summary"]["tennis_resnet50"]["timing"],
                "note": (
                    "no confidence head; upstream LICENSE missing; research-only. "
                    "geometry_only is a looser gate that drops the tennis-grid "
                    "reprojection check."
                ),
            },
        },
        "intersection_all_checks": {
            "pickleball_yolov8pose_strict_and_line": len(pb_strict & pb_evidence),
            "tennis_resnet50_strict_and_line": len(rn_strict & rn_evidence),
            "tennis_resnet50_geometry_only_and_line": len(
                rn_geometry_only & rn_evidence
            ),
            "tennis_court_detector_strict_and_line": 0,
        },
        "decision": {
            "promote": False,
            "reason": (
                "No neural model passes both an independent geometry gate and an "
                "independent bright-ridge line-evidence check. The local labelled "
                "set is far below the 300-image training gate. Production remains "
                "on the classical fallback."
            ),
        },
    }
    out = RESULTS / "comparison_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(summary["models"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

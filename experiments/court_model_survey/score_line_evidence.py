"""Apply the local bright-ridge metric to every stored projected court."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from common import read_image  # noqa: E402
from line_evidence import line_evidence  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path,
                        default=REPO / "data" / "court_lines" / "raw" / "images")
    parser.add_argument("--pickleball", type=Path,
                        default=HERE / "results" / "pickleball_yolopose_benchmark.json")
    parser.add_argument("--tennis-transfer", type=Path,
                        default=HERE / "results" / "tennis_transfer_analysis.json")
    parser.add_argument("--out", type=Path,
                        default=HERE / "results" / "line_evidence.json")
    args = parser.parse_args()

    images: dict[str, np.ndarray] = {}

    def image_for(name: str) -> np.ndarray | None:
        if name not in images:
            img = read_image(args.images / name)
            if img is None:
                return None
            images[name] = img
        return images[name]

    out: dict = {"settings": {"hit_fraction_threshold": 0.45,
                              "median_contrast_threshold": 10.0},
                 "pickleball_yolopose": [], "tennis_transfer": []}

    pb = json.loads(args.pickleball.read_text(encoding="utf-8"))
    for rec in pb["records"]:
        geom = rec.get("geometry")
        if not geom:
            continue
        img = image_for(rec["image"])
        if img is None:
            continue
        ev = line_evidence(img, geom["projected_segments"])
        out["pickleball_yolopose"].append(
            {
                "image": rec["image"],
                "box_conf": rec.get("selected_box_conf"),
                "valid_keypoints": rec.get("valid_keypoints"),
                "geometry_reliable": rec.get("reliable"),
                **ev,
            }
        )

    tt = json.loads(args.tennis_transfer.read_text(encoding="utf-8"))
    for rec in tt["records"]:
        img = image_for(rec["image"])
        if img is None:
            continue
        for model, data in rec["models"].items():
            for mode, mode_data in data.get("modes", {}).items():
                ev = line_evidence(img, mode_data["projected_segments"])
                out["tennis_transfer"].append(
                    {
                        "image": rec["image"],
                        "model": model,
                        "mode": mode,
                        "valid_keypoints": data.get("valid_keypoints"),
                        "geometry_only_reliable": mode_data.get("reliable_geometry_only"),
                        **ev,
                    }
                )

    def summarize(rows: list[dict], label: str) -> dict:
        supported = [
            r for r in rows
            if r.get("median_contrast") is not None
            and r["hit_fraction"] >= 0.45
            and r["median_contrast"] >= 10.0
        ]
        return {
            "label": label,
            "evaluated": len(rows),
            "supported": len(supported),
            "supported_images": [r["image"] for r in supported],
            "median_hit_fraction": (
                round(float(np.median([r["hit_fraction"] for r in rows])), 4)
                if rows else None
            ),
            "median_median_contrast": (
                round(float(np.median([r["median_contrast"] for r in rows
                                       if r["median_contrast"] is not None])), 2)
                if any(r["median_contrast"] is not None for r in rows) else None
            ),
        }

    out["summary"] = {
        "pickleball_yolopose": summarize(out["pickleball_yolopose"], "pickleball YOLOv8-pose"),
        "tennis_resnet50_full14": summarize(
            [r for r in out["tennis_transfer"]
             if r["model"] == "tennis_resnet50" and r["mode"] == "full14"],
            "tennis ResNet50 full14",
        ),
        "tennis_resnet50_corners4": summarize(
            [r for r in out["tennis_transfer"]
             if r["model"] == "tennis_resnet50" and r["mode"] == "corners4"],
            "tennis ResNet50 corners4",
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")
    print(json.dumps(out["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

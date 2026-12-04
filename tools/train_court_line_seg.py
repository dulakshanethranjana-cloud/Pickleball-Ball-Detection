"""Fine-tune a YOLOv8/YOLO11 segmentation model on the 5 court-line classes.

Thin, reproducible wrapper around ultralytics with explicit device reporting.
The resulting checkpoint is *experimental* until evaluated on real ground
truth; it is never copied over a deployment weight automatically.

Example:
    PYTHONPATH=src python tools/train_court_line_seg.py \
        --data data/court_lines/seg_20261203/data.yaml --epochs 12 --imgsz 384
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.detection.ball_detector import resolve_device  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data/court_lines/seg_20261203/data.yaml")
    parser.add_argument("--weights", default="yolov8n-seg.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=384)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--project", type=Path, default=ROOT / "experiments/court_seg_runs")
    parser.add_argument("--name", default="yolov8n_seg_court_20261203")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export", type=Path, default=None, help="optional copy of best.pt")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    print(f"[device] requested={args.device} resolved={device} cuda_available={torch.cuda.is_available()}")
    if device == "cpu":
        print(f"[device] CPU-only run: torch threads={torch.get_num_threads()}")

    if not args.data.exists():
        raise SystemExit(f"dataset yaml not found: {args.data}")

    started = time.time()
    model = YOLO(args.weights)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        patience=args.patience,
        project=str(args.project),
        name=args.name,
        exist_ok=args.resume,
        resume=args.resume,
        pretrained=True,
        cos_lr=True,
        close_mosaic=4,
        plots=False,
        verbose=True,
        seed=20261203,
    )
    train_seconds = time.time() - started

    metrics = model.val(data=str(args.data), imgsz=args.imgsz, device=device, verbose=False, plots=False)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device_requested": args.device,
        "device_resolved": device,
        "torch": torch.__version__,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "weights_init": args.weights,
        "data_yaml": str(args.data),
        "train_seconds": round(train_seconds, 1),
        "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
        "per_class": {
            name: {
                "precision": float(metrics.box.p[i]),
                "recall": float(metrics.box.r[i]),
                "map50": float(metrics.box.ap50[i]),
                "map50_95": float(metrics.box.ap[i]),
                "mask_map50": float(metrics.seg.ap50[i]),
                "mask_map50_95": float(metrics.seg.ap[i]),
            }
            for i, name in enumerate(("baseline", "sideline", "kitchen_line", "centerline", "other_court_line"))
        },
        "note": "Validation set = held-out synthetic + held-out broadcast pseudo-labels. Not real-world accuracy.",
    }
    out = Path(model.trainer.save_dir) / "eval_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["metrics"], indent=2))
    print(f"[done] best weights: {Path(model.trainer.save_dir) / 'weights/best.pt'}")
    print(f"[done] summary: {out}")
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(Path(model.trainer.save_dir) / "weights/best.pt", args.export)
        print(f"[done] exported to {args.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

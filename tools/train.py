"""Train the single-class Pickleball YOLOv8n model on CPU.

The export step copies the best checkpoint to models/pickleball_yolov8n.pt and
verifies the class name so the live app can use it directly.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/dataset/data.yaml")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models/pretrained/yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=448)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--freeze", type=int, default=10, help="freeze first N layers (0 = none)")
    parser.add_argument("--lr0", type=float, default=0.01, help="initial learning rate")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--name", default="pickleball_v1")
    parser.add_argument("--export", type=Path, default=PROJECT_ROOT / "models/pickleball_yolov8n.pt")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not args.project.is_absolute():
        args.project = Path.cwd() / args.project

    from ultralytics import YOLO

    if not args.data.exists():
        raise SystemExit(f"dataset yaml not found: {args.data}")
    if not args.weights.exists():
        raise SystemExit(f"initial weights not found: {args.weights}")

    print(
        f"[train] data={args.data} weights={args.weights} epochs={args.epochs} "
        f"imgsz={args.imgsz} batch={args.batch} freeze={args.freeze} device={args.device}"
    )
    model = YOLO(str(args.weights))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        lr0=args.lr0,
        patience=args.patience,
        freeze=args.freeze,
        rect=False,
        cache=False,
        seed=0,
        deterministic=True,
        # Augmentation tuned for a small, mostly close-range ball dataset.
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.45,
        degrees=8.0,
        translate=0.12,
        scale=0.55,
        shear=2.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.8,
        close_mosaic=8,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.1,
        val=True,
        plots=True,
        verbose=True,
        resume=args.resume,
    )

    best = args.project / args.name / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"training finished but best checkpoint is missing: {best}")

    metrics = model.val(data=str(args.data), imgsz=args.imgsz, device=args.device, verbose=False)
    print(
        f"[val] mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f} "
        f"precision={metrics.box.mp:.4f} recall={metrics.box.mr:.4f}"
    )

    args.export.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.export)
    _normalise_class_name(args.export)
    check = YOLO(str(args.export))
    print(f"[export] {args.export} names={check.names}")
    print("[done] use it with: python run_live.py --model " + str(args.export))
    return 0


def _normalise_class_name(path: Path) -> None:
    """Ultralytics may rename a single class to 'item'; restore 'pickleball'."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        module = checkpoint.get(key)
        if module is not None:
            module.names = {0: "pickleball"}
    torch.save(checkpoint, path)


if __name__ == "__main__":
    raise SystemExit(main())

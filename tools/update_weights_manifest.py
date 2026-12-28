"""Maintenance tool: rebuild models/ball_detection/WEIGHTS_MANIFEST.json.

Run from the PICKLEBALL_AI project root:  python tools/update_weights_manifest.py
Re-measures SHA-256/size for every weight on disk and preserves the two original
baseline entries. No weight file is modified.

The source folder the copies came from is NOT bundled with this project, so it is
never hardcoded here. Pass it explicitly when you need absolute provenance paths:

    python tools/update_weights_manifest.py --source-root "D:\\Ball_Detection\\models"
    (or set the environment variable PICKLEBALL_WEIGHTS_SOURCE)

Without it, `source_location` records the provenance descriptively instead.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BD = ROOT / "models" / "ball_detection"
NO_SOURCE = "previous project folder 'Ball_Detection/models' (read-only source of these copies, not bundled)"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def stat(rel: str) -> dict:
    p = BD / rel
    return {"bytes": p.stat().st_size, "sha256": sha(p)}


def tn4_port_params() -> int | None:
    try:
        spec = importlib.util.spec_from_file_location("tn4arch", str(BD / "TrackNetV4" / "model" / "architecture.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        net = mod.TrackNetV4(height=288, width=512, fusion_layer_type="TypeA")
        return int(sum(p.numel() for p in net.parameters()))
    except Exception as exc:  # noqa: BLE001
        print("TrackNetV4 port parameter count failed:", exc)
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild WEIGHTS_MANIFEST.json from the weights on disk.")
    ap.add_argument("--source-root", default=os.environ.get("PICKLEBALL_WEIGHTS_SOURCE"),
                    help="folder the original weights were copied from (optional; never hardcoded)")
    args = ap.parse_args()
    SRC = args.source_root

    def src_loc(rel: str) -> str:
        return f"{SRC}\\{rel}" if SRC else NO_SOURCE

    man = json.loads((BD / "WEIGHTS_MANIFEST.json").read_text(encoding="utf-8"))
    # Provenance and measured-limitation text already in the manifest win: this tool
    # re-measures hashes, it must never throw away where a weight came from or the
    # evidence behind a limitation.
    KEEP = ("source_location", "known_limitation", "checkpoint_kind")
    before_keep = {k: {f: v[f] for f in KEEP if f in v} for k, v in man["models"].items()}
    man["description"] = (
        "Original trained/pretrained ball-detection weights preserved byte-identical. "
        "Do not modify these files. Every entry records the SHA-256 measured on this machine; "
        "detection/detection_manager.py re-verifies them before a model is loaded."
    )
    man["source_project"] = "Ball_Detection (previous project folder, read-only source for these copies)"
    tn4p = tn4_port_params()
    print("TrackNetV4 PyTorch port parameters:", tn4p)

    man["models"]["tracknetv3"] = {
        "model_id": "tracknetv3", "display_name": "TrackNetV3",
        "source_filename": "best.pt", "source_location": src_loc("TrackNetV3/checkpoints/best.pt"),
        "local_path": "models/ball_detection/TrackNetV3/checkpoints/best.pt",
        **stat("TrackNetV3/checkpoints/best.pt"),
        "container": "PyTorch checkpoint dict (epoch, model_state_dict, optimizer_state_dict, config, train_loss, val_loss)",
        "architecture": "TrackNetV3 TrackNet (official qaz812345 model.py, vendored verbatim), in_dim=27 out_dim=8, 11,341,000 params",
        "parameters": 11341000,
        "trained_on": ("pickleball (fine-tune, 5 epochs completed of 10 requested, best_val_loss "
                       "5.8988390804870505e-05, Tesla T4 x2, cloud GPU run 2026-12-22, initialised from the "
                       "official badminton TrackNet_best.pt)"),
        "input": "9 RGB frames 512x288 (median background + 8 consecutive frames) concatenated on channels -> (1,27,288,512), scaled [0,1]",
        "output": "8 sigmoid heatmaps 288x512; current frame = last slot; peak >= 0.5 (official predict.py threshold)",
        "licence": "MIT (c) 2024 qaz812345 - covers code and the released checkpoints",
        "provenance_file": "models/ball_detection/TrackNetV3/checkpoints/best.pt.provenance.json",
        "provenance_note": "Evaluation metrics compare against auto-generated pseudo-labels (NOT human-verified).",
        "status": "available",
        "alternatives": {
            "official_badminton": {
                "local_path": "models/ball_detection/TrackNetV3/pretrained/TrackNet_best.pt",
                **stat("TrackNetV3/pretrained/TrackNet_best.pt"),
                "trained_on": "Badminton Shuttlecock Trajectory Dataset (official authors' release); NOT pickleball-trained",
                "licence": "MIT (c) 2024 qaz812345"},
            "inpaintnet": {
                "local_path": "models/ball_detection/TrackNetV3/pretrained/InpaintNet_best.pt",
                **stat("TrackNetV3/pretrained/InpaintNet_best.pt"),
                "trained_on": "official TrackNetV3 trajectory-inpainting network; NOT used for ball detection",
                "licence": "MIT (c) 2024 qaz812345"},
        },
    }

    man["models"]["tracknetv4"] = {
        "model_id": "tracknetv4", "display_name": "TrackNetV4",
        "source_filename": "tracknetv4_scratch_20261226_183859_best.pt",
        "source_location": (SRC + "\\TrackNetV4" if SRC else
                            "this project's TrackNetV4 training package - smoke run of training/train.py "
                            "(2026-12-26). The official TrackNetV4 repository publishes no checkpoint."),
        "local_path": "models/ball_detection/TrackNetV4/checkpoints/best.pt",
        **stat("TrackNetV4/checkpoints/best.pt"),
        "container": ("PyTorch checkpoint dict (epoch, model_type, model_state_dict, optimizer_state_dict, "
                      "config, train_loss, val_loss); 123 tensors, none all-zero"),
        "architecture": ("TrackNetV4 (official TensorFlow repo; PyTorch port in model/architecture.py), "
                         f"9-channel 3-frame input, 3 heatmaps 288x512, {tn4p} params in the port"),
        "parameters": tn4p,
        "trained_on": ("NOT a trained detector. SMOKE ARTIFACT from this project's training/train.py: "
                       "method=scratch, 1 epoch, batch 2, adadelta lr 1.0, device cpu, seed 13, 8 training + "
                       "8 validation annotated pickleball samples, best_val_loss 0.16119540482759476, created "
                       "2026-12-26 18:40:56. Provenance file shipped as checkpoints/best.pt.provenance.json"),
        "input": "3 consecutive RGB frames resized 512x288, scaled [0,1], stacked -> (1,9,288,512)",
        "output": "3 sigmoid heatmaps 288x512; current frame = last slot",
        "licence": "MIT (c) 2025 TrackNetV4 - code only; the official repository publishes no checkpoints",
        "missing_files": [],
        "status": "available but NOT functional as a detector (collapsed 1-epoch smoke checkpoint)",
        "checkpoint_kind": "smoke artifact",
        "known_limitation": ("Measured input-independent: across a real frame, all-black, all-white and "
                             "uniform-noise inputs the 3-heatmap output stays ~0.489 (std ~0.003) with a maximum "
                             "deviation of 0.0066, and its peak 0.4946 is below the 0.5 threshold, so it returns "
                             "zero detections on any input. The weights are intact and load strictly (strict=True) "
                             "into the PyTorch port, which proves the architecture and the training path work; "
                             "only the learned weights collapsed. Reported as a smoke test, never as a detection "
                             "accuracy figure."),
        "preserved_code": {
            "official_tensorflow": "models/ball_detection/TrackNetV4/third_party/TrackNetV4-main/src/models/TrackNetV4.py",
            "pytorch_port": "models/ball_detection/TrackNetV4/model/architecture.py"},
    }

    man["models"]["yolo26n"] = {
        "model_id": "yolo26n", "display_name": "YOLO26n",
        "source_filename": "best.pt", "source_location": src_loc("YOLO26n/checkpoints/best.pt"),
        "local_path": "models/ball_detection/YOLO26n/checkpoints/best.pt",
        **stat("YOLO26n/checkpoints/best.pt"),
        "container": "PyTorch/Ultralytics .pt checkpoint",
        "architecture": ("Ultralytics YOLO26n DetectionModel (yolo26n.yaml), 2,504,190 params measured on this "
                         "checkpoint; single-class head whose class name inside the file is 'item'"),
        "parameters": 2504190,
        "trained_on": ("pickleball (fine-tune, 60 epochs requested, imgsz 640, lr0 0.01, batch 16, Tesla T4, "
                       "cloud run 2026-12-21, initialised from yolo26n.pt COCO weights)"),
        "input": "1 RGB frame, 640x640 letterbox",
        "output": "bounding box + class confidence",
        "licence": "AGPL-3.0 (Ultralytics code and YOLO26 weights)",
        "provenance_file": "models/ball_detection/YOLO26n/checkpoints/best.pt.provenance.json",
        "provenance_note": "Evaluation metrics compare against auto-generated pseudo-labels (NOT human-verified).",
        "status": "available",
        "alternatives": {
            "coco_pretrained": {
                "local_path": "models/ball_detection/YOLO26n/pretrained/yolo26n.pt",
                **stat("YOLO26n/pretrained/yolo26n.pt"),
                "trained_on": "MS COCO 2017, 80 generic classes (2,572,280 params); ball = class 32 'sports ball'; NOT pickleball-trained",
                "licence": "AGPL-3.0 (Ultralytics)"}},
    }

    wasb_alts = {}
    for s in ("badminton", "basketball", "soccer", "tennis", "volleyball"):
        rel = f"WASB_SBDT/pretrained/wasb_{s}_best.pth.tar"
        wasb_alts[s] = {
            "local_path": "models/ball_detection/" + rel,
            **stat(rel),
            "trained_on": f"{s} ball (official nttcom MODEL_ZOO release); NOT pickleball-trained",
            "licence": "MIT (c) 2023 NTT Communications Corporation"}
    man["models"]["wasb_sbdt"] = {
        "model_id": "wasb_sbdt", "display_name": "WASB-SBDT",
        "source_filename": "wasb_badminton_best.pth.tar", "source_location": src_loc("WASB_SBDT/pretrained"),
        "local_path": "models/ball_detection/WASB_SBDT/pretrained/wasb_badminton_best.pth.tar",
        **stat("WASB_SBDT/pretrained/wasb_badminton_best.pth.tar"),
        "container": "PyTorch .pth.tar checkpoint (state_dict under 'model')",
        "architecture": ("WASB-SBDT HRNet (official nttcom src/models/hrnet.py + configs/model/wasb.yaml, "
                         "vendored verbatim), 1,481,427 params"),
        "parameters": 1481427,
        "trained_on": ("badminton shuttlecock (official MODEL_ZOO); NOT pickleball-trained. Default because it "
                       "was the only sport checkpoint that produced detections on the recorded pickleball clip "
                       "during testing (basketball, the official 'closest ball' default, produced none)."),
        "input": "3 consecutive RGB frames, affine to 512x288 (uniform scale 512/max(h,w), centred), ImageNet normalise -> (1,9,288,512)",
        "output": "3 sigmoid heatmaps 288x512; current frame = last slot; peak >= 0.5",
        "licence": "MIT (c) 2023 NTT Communications Corporation - code and released weights",
        "status": "available",
        "alternatives": wasb_alts,
    }

    man["models"]["deimv2"] = {
        "model_id": "deimv2", "display_name": "DEIMv2",
        "source_filename": "model.safetensors",
        "source_location": src_loc("DEIMv2/pretrained/DEIMv2_HGNetv2_ATTO_COCO"),
        "local_path": "models/ball_detection/DEIMv2/pretrained/DEIMv2_HGNetv2_ATTO_COCO/model.safetensors",
        **stat("DEIMv2/pretrained/DEIMv2_HGNetv2_ATTO_COCO/model.safetensors"),
        "container": "HuggingFace safetensors (config embedded in safetensors metadata; sidecar config.json present)",
        "architecture": ("DEIMv2 HGNetv2-Atto backbone + LiteEncoder + DEIMTransformer + PostProcessor (official "
                         "Intellindust engine, vendored verbatim), 508,985 params measured on this checkpoint"),
        "parameters": 508985,
        "trained_on": "MS COCO 2017 (80 classes); ball = COCO class 32 'sports ball'; NOT pickleball-trained",
        "input": "1 RGB frame resized to 320x320 (config eval_spatial_size), /255, no mean/std",
        "output": "300 queries -> labels, boxes, scores; boxes rescaled to source pixels; default conf 0.4",
        "licence": ("Custom NON-COMMERCIAL licence (c) 2026 INTELLINDUST INFORMATION TECHNOLOGY (SHENZHEN) "
                    "CO., LTD. - 'No rights are granted for Commercial Use.'"),
        "status": "available",
        "dependencies": ["torch", "torchvision", "safetensors", "huggingface_hub", "faster_coco_eval",
                         "tensorboard"],
        "alternatives": {
            "torch_init": {
                "local_path": "models/ball_detection/DEIMv2/training/pretrained_init/DEIMv2_HGNetv2_ATTO_COCO_torch.pth",
                **stat("DEIMv2/training/pretrained_init/DEIMv2_HGNetv2_ATTO_COCO_torch.pth"),
                "trained_on": "same COCO ATTO weights as a plain torch checkpoint; documented fine-tune initialisation",
                "licence": "Custom NON-COMMERCIAL licence (INTELLINDUST)"}},
    }

    man["required_models"] = ["tracknetv3", "tracknetv4", "yolo26n", "wasb_sbdt", "deimv2"]
    man["optional_baselines"] = ["yolov8n_ball", "yolo11n_ball"]
    for mid, entry in man["models"].items():
        entry.update(before_keep.get(mid) or {})
    (BD / "WEIGHTS_MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print("manifest entries:", sorted(man["models"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""Run CourtKeyNet on the 57 Wikimedia court images (experiment-only).

Usage (real weights, once downloaded):
    python experiments/court_model_survey/run_courtkeynet.py --weights path/to/courtkeynet_finetuned.safetensors

Plumbing check with random weights (predictions are NOT meaningful):
    python experiments/court_model_survey/run_courtkeynet.py --random --limit 5

Notes
-----
* Weights are MIT-licensed but the Hugging Face repo is gated. This script does
  not download anything; it only loads a local file.
* Preprocessing mirrors upstream ``inference.py``: direct resize to 640x640,
  BGR->RGB, scale to [0,1], no ImageNet normalisation. Keypoints are normalised
  to the resized square and mapped back with ``x * orig_w``, ``y * orig_h``.
* SafeTensors is parsed with a small local reader instead of the upstream
  obfuscated loader (avoids executing unknown code).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))

from common import (  # noqa: E402
    COLOR_COURTKEYNET,
    draw_quad,
    is_convex_quad,
    list_images,
    quad_area_fraction,
    read_image,
    save_json,
    summarize,
    write_image,
)
from vendor.courtkeynet_model import CourtKeyNet  # noqa: E402

CONFIG = {
    "model": {
        "name": "CourtKeyNet",
        "ofe": {"channels_per_band": 64, "stem_channels": 64},
        "pta": {"enabled": True, "radial_bins": 64, "angular_bins": 128},
        "heatmap_sigma": 8.0,
        "num_keypoints": 4,
        "feature_dim": 128,
        "transformer": {"num_layers": 2, "num_heads": 4,
                        "dim_feedforward": 512, "dropout": 0.1},
        "qcm": {"hidden_dims": [64, 128], "output_dim": 128},
    }
}

INPUT_SIZE = 640

_NP_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U8": np.uint8, "BOOL": np.bool_,
}


def load_safetensors(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Minimal SafeTensors reader -> (tensors, metadata)."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError("file too short to be SafeTensors")
        header_len = struct.unpack("<Q", raw_len)[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        blob = f.read()

    tensors: dict[str, torch.Tensor] = {}
    metadata = header.pop("__metadata__", {}) or {}
    for name, info in header.items():
        dtype = info["dtype"]
        start, end = info["data_offsets"]
        buf = blob[start:end]
        if dtype == "BF16":
            arr = np.frombuffer(buf, dtype=np.uint16).reshape(info["shape"])
            tensors[name] = torch.from_numpy(arr.copy()).view(torch.bfloat16)
            continue
        np_dtype = _NP_DTYPES.get(dtype)
        if np_dtype is None:
            raise ValueError(f"unsupported safetensors dtype {dtype} for {name}")
        arr = np.frombuffer(buf, dtype=np_dtype).reshape(info["shape"])
        tensors[name] = torch.from_numpy(arr.copy())
    return tensors, metadata


def normalize_state_dict(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip common wrappers so keys match the model."""
    for prefix in ("model.", "state_dict.", "module."):
        if tensors and all(k.startswith(prefix) for k in tensors):
            tensors = {k[len(prefix):]: v for k, v in tensors.items()}
    return tensors


def build_model(device: str) -> CourtKeyNet:
    model = CourtKeyNet(CONFIG)
    model.eval()
    return model.to(device)


def load_weights(model: CourtKeyNet, path: Path, device: str) -> dict:
    tensors, metadata = load_safetensors(path)
    state = normalize_state_dict(tensors)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"missing {len(missing)} keys, e.g. {sorted(missing)[:5]}")
    if unexpected:
        print(f"  warning: {len(unexpected)} unexpected keys, e.g. {sorted(unexpected)[:5]}")
    return {
        "tensor_count": len(tensors),
        "metadata_keys": sorted(metadata.keys()),
        "missing": len(missing),
        "unexpected": len(unexpected),
    }


def preprocess(image: np.ndarray) -> torch.Tensor:
    resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0)


@torch.no_grad()
def predict(model: CourtKeyNet, image: np.ndarray, device: str) -> dict:
    tensor = preprocess(image).to(device)
    outputs = model(tensor)
    kpts = outputs["kpts_refined"][0].cpu().numpy()  # (4,2) normalised
    heatmaps = outputs["heatmaps"][0].cpu().numpy()  # (4,H,W)

    h, w = image.shape[:2]
    corners = np.stack([kpts[:, 0] * w, kpts[:, 1] * h], axis=1)

    # Heatmap peak probability per corner (softmax over the map).
    peaks = []
    for k in range(heatmaps.shape[0]):
        flat = heatmaps[k].reshape(-1)
        flat = flat - flat.max()
        exp = np.exp(flat)
        probs = exp / exp.sum()
        peaks.append(float(probs.max()))

    # Entropy of the heatmap distribution, normalised to [0,1].
    entropies = []
    for k in range(heatmaps.shape[0]):
        flat = heatmaps[k].reshape(-1)
        flat = flat - flat.max()
        probs = np.exp(flat) / np.exp(flat).sum()
        ent = -(probs * np.log(probs + 1e-12)).sum()
        entropies.append(float(ent / np.log(probs.size)))

    return {
        "kpts_norm": [[round(float(v), 5) for v in p] for p in kpts],
        "corners_px": [[round(float(x), 2), round(float(y), 2)] for x, y in corners],
        "heatmap_peaks": [round(v, 5) for v in peaks],
        "heatmap_entropy": [round(v, 5) for v in entropies],
        "heatmap_shape": list(heatmaps.shape[1:]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--random", action="store_true",
                        help="skip weights and use random init (plumbing test only)")
    parser.add_argument("--images", type=Path,
                        default=HERE.parents[1] / "data" / "court_lines" / "raw" / "images")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--overlays", type=Path, default=HERE / "overlays" / "courtkeynet")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0,
                        help="torch CPU threads (0 = leave default)")
    args = parser.parse_args()

    if not args.random and args.weights is None:
        parser.error("pass --weights PATH or --random")
    if args.weights is not None and not args.weights.exists():
        parser.error(f"weights not found: {args.weights}")
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    images = list_images(args.images)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"no images under {args.images}")
        return 2

    model = build_model(args.device)
    weight_info = {"mode": "random-init (NOT a real prediction)"}
    if not args.random:
        weight_info = load_weights(model, args.weights, args.device)
        weight_info["mode"] = "safetensors"
        weight_info["path"] = str(args.weights)
        weight_info["sha256"] = _sha256(args.weights)

    records: list[dict] = []
    latencies: list[float] = []

    for index, path in enumerate(images, 1):
        image = read_image(path)
        if image is None:
            records.append({"image": path.name, "ok": False, "error": "unreadable"})
            continue
        try:
            t0 = time.perf_counter()
            result = predict(model, image, args.device)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(latency_ms)
        except Exception as exc:  # noqa: BLE001 - survey should not abort
            records.append({"image": path.name, "ok": False,
                            "error": f"{type(exc).__name__}: {exc}"})
            continue

        corners = np.asarray(result["corners_px"], dtype=np.float64)
        record = {
            "image": path.name,
            "ok": True,
            "image_shape": list(image.shape[:2]),
            "corners_px": result["corners_px"],
            "kpts_norm": result["kpts_norm"],
            "heatmap_peaks": result["heatmap_peaks"],
            "heatmap_min_peak": min(result["heatmap_peaks"]),
            "heatmap_entropy": result["heatmap_entropy"],
            "heatmap_shape": result["heatmap_shape"],
            "area_fraction": round(quad_area_fraction(corners, image.shape[:2]), 4),
            "convex": is_convex_quad(corners),
            "latency_ms": round(latency_ms, 2),
        }
        records.append(record)

        label = (
            f"CourtKeyNet (random init) peak={record['heatmap_min_peak']:.3f}"
            if args.random else
            f"CourtKeyNet peak={record['heatmap_min_peak']:.3f} "
            f"area={record['area_fraction']:.2f} {'convex' if record['convex'] else 'nonconvex'}"
        )
        overlay = draw_quad(image, corners, COLOR_COURTKEYNET, label)
        write_image(args.overlays / f"{path.stem}.jpg", overlay)
        if index % 5 == 0 or index == len(images):
            print(f"  {index}/{len(images)} processed", flush=True)

    valid = [r for r in records if r.get("ok")]
    stats = summarize(valid, lambda r: r.get("convex", False))
    latency_summary = _latency_summary(latencies)
    report = {
        "tool": "CourtKeyNet (Octave Feature Extractor + Polar Transform Attention)",
        "weights": weight_info,
        "images_dir": str(args.images),
        "input_size": INPUT_SIZE,
        "device": args.device,
        "timing_ms": latency_summary,
        "summary": stats,
        "geometry": {
            "convex_fraction": round(
                sum(1 for r in valid if r.get("convex")) / max(1, len(valid)), 4),
            "mean_area_fraction": round(
                float(np.mean([r["area_fraction"] for r in valid])), 4)
            if valid else None,
            "min_area_fraction": round(
                min(r["area_fraction"] for r in valid), 4) if valid else None,
            "max_area_fraction": round(
                max(r["area_fraction"] for r in valid), 4) if valid else None,
        },
        "records": records,
    }
    out_json = args.out / (
        "courtkeynet_random_smoke.json" if args.random else "courtkeynet_benchmark.json")
    save_json(out_json, report)

    print("\nCourtKeyNet summary:", stats)
    print("latency:", latency_summary)
    print("geometry:", report["geometry"])
    print("report:", out_json)
    return 0


def _latency_summary(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

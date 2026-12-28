"""Ball detection model: WASB-SBDT (official nttcom/WASB-SBDT HRNet heatmap baseline).

Weights: the five official MODEL_ZOO checkpoints, all MIT (c) 2023 NTT
Communications Corporation, all under
`models/ball_detection/WASB_SBDT/pretrained/`:
  wasb_badminton_best.pth.tar, wasb_basketball_best.pth.tar, wasb_soccer_best.pth.tar,
  wasb_tennis_best.pth.tar, wasb_volleyball_best.pth.tar.
NONE of them is trained on pickleball - pickleball is not one of the five sports.
The default here is the BADMINTON weights because that is the only sport checkpoint
that produced detections on the recorded pickleball clip during testing (the
official "closest ball" default, basketball, produced none - see
docs/PERFORMANCE_REPORT.md). Select another sport with
`detection.models.wasb_sbdt.checkpoint`.

The architecture is the official `src/models/hrnet.py` plus `src/configs/model/wasb.yaml`
vendored verbatim under `models/ball_detection/WASB_SBDT/third_party/WASB-SBDT-main/`.

Preprocessing reproduced from the official dataloaders:
  * frames read as RGB, affine transform to 512x288 (uniform scale 512/max(h, w),
    centred, zero pad) using the official get_affine_transform geometry (rotation 0),
  * ToTensor (/255) + ImageNet normalise(mean=[.485,.456,.406], std=[.229,.224,.225]),
  * 3 consecutive frames -> (1, 9, 288, 512), frame-major.
Output: {0: (1, 3, 288, 512)} logits; sigmoid gives 3 heatmaps, the last belongs to
the current frame. The official TracknetV2Postprocessor thresholds at 0.5; this
adapter reports the peak value/position of the current frame so all models share
one scoring rule. Peak >= threshold (default 0.5) counts as a detection.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .base import DetectorError
from .nn_base import NeuralDetectorBase, load_vendored_module, model_root_for

MODEL_ID = "wasb_sbdt"
DISPLAY_NAME = "WASB-SBDT"
SHORT_NAME = "WASB_SBDT"
ORIGINAL_FILENAME = "wasb_badminton_best.pth.tar"
CHECKPOINT_REL = "models/ball_detection/WASB_SBDT/pretrained/wasb_badminton_best.pth.tar"
ARCHITECTURE = ("WASB-SBDT HRNet (official nttcom src/models/hrnet.py + configs/model/wasb.yaml), "
                "1,481,427 params, 3-frame 9-channel input, 3 heatmaps 288x512, ImageNet normalisation")
SHA256 = "2856e3712560afac2be340303b7ff0195894bdfdfd963dcb61df7c284d4b93c8"   # badminton weights
LICENCE = "MIT (c) 2023 NTT Communications Corporation - code and released weights"

HEIGHT, WIDTH = 288, 512
FRAMES = 3
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HRNET_REL = "third_party/WASB-SBDT-main/src/models/hrnet.py"
CFG_REL = "third_party/WASB-SBDT-main/src/configs/model/wasb.yaml"
SPORTS = ("badminton", "basketball", "soccer", "tennis", "volleyball")


class _AD(dict):
    """Recursive attribute-dict: the official HRNet reads cfg.MODEL.EXTRA... attributes."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key, value):
        self[key] = value


def _ad(obj):
    if isinstance(obj, dict):
        return _AD({k: _ad(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_ad(v) for v in obj]
    return obj


def _affine_to_net(shape_hw: tuple[int, int]) -> np.ndarray:
    """Official get_transform(..., (512, 288)) geometry: uniform scale 512/max(h,w), centred."""
    h, w = shape_hw
    s = float(max(h, w))
    scale = WIDTH / s
    tx = WIDTH / 2.0 - (w / 2.0) * scale
    ty = HEIGHT / 2.0 - (h / 2.0) * scale
    return np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)


class WasbSbdtDetector(NeuralDetectorBase):
    model_id = MODEL_ID
    display_name = DISPLAY_NAME
    architecture = ARCHITECTURE
    output_kind = "heatmap"
    frame_stack = FRAMES
    input_size = (WIDTH, HEIGHT)

    def __init__(self, checkpoint, *, hrnet_path: str | Path | None = None,
                 cfg_path: str | Path | None = None, **kwargs: Any):
        super().__init__(checkpoint, **kwargs)
        self.hrnet_rel = hrnet_path
        self.cfg_rel = cfg_path

    def _resolve(self, rel: str, default: str) -> Path:
        root = model_root_for(self.checkpoint)
        if rel:
            p = Path(rel)
            return p if p.is_absolute() else root / p
        return root / default

    def _build_net(self):
        import torch
        mod = load_vendored_module(self._resolve(self.hrnet_rel, HRNET_REL), "pickleball_wasb_official_hrnet")
        cfg_file = self._resolve(self.cfg_rel, CFG_REL)
        if not cfg_file.is_file():
            raise DetectorError(f"[{MODEL_ID}] official HRNet config not found: {cfg_file}")
        with cfg_file.open("r", encoding="utf-8") as fh:
            cfg = _ad(yaml.safe_load(fh) or {})
        net = mod.HRNet(cfg)
        ck = torch.load(str(self.checkpoint), map_location="cpu", weights_only=False)
        sd = ck
        if isinstance(ck, dict):
            for key in ("model_state_dict", "model", "state_dict"):
                if key in ck and isinstance(ck[key], dict):
                    sd = ck[key]
                    break
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        try:
            net.load_state_dict(sd, strict=True)
        except Exception as exc:
            raise DetectorError(
                f"[{MODEL_ID}] checkpoint {self.checkpoint.name} does not match the official HRNet "
                f"config wasb.yaml: {str(exc)[:300]}"
            ) from exc
        net.to(self.device).eval()
        self.licence = LICENCE
        stem = self.checkpoint.stem                      # wasb_<sport>_best
        self.trained_on = (stem.replace("_best", "").replace("wasb_", "") or "unknown") + " (official MODEL_ZOO, not pickleball)"
        self.provenance = f"official nttcom/WASB-SBDT MODEL_ZOO weights; sha256={self.load_sha256[:16]}..."
        return net

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        m = _affine_to_net((h, w))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        warped = cv2.warpAffine(rgb, m, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        x = warped.astype(np.float32) / 255.0
        return (x - IMAGENET_MEAN) / IMAGENET_STD        # (288, 512, 3) RGB normalised

    def _infer(self, stack: list[np.ndarray], camera_id: str | None = None) -> np.ndarray:
        import torch
        chans = []
        for f in stack:
            x = self._preprocess(f)
            chans.extend(np.moveaxis(x, -1, 0))          # 3 x (H, W) per frame
        inp = np.stack(chans, axis=0)                    # (9, 288, 512), frame-major
        with torch.no_grad():
            out = self._net(torch.from_numpy(inp).unsqueeze(0).to(self.device))
        logits = out[0] if isinstance(out, dict) else out
        return torch.sigmoid(logits[0]).cpu().numpy()    # (3, 288, 512)

    def _to_detections(self, raw: Any, frame_shape: tuple[int, int]) -> list:
        hm = np.asarray(raw)[-1]      # current frame is the last slot of the 3-frame window
        return self._peak_detection(hm, frame_shape)

    def _heatmap_to_source(self, px: float, py: float, source_wh: tuple[int, int]) -> tuple[float, float]:
        """Invert the official uniform-scale-about-centres affine (scale = 512/max(h,w))."""
        w, h = source_wh
        inv_scale = float(max(h, w)) / WIDTH     # same factor for both axes: the scale is uniform
        sx = (px - WIDTH / 2.0) * inv_scale + w / 2.0
        sy = (py - HEIGHT / 2.0) * inv_scale + h / 2.0
        return float(np.clip(sx, 0, w - 1)), float(np.clip(sy, 0, h - 1))
"""Ball detection model: TrackNetV3 (official qaz812345 implementation).

Weights are the original files shipped with the Ball_Detection project and are
never modified or re-exported:

  * `models/ball_detection/TrackNetV3/checkpoints/best.pt`
    - fine-tuned on pickleball data (5 epochs, best val_loss 5.90e-05, Tesla T4,
      initialised from the official badminton checkpoint). See
    - `models/ball_detection/TrackNetV3/checkpoints/best.pt.provenance.json`
  * `models/ball_detection/TrackNetV3/pretrained/TrackNet_best.pt`
    - official authors' release, trained on the Badminton Shuttlecock Trajectory
      Dataset. NOT pickleball-trained.
  * `models/ball_detection/TrackNetV3/pretrained/InpaintNet_best.pt`
    - official trajectory-inpainting network; not used for ball detection.

The architecture is the official `model.py` vendored verbatim under
`models/ball_detection/TrackNetV3/third_party/TrackNetV3-master/` and imported at
run time (no re-implementation, no weight conversion).

Input contract reproduced from the official `dataset.py` (bg_mode=concat,
seq_len=8): 9 RGB frames of 512x288 - [median background, f(t-7) ... f(t)] -
concatenated on channels into (1, 27, 288, 512), scaled to [0, 1]. The network
applies sigmoid internally and returns 8 heatmaps; the entry for the current
frame is the last one. Official `predict.py` thresholds at 0.5, which is the
default here. Licence: MIT (c) 2024 qaz812345 - code and released checkpoints.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .nn_base import NeuralDetectorBase, load_vendored_module, model_root_for

MODEL_ID = "tracknetv3"
DISPLAY_NAME = "TrackNetV3"
SHORT_NAME = "TrackNetV3"
ORIGINAL_FILENAME = "best.pt"
CHECKPOINT_REL = "models/ball_detection/TrackNetV3/checkpoints/best.pt"
ARCHITECTURE = ("TrackNetV3 TrackNet (official qaz812345 model.py), U-Net encoder-decoder, "
                "in_dim=27 out_dim=8, 11,341,000 params, heatmap 288x512, 8-frame stack + median background")
SHA256 = "832a52bce354c8e8e8e7dd975298391aff0f4aa7fbfcf0a090d1e58f1d077e26"
OFFICIAL_REL = "third_party/TrackNetV3-master/model.py"

HEIGHT, WIDTH = 288, 512
SEQ_LEN = 8
IN_DIM = (SEQ_LEN + 1) * 3      # 8 frames + 1 median background, x3 RGB channels
OUT_DIM = SEQ_LEN
LICENCE = "MIT (c) 2024 qaz812345 - covers code and the released checkpoints"


class TrackNetV3Detector(NeuralDetectorBase):
    model_id = MODEL_ID
    display_name = DISPLAY_NAME
    architecture = ARCHITECTURE
    output_kind = "heatmap"
    frame_stack = SEQ_LEN
    input_size = (WIDTH, HEIGHT)

    def __init__(self, checkpoint, *, official_model: str | Path | None = None,
                 background_frames: int = 32, **kwargs: Any):
        super().__init__(checkpoint, **kwargs)
        self.official_model_rel = official_model
        self.background_frames = int(background_frames)
        # explicit per-video override (applies to every camera) ...
        self._background: np.ndarray | None = None
        # ... and a running median per camera, because two views are two scenes
        self._bg_cache: dict[str, np.ndarray] = {}
        self._bg_frames: dict[str, list[np.ndarray]] = {}

    # -- official architecture ------------------------------------------------
    def _official_model_path(self) -> Path:
        if self.official_model_rel:
            p = Path(self.official_model_rel)
            return p if p.is_absolute() else model_root_for(self.checkpoint) / p
        return model_root_for(self.checkpoint) / OFFICIAL_REL

    def _build_net(self):
        import torch
        mod = load_vendored_module(self._official_model_path(), "pickleball_tracknetv3_official_model")
        net = mod.TrackNet(in_dim=IN_DIM, out_dim=OUT_DIM)
        ck = torch.load(str(self.checkpoint), map_location="cpu", weights_only=False)
        sd = ck
        if isinstance(ck, dict):
            cfg = ck.get("config")
            if isinstance(cfg, dict):
                self.provenance = f"config={cfg}"
            for key in ("model_state_dict", "model", "state_dict"):
                if key in ck and isinstance(ck[key], dict):
                    sd = ck[key]
                    break
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        try:
            net.load_state_dict(sd, strict=True)
        except Exception as exc:
            from .base import DetectorError
            raise DetectorError(
                f"[{MODEL_ID}] checkpoint {self.checkpoint.name} does not match the official "
                f"TrackNet architecture (in_dim={IN_DIM}, out_dim={OUT_DIM}): {str(exc)[:300]}"
            ) from exc
        net.to(self.device).eval()
        if isinstance(ck, dict) and "epoch" in ck:
            self.trained_on = f"epoch={ck['epoch']} val_loss={ck.get('val_loss')}"
        self.licence = LICENCE
        # the training run left a provenance sidecar next to the checkpoint: report it as-is
        prov_path = self.checkpoint.with_name(self.checkpoint.name + ".provenance.json")
        if prov_path.is_file():
            try:
                data = json.loads(prov_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - a broken sidecar must never block inference
                data = {}
            if data:
                self.trained_on = (f"{data.get('trained_on', 'unknown')} "
                                   f"({data.get('method', 'unknown')}, init={data.get('init_trained_on', 'unknown')}) "
                                   f"{self.trained_on}")
                self.provenance = f"{self.provenance}; sidecar={prov_path.name}; source={data.get('source', 'unknown')}"
        return net

    # -- median background (official bg_mode=concat, per camera) --------------
    def set_background(self, median_bgr: np.ndarray | None) -> None:
        """Provide a per-video median background (BGR uint8) like the official predict.py."""
        if median_bgr is None:
            self._background = None
            return
        rgb = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        self._background = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

    def _background_for(self, frames: list[np.ndarray], camera_id: str | None = None) -> np.ndarray:
        if self._background is not None:
            return self._background
        key = camera_id or "__default__"
        if key in self._bg_cache:
            return self._bg_cache[key]
        # Running median over the frames seen so far for THIS camera: a cheap stand-in
        # for the offline per-rally median the official pipeline computes.
        buf = self._bg_frames.setdefault(key, [])
        for f in frames:
            g = cv2.resize(f, (WIDTH, HEIGHT))
            if len(buf) < self.background_frames and not any(
                    np.array_equal(g, o) for o in buf[-4:]):
                buf.append(g)
        med = np.median(np.stack(buf), axis=0).astype(np.uint8) if buf else \
            np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(med, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if len(buf) >= 8:
            self._bg_cache[key] = rgb
        return rgb

    def reset_temporal(self) -> None:
        super().reset_temporal()
        # the running background belongs to the scene, not to the frame window
        self._bg_frames.clear()
        self._bg_cache.clear()

    # -- inference -----------------------------------------------------------
    def _infer(self, stack: list[np.ndarray], camera_id: str | None = None) -> np.ndarray:
        import torch
        bg = self._background_for(stack, camera_id)
        chans = [np.moveaxis(bg, -1, 0).astype(np.float32)]
        for f in stack:
            r = cv2.resize(f, (WIDTH, HEIGHT))
            rgb = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            chans.append(np.moveaxis(rgb, -1, 0))
        x = np.concatenate(chans, axis=0)                     # (27, 288, 512)
        with torch.no_grad():
            out = self._net(torch.from_numpy(x).unsqueeze(0).to(self.device))
        return out[0].cpu().numpy()                           # (8, 288, 512), sigmoid applied

    def _to_detections(self, raw: Any, frame_shape: tuple[int, int]) -> list:
        hm = np.asarray(raw)[-1]      # current frame is the last slot of the 8-frame window
        return self._peak_detection(hm, frame_shape)
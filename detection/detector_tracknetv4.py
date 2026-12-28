"""Ball detection model: TrackNetV4 - architecture ported, checkpoint is a SMOKE ARTIFACT.

Status (measured, not assumed):
  * The official TrackNetV4 repository (ICASSP 2025, "TrackNetV4: Enhancing Fast
    Sports Object Tracking with Motion Attention Maps"; clone URL in the vendored
    README: https://github.com/AR4152/TrackNetV4) is TensorFlow/Keras and
    publishes NO downloadable checkpoint: the checkpoint columns of its
    `docs/RESULT.md` are literal `[Download](#)` placeholders (vendored copy:
    `models/ball_detection/TrackNetV4/third_party/TrackNetV4-main/docs/RESULT.md`).
  * No official pretrained TrackNetV4 weights exist anywhere in this project.
  * What DOES exist is `checkpoints/best.pt` below: a checkpoint produced by this
    project's own `training/train.py` on 2026-12-26 as an end-to-end smoke test of
    the TrackNetV4 training path. `best.pt.provenance.json` ships beside it and
    records exactly how it was made: method=scratch, epochs=1, batch_size=2,
    lr=1.0 (adadelta), device=cpu, seed=13, max_samples=8, model_type=TrackNetV4_TypeA,
    8 training + 8 validation samples, best_val_loss=0.16119540482759476.
  * It is therefore NOT a trained detector and must never be reported as one.
    Measured on four very different inputs (a real frame, all-black, all-white,
    uniform noise) the 3-heatmap output is essentially input-independent: every
    output sits at ~0.489 (std ~0.003) and the largest difference between any two
    inputs is 0.0066. Its peak (0.4946) is below this adapter's 0.5 threshold, so
    it returns zero detections on any input. The weights themselves are intact
    (123 tensors, none all-zero, magnitudes consistent with the port), so this is a
    1-epoch/8-sample collapse, not a corrupted export.

What IS preserved:
  * `models/ball_detection/TrackNetV4/third_party/TrackNetV4-main/` - the official
    TensorFlow implementation (src/models/TrackNetV4.py), MIT (c) 2025 TrackNetV4.
  * `models/ball_detection/TrackNetV4/model/architecture.py` - a documented
    PyTorch PORT of that official file (layer-for-layer), so the model can run on
    this CPU-only host. It is a port, not the official code. The smoke checkpoint
    loads into it with `strict=True` (11,334,149 parameters), which is what this
    file proves: the architecture, the port and the training path all work end to
    end. Detection quality is a separate question, and the answer here is no.

A real evaluation needs a proper fine-tune on annotated pickleball data. That is a
GPU task and is NOT performed in this revision; it requires explicit approval.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .base import DetectorError
from .nn_base import NeuralDetectorBase, load_vendored_module, model_root_for

MODEL_ID = "tracknetv4"
DISPLAY_NAME = "TrackNetV4"
SHORT_NAME = "TrackNetV4"
ORIGINAL_FILENAME = "best.pt"
CHECKPOINT_REL = "models/ball_detection/TrackNetV4/checkpoints/best.pt"
PROVENANCE_REL = "models/ball_detection/TrackNetV4/checkpoints/best.pt.provenance.json"
ARCHITECTURE = ("TrackNetV4 (official TensorFlow repo; PyTorch port in this project): TrackNetV2 U-Net + "
                "MotionPromptLayer + FusionLayerTypeA/B, 9-channel 3-frame input, 3 heatmaps 288x512")
SHA256 = "db0cd667624f74509901cc9180e9e21db74d7dbe69bf88bd5747e1fb905707a1"
WEIGHTS_AVAILABLE = True
CHECKPOINT_KIND = ("SMOKE ARTIFACT, not a trained detector: this project's training/train.py, "
                   "1 epoch on 8 samples on CPU (2026-12-26); loads strictly and runs, but its "
                   "output is input-independent")
KNOWN_LIMITATION = (
    "the only TrackNetV4 checkpoint in this project is a 1-epoch/8-sample CPU smoke artifact; "
    "its measured output is input-independent (~0.489 +/- 0.003, max deviation 0.0066 across "
    "real/black/white/noise inputs) and peaks at 0.4946 < the 0.5 threshold, so it yields zero "
    "detections. The official repository publishes no weights. Any TrackNetV4 number in a report "
    "is a smoke-test result, not a capability measurement.")
MISSING_FILES = (
    "models/ball_detection/TrackNetV4/checkpoints/best.pt  (smoke-test checkpoint produced by this "
    "project's training/train.py; the official repository publishes no pretrained weights, so this "
    "file is the only TrackNetV4 checkpoint that exists in this project)",
)
LICENCE = "MIT (c) 2025 TrackNetV4 - code only; the official repository publishes no checkpoints"

HEIGHT, WIDTH = 288, 512
FRAMES_IN = 3
ARCHITECTURE_REL = "model/architecture.py"


class TrackNetV4Detector(NeuralDetectorBase):
    model_id = MODEL_ID
    display_name = DISPLAY_NAME
    architecture = ARCHITECTURE
    output_kind = "heatmap"
    frame_stack = FRAMES_IN
    input_size = (WIDTH, HEIGHT)
    known_limitation = KNOWN_LIMITATION
    checkpoint_kind = CHECKPOINT_KIND

    def __init__(self, checkpoint, *, model_type: str = "TrackNetV4_TypeA",
                 arch_path: str | Path | None = None, **kwargs: Any):
        super().__init__(checkpoint, **kwargs)
        self.model_type = model_type
        self.arch_path = arch_path

    def _architecture_path(self) -> Path:
        if self.arch_path:
            p = Path(self.arch_path)
            return p if p.is_absolute() else model_root_for(self.checkpoint) / p
        return model_root_for(self.checkpoint) / ARCHITECTURE_REL

    def load(self):
        if not self.checkpoint.is_file():
            raise DetectorError(
                f"[{MODEL_ID}] no TrackNetV4 checkpoint present - this model cannot be run. "
                "Missing file(s):\n  - " + "\n  - ".join(MISSING_FILES) +
                "\nThe official TrackNetV4 repository publishes no pretrained checkpoint (the "
                "checkpoint links in its docs/RESULT.md are '[Download](#)' placeholders). "
                "The architecture is preserved and runnable: the official TensorFlow source is at "
                f"{model_root_for(self.checkpoint) / 'third_party' / 'TrackNetV4-main' / 'src' / 'models' / 'TrackNetV4.py'} "
                f"and a PyTorch port at {self._architecture_path()}. Restore the smoke checkpoint "
                "named above, or fine-tune on annotated pickleball data (GPU required, explicit "
                "approval) and point detection.models.tracknetv4.checkpoint at the result."
            )
        return super().load()

    def _build_net(self):
        import torch
        mod = load_vendored_module(self._architecture_path(), "pickleball_tracknetv4_port")
        fusion = "TypeB" if str(self.model_type).endswith("TypeB") else "TypeA"
        net = mod.TrackNetV4(height=HEIGHT, width=WIDTH, fusion_layer_type=fusion)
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
                f"[{MODEL_ID}] checkpoint {self.checkpoint.name} does not match the TrackNetV4 "
                f"PyTorch port ({fusion}): {str(exc)[:300]}"
            ) from exc
        net.to(self.device).eval()
        self.licence = LICENCE
        self.provenance = (f"model_type={self.model_type}; SMOKE-TEST checkpoint produced by this "
                           "project's training/train.py (1 epoch, 8 samples, CPU, 2026-12-26); "
                           "no official weights exist; NOT a trained detector")
        return net

    def _infer(self, stack: list[np.ndarray], camera_id: str | None = None) -> np.ndarray:
        import torch
        chans = []
        for f in stack:
            r = cv2.resize(f, (WIDTH, HEIGHT))
            rgb = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            chans.extend(np.moveaxis(rgb, -1, 0))          # 3 x (H, W), frame-major
        x = np.stack(chans, axis=0)                          # (9, 288, 512)
        with torch.no_grad():
            out = self._net(torch.from_numpy(x).unsqueeze(0).to(self.device))
        return out[0].cpu().numpy()                          # (3, 288, 512), sigmoid applied

    def _to_detections(self, raw: Any, frame_shape: tuple[int, int]) -> list:
        hm = np.asarray(raw)[-1]      # current frame is the last slot of the 3-frame window
        return self._peak_detection(hm, frame_shape)
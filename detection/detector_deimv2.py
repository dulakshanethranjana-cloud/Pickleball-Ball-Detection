"""Ball detection model: DEIMv2 (official Intellindust engine, HGNetv2-ATTO COCO weights).

Weights (original files, never modified):
  * `models/ball_detection/DEIMv2/pretrained/DEIMv2_HGNetv2_ATTO_COCO/model.safetensors`
    + `config.json` - official HuggingFace release `Intellindust/DEIMv2_HGNetv2_ATTO_COCO`
    (MS COCO, 80 classes, ~0.5M params). The ball hypothesis is COCO class 32
    `sports ball` - GENERIC, NOT pickleball-trained.
  * `models/ball_detection/DEIMv2/training/pretrained_init/DEIMv2_HGNetv2_ATTO_COCO_torch.pth`
    - the same weights as a plain torch checkpoint, kept as the documented
      initialisation for a future pickleball fine-tune.

The engine is the official `third_party/DEIMv2-main` code, imported unmodified from
`models/ball_detection/DEIMv2/third_party/DEIMv2-main` (added to sys.path at load
time so `engine.*` imports resolve exactly as upstream).

Preprocessing follows the official `hf_models.ipynb`: RGB, resize to the config's
`eval_spatial_size` (320x320 for ATTO), /255, no mean/std normalisation. The
PostProcessor returns boxes in that space; they are rescaled to source pixels.
Default confidence 0.4 is the notebook's CONFIDENCE_THRESHOLD.

MEASURED LIMITATION (why this model reports zero balls on 1280x720 footage):
the adapter was audited against the official notebook and engine, and every step
of it is faithful - `PostProcessor.forward` uses `labels = mod(index, num_classes)`
so labels are 0-based, and the notebook's 1-based `label_map` is indexed
`label_map[label + 1]`, which puts `sports ball` at 1-based 33 = **0-based 32**
(the value used here; there is no off-by-one). `box_convert(..., out_fmt='xyxy')`
confirms the box format, and the notebook's `transforms.Resize(IMAGE_SIZE)` with a
tuple squashes to exactly `eval_spatial_size`, which is what this adapter does.
The engine therefore runs correctly and detects large objects confidently
(`person` up to 0.81 over 40 sampled frames of tests/fixtures/recorded/demo.mp4).
The ball head does not: the highest `sports ball` score anywhere in those 40 frames
is **0.0922**. Magnifying each frame into 2x2 tiles before inference (a small-object
remedy that leaves the weights untouched) raised the best score on 12 sampled frames
from **0.0788** to **0.1177** - still far below the official 0.4 threshold, with zero
candidates at it. A pickleball is ~12 px at 1280x720, i.e. ~3 px at 320x320. The
checkpoint cannot be run at a larger input either: its `decoder.anchors` /
`decoder.valid_mask` tensors are built for 320x320 (shape [1, 500, 4]) and a
640x640 config fails to load with a size mismatch. Conclusion: this is a
model-capability limit of the generic MS COCO release, not an integration defect.
Lowering the threshold to ~0.09 would only add false positives with degenerate
boxes. A pickleball fine-tune (which needs explicit approval) is the only real fix;
`training/pretrained_init/` holds the documented initialisation for it.

LICENCE RESTRICTION: DEIMv2 code and weights are under a custom NON-COMMERCIAL
licence (c) 2026 INTELLINDUST INFORMATION TECHNOLOGY (SHENZHEN) CO., LTD. -
"No rights are granted for Commercial Use." See LICENSES.md before any commercial
use. Extra Python packages required by this model only: safetensors,
huggingface_hub, faster_coco_eval, torchvision (see requirements-extras.txt).
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .base import Detection, DetectorError
from .nn_base import NeuralDetectorBase, model_root_for

MODEL_ID = "deimv2"
DISPLAY_NAME = "DEIMv2"
SHORT_NAME = "DEIMv2"
ORIGINAL_FILENAME = "model.safetensors"
CHECKPOINT_REL = "models/ball_detection/DEIMv2/pretrained/DEIMv2_HGNetv2_ATTO_COCO/model.safetensors"
ARCHITECTURE = ("DEIMv2 HGNetv2-Atto backbone + LiteEncoder + DEIMTransformer + PostProcessor "
                "(official Intellindust engine), ~0.5M params, 320x320 input, 300 queries")
SHA256 = "774dd877ef7b90e10d4136f31555f34627a62dc00a0d6908d9b1a48574002730"
ENGINE_REL = "third_party/DEIMv2-main"
CFG_REL = "pretrained/DEIMv2_HGNetv2_ATTO_COCO/config.json"
LICENCE = "Custom non-commercial licence (c) 2026 INTELLINDUST INFORMATION TECHNOLOGY (SHENZHEN) CO., LTD."

COCO_BALL_INDEX = 32          # output label index -> 'sports ball' in the COCO 80-class head
COCO_BALL_NAME = "sports ball"
DEFAULT_CONF = 0.4            # official notebook CONFIDENCE_THRESHOLD
REQUIRED_PACKAGES = ("torchvision", "safetensors", "huggingface_hub", "faster_coco_eval", "tensorboard")


def _importable(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


class DEIMv2Detector(NeuralDetectorBase):
    model_id = MODEL_ID
    display_name = DISPLAY_NAME
    architecture = ARCHITECTURE
    output_kind = "bbox"
    frame_stack = 1
    input_size = (320, 320)
    known_limitation = (
        "generic MS COCO release, not pickleball-trained: on 1280x720 footage its 'sports ball' "
        "head peaks at 0.09 (0.12 with 2x2 magnified tiles), so it returns no detections at the "
        "official 0.4 threshold. Adapter audited and faithful; see the module docstring for the "
        "measurements. Requires a pickleball fine-tune to be useful.")

    def __init__(self, checkpoint, *, engine_path: str | Path | None = None, **kwargs: Any):
        kwargs.setdefault("conf", DEFAULT_CONF)
        super().__init__(checkpoint, **kwargs)
        self.engine_rel = engine_path
        self._ball_ids: list[int] = [COCO_BALL_INDEX]
        self.num_classes = 80

    # -- official engine ------------------------------------------------------
    def _engine_dir(self) -> Path:
        root = model_root_for(self.checkpoint)
        if self.engine_rel:
            p = Path(self.engine_rel)
            return p if p.is_absolute() else root / p
        return root / ENGINE_REL

    def _config_path(self) -> Path:
        side = self.checkpoint.with_name("config.json")
        if side.is_file():
            return side
        return model_root_for(self.checkpoint) / CFG_REL

    def _build_net(self):
        # The official engine prints its layer configuration while building; keep the
        # application log clean without touching the vendored code.
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            return self._build_net_inner()

    def _build_net_inner(self):
        import torch
        eng = self._engine_dir()
        if not eng.is_dir():
            raise DetectorError(
                f"[{MODEL_ID}] official engine not found at {eng}. Restore the vendored "
                "third_party/DEIMv2-main directory (see models/ball_detection/WEIGHTS_MANIFEST.json)."
            )
        missing = [p for p in REQUIRED_PACKAGES if not _importable(p)]
        if missing:
            raise DetectorError(
                f"[{MODEL_ID}] dependencies missing for the official engine: {', '.join(missing)}. "
                "Install them with: pip install -r requirements-extras.txt"
            )
        eng_str = str(eng)
        if eng_str not in sys.path:
            sys.path.insert(0, eng_str)
        try:
            from huggingface_hub import PyTorchModelHubMixin
            from engine.backbone import DINOv3STAs, HGNetv2
            from engine.deim import DEIMTransformer, DFINETransformer, HybridEncoder, LiteEncoder
            from engine.deim.postprocessor import PostProcessor
        except Exception as exc:
            raise DetectorError(
                f"[{MODEL_ID}] official engine imports failed ({type(exc).__name__}: {exc}). "
                "Required: torch, torchvision, faster-coco-eval, safetensors, huggingface_hub, "
                "tensorboard (the official engine/core/_config.py imports torch.utils.tensorboard). "
                "Install them with: pip install -r requirements-extras.txt"
            ) from exc

        sd, embedded_cfg = self._read_checkpoint()
        cfg = embedded_cfg
        if cfg is None:
            cfg_path = self._config_path()
            if not cfg_path.is_file():
                raise DetectorError(
                    f"[{MODEL_ID}] config.json not found for {self.checkpoint.name}; looked at {cfg_path}. "
                    "The ATTO checkpoint ships its config next to the weights."
                )
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        class DEIMv2Net(torch.nn.Module, PyTorchModelHubMixin):   # wrapper structure of the official notebook
            def __init__(self, cfg):
                super().__init__()
                if "DINOv3STAs" in cfg:
                    self.backbone = DINOv3STAs(**cfg["DINOv3STAs"])
                else:
                    self.backbone = HGNetv2(**cfg["HGNetv2"])
                if "LiteEncoder" in cfg:
                    self.encoder = LiteEncoder(**cfg["LiteEncoder"])
                else:
                    self.encoder = HybridEncoder(**cfg["HybridEncoder"])
                if "DEIMTransformer" in cfg:
                    self.decoder = DEIMTransformer(**cfg["DEIMTransformer"])
                else:
                    self.decoder = DFINETransformer(**cfg["DFINETransformer"])
                self.postprocessor = PostProcessor(**cfg["PostProcessor"])

            def forward(self, x, orig_target_sizes):
                x = self.backbone(x)
                x = self.encoder(x)
                x = self.decoder(x)
                return self.postprocessor(x, orig_target_sizes)

        model = DEIMv2Net(cfg)
        result = model.load_state_dict(sd, strict=False)
        unexpected = list(getattr(result, "unexpected_keys", []))
        if unexpected:
            raise DetectorError(
                f"[{MODEL_ID}] checkpoint {self.checkpoint.name} has unexpected keys for this config: "
                f"{unexpected[:5]}"
            )
        model.to(self.device).eval()
        self.input_size = tuple(int(v) for v in cfg.get("DEIMTransformer", {}).get("eval_spatial_size", [320, 320]))
        self.num_classes = int(getattr(model.postprocessor, "num_classes", 80))
        self._ball_ids = [0] if self.num_classes == 1 else [COCO_BALL_INDEX]
        self.licence = LICENCE
        self.trained_on = "MS COCO (HuggingFace Intellindust/DEIMv2_HGNetv2_ATTO_COCO); NOT pickleball-trained"
        self.provenance = f"official DEIMv2 engine + HF ATTO COCO weights; sha256={self.load_sha256[:16]}..."
        return model

    def _read_checkpoint(self) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Return (state_dict, embedded config or None) for .safetensors or .pth."""
        import torch
        path = self.checkpoint
        if path.suffix.lower() == ".safetensors":
            try:
                from safetensors.torch import load_file
            except Exception as exc:
                raise DetectorError(f"[{MODEL_ID}] safetensors is required to read {path.name} ({exc})") from exc
            sd = load_file(str(path))
            meta = None
            try:
                from safetensors import safe_open
                with safe_open(str(path), framework="pt") as f:
                    md = f.metadata() or {}
                if "config" in md:
                    meta = json.loads(md["config"])
            except Exception:
                meta = None
            return sd, meta
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = None
        sd = ck
        if isinstance(ck, dict):
            if isinstance(ck.get("config"), dict):
                cfg = ck["config"]
            for key in ("model_state_dict", "model", "state_dict"):
                if key in ck and isinstance(ck[key], dict):
                    sd = ck[key]
                    break
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        return sd, cfg

    # -- inference ------------------------------------------------------------
    def _infer(self, stack: list[np.ndarray], camera_id: str | None = None) -> list[dict[str, Any]]:
        import torch
        iw, ih = int(self.input_size[0]), int(self.input_size[1])
        rgb = cv2.cvtColor(stack[-1], cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (iw, ih), interpolation=cv2.INTER_LINEAR)
        x = (torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1).float()
             .div(255.0).unsqueeze(0).to(self.device))
        with torch.no_grad():
            outputs = self._net(x, orig_target_sizes=torch.tensor([[iw, ih]], dtype=torch.float32, device=self.device))
        o = outputs[0]
        labels = o["labels"].cpu().numpy()
        boxes = o["boxes"].cpu().numpy()
        scores = o["scores"].cpu().numpy()
        out = []
        for lab, box, sc in zip(labels, boxes, scores):
            if float(sc) < self.conf or int(lab) not in self._ball_ids:
                continue
            out.append({"xyxy": [float(v) for v in box], "conf": float(sc), "cls": int(lab)})
        out.sort(key=lambda d: d["conf"], reverse=True)
        return out[: self.max_detections]

    def _to_detections(self, raw: Any, frame_shape: tuple[int, int]) -> list[Detection]:
        h, w = frame_shape
        iw, ih = int(self.input_size[0]), int(self.input_size[1])
        sx, sy = w / iw, h / ih
        dets: list[Detection] = []
        for item in raw or []:
            x1, y1, x2, y2 = item["xyxy"]
            x1, x2 = float(np.clip(x1 * sx, 0, w - 1)), float(np.clip(x2 * sx, 0, w - 1))
            y1, y2 = float(np.clip(y1 * sy, 0, h - 1)), float(np.clip(y2 * sy, 0, h - 1))
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            cid = int(item["cls"])
            cname = COCO_BALL_NAME if (cid == COCO_BALL_INDEX and self.num_classes > 1) else f"class_{cid}"
            if self.class_names and cname not in self.class_names:
                continue
            dets.append(Detection(cx=float((x1 + x2) / 2.0), cy=float((y1 + y2) / 2.0),
                                  w=bw, h=bh, score=float(item["conf"]), class_name=cname))
        return dets
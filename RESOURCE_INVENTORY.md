# RESOURCE_INVENTORY — Dual-Camera 3D Pickleball Ball Detection, Tracking & Trajectory Reconstruction

**Revision 2 (2026-12-28)** — corrected after the project owner's instruction that the ball-detection models for this
project are **TrackNetV3, TrackNetV4, YOLO26n, WASB-SBDT and DEIMv2**, not YOLOv8n/YOLO11n. Every resource was re-searched
(same scope as revision 1, plus the nested `Ball_Detection` model folders and their ZIP/provenance sidecars). The five
required models are now fully integrated (section 2A); `best.zip` (YOLOv8n) and `pickleball_ball_best.pt` (YOLO11n) are
kept as **optional baselines** only — nothing was deleted, overwritten or renamed.

Generated **before development** (2026-12-27) as required by the `CRITICAL: SEARCH ALL EXISTING CHAT RESOURCES` instruction.
Scope of the search: this chat's attachments, every Qoder chat-attachment folder (`%USERPROFILE%\.qoder\tmp\*\attachments`),
the Qoder workspace tree (`%USERPROFILE%\Documents\Qoder\*`), `%USERPROFILE%\Downloads`, `%USERPROFILE%\Videos`, and the
auto-memory entries for this project. Nothing in the existing projects was modified.

## 1. Named resources requested in the instruction

| Filename | Original location | File type | Model / algorithm name | Purpose | Usable? | Integration required? |
|---|---|---|---|---|---|---|
| `best.zip` | `%USERPROFILE%\Downloads\best.zip` (sha256 `95aa463c…5c0d`, 6,482,666 B; identical to `Downloads\best.pt` — same sha256) | PyTorch zip-serialised checkpoint (`PK\x03\x04` container: `best/data.pkl`, `best/data/0…358`, `best/version`, `.format_version`, `.storage_alignment`, `byteorder`, `.data/serialization_id`; 365 entries, re-measured on the shipped copy). **Not a multi-file archive** — no nested ZIP, no second model inside (recursive inspection: 1 pickle, 0 nested archives). | Ultralytics **YOLOv8n** `DetectionModel` (C2f / Bottleneck / SPPF), `nc=1`, names `{0: 'ball'}`, 3,138,003 params, 226 layers, fp16 storage. Trained from `yolov8n.pt` on `pickleball-ball-tracking-1/data.yaml`, 50 epochs, imgsz 640, batch 16, date 2026-11-15, ultralytics 8.4.213. Input: 1 RGB frame 640×640 → bbox. | Previously trained pickleball ball detector (**Detection Model 1**) | **Yes** — loads with installed ultralytics 8.4.154 on CPU (verified by loading the checkpoint this session) | **Yes** — kept as an **optional baseline** in revision 2 (the five required models are TrackNetV3, TrackNetV4, YOLO26n, WASB-SBDT, DEIMv2 — see 2A); weights copied byte-identical into `PICKLEBALL_AI/models/ball_detection/`, not deleted, overwritten or renamed |
| `pickleball_ball_best.pt` | `%USERPROFILE%\Downloads\pickleball_ball_best.pt` (sha256 `b4c75562…6326`, 5,505,882 B) | PyTorch/Ultralytics checkpoint (`.pt`) | Ultralytics **YOLO11n** `DetectionModel` (`yolo11n.yaml`, C3k2 / C2PSA), `nc=1`, names `{0: 'ball'}`, 2,604,883 params, 320 layers. Trained from `yolo11n.pt` on `pickleball-ball-tracking.v1i.yolov11/data.yaml`, 50 epochs, imgsz 640, batch 2, device cpu, date 2026-11-19, ultralytics 8.4.215. Input: 1 RGB frame 640×640 → bbox. | Previously trained pickleball ball detector (**Detection Model 2**) | **Yes** — loads with ultralytics 8.4.154 on CPU | **Yes** — kept as an **optional baseline** in revision 2 (the five required models are TrackNetV3, TrackNetV4, YOLO26n, WASB-SBDT, DEIMv2 — see 2A); weights copied byte-identical into `PICKLEBALL_AI/models/ball_detection/`, not deleted, overwritten or renamed |
| `court_line_live.py` | — **NOT FOUND** | — | — | Named in the Dec-2 brief (attachment `…12-02-<session>…\<session>….txt` line 126) as an "uploaded script". | **No — inaccessible.** No such file exists in any chat attachment folder, the workspace tree, `Downloads` or `Videos`; it was never actually attached (the Dec-2 project itself recorded this in `Pickleball-AI-GitHub\SINGLE_LINE_AI_DEVELOPMENT_REPORT.md` lines 29–30). | No (could not be retrieved). Functionality is covered by `Pickleball-AI-GitHub` live CLIs + `automation/line_detection.py` and by this project's own live display. |
| `ball_line_detection.py` | — **NOT FOUND** | — | — | Same Dec-2 brief list (line 127). | **No — inaccessible** (same reason as above; never uploaded). | No — its intended functionality (ball + line detection) is available via the detector adapters and `Pickleball-AI-GitHub\src\pickleball_ai\automation\line_detection.py`. |
| `consolidated_camera_scripts.py` | — **NOT FOUND** | — | — | Same Dec-2 brief list (line 128). | **No — inaccessible** (same reason; never uploaded). | No — camera functionality is implemented from the existing `Ball_Detection\common\camera_*` and `Pickleball-AI-GitHub\src\pickleball_ai\camera\*` modules. |
| `line_detection.py` | `%USERPROFILE%\Documents\Qoder\Pickleball-AI-GitHub\src\pickleball_ai\automation\line_detection.py` (1,325 lines) | Python module (classical CV: white-line mask → line families → court quad, numpy + OpenCV) | Court-line detection for the single-line referee system | Finds court boundary / line families in a camera view | **Yes** (part of the importable `pickleball_ai` package; untouched) | **Optional** — referenced for the court-based auto-calibration path (`calibration/auto_calibration.py`); not merged or modified |
| Chat attachment `<attachment-id>.txt` | `%USERPROFILE%\.qoder\tmp\C--Users-<user>-Documents-Qoder-2026-12-23-<session>\attachments\<attachment-id>\` | Text (569 lines) | — | This task's MASTER DEVELOPMENT PROMPT | Yes | — (specification) |
| Earlier chat attachments (8 prompt `.txt` files) | `%USERPROFILE%\.qoder\tmp\C--Users-<user>-Documents-Qoder-2026-12-02-<session>\attachments\…` (3), `…-2026-12-02-<session>\attachments\…` (3), `…-2026-12-21-<session>\attachments\…` (2) | Text | — | Earlier project briefs (referee system, Ball_Detection 5-model platform, dataset/training brief) | Yes (context only) | No |

> Search note: the only occurrences of the names `court_line_live.py`, `ball_line_detection.py`, `consolidated_camera_scripts.py`
> anywhere on disk are the brief text itself and the audit note in `SINGLE_LINE_AI_DEVELOPMENT_REPORT.md`. They are reported
> as inaccessible rather than re-requested because their functionality is covered by existing located code.

## 2A. The five ball-detection models required by this project (re-audit, 2026-12-28)

All five were located again from the resources already present in this chat's workspace (no re-upload was needed).
Each official implementation is vendored **verbatim** (unmodified) under
`PICKLEBALL_AI/models/ball_detection/<Model>/third_party/` and imported at run time; every checkpoint is copied
**byte-identical** and its SHA-256 is re-verified before loading (`detection/detection_manager.py`).

| # | Model | Official source (vendored) | Checkpoint(s) now in the project | Size / SHA-256 | Architecture (measured) | Trained on | Licence | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | **TrackNetV3** | `qaz812345/TrackNetV3` → `TrackNetV3/third_party/TrackNetV3-master/model.py` (+ `LICENSE`) | `TrackNetV3/checkpoints/best.pt` (pickleball fine-tune) · alternatives `pretrained/TrackNet_best.pt` (official badminton release), `pretrained/InpaintNet_best.pt` (trajectory inpainting, not a ball detector) | 136,209,182 B / `832a52bce354c8e8e8e7dd975298391aff0f4aa7fbfcf0a090d1e58f1d077e26` · 136,190,877 B / `df867641a02712b021f04548ff4b1208ddfdb47f629ab2094ceb978667e83b1a` · 6,264,451 B / `5749b66b8002f3ad9e0af841604004706fc796df30599e6bf01952696009688c` | official `TrackNet(in_dim=27, out_dim=8)` U-Net encoder-decoder, **11,341,000 params**, input (1,27,288,512) = median background + 8 frames, 8 sigmoid heatmaps 288×512, current frame = last slot, official threshold 0.5 | pickleball fine-tune (cloud Tesla T4 run 2026-12-22, 5 of 10 epochs completed, best val_loss 5.899e-05, initialised from the official badminton checkpoint); the badminton alternative is **not** pickleball-trained | MIT (c) 2024 qaz812345 — code + released checkpoints | **Integrated and runnable** (heatmap model) |
| 2 | **TrackNetV4** | `AR4152/TrackNetV4` (official **TensorFlow**, clone URL in the vendored README) → `TrackNetV4/third_party/TrackNetV4-main/` (+ `LICENSE`, `docs/RESULT.md`); PyTorch port preserved at `TrackNetV4/model/architecture.py` | `TrackNetV4/checkpoints/best.pt` + `best.pt.provenance.json` — **a smoke artifact, not a trained detector** (see 2B) | 136,146,169 B / `db0cd667624f74509901cc9180e9e21db74d7dbe69bf88bd5747e1fb905707a1` | official architecture: TrackNetV2-style U-Net + `MotionPromptLayer` + `FusionLayerTypeA/B`, 9-channel 3-frame input (1,9,288,512) → 3 sigmoid heatmaps; the preserved port measures **11,334,149 params** and the checkpoint loads into it with `strict=True` | **nothing usable** — produced by this project's own `training/train.py` as a 1-epoch / 8-sample / CPU smoke test (2026-12-26, best val_loss 0.16119540482759476); the official repository publishes no weights | MIT (c) 2025 TrackNetV4 — **code only** | **Available but NOT functional as a detector** — its output is measured to be input-independent (max deviation 0.0066 across real/black/white/noise inputs, peak 0.4946 < the 0.5 threshold), so it returns zero detections. See 2B |
| 3 | **YOLO26n** | Ultralytics (`yolo26n.yaml`, installed `ultralytics 8.4.154`) | `YOLO26n/checkpoints/best.pt` (pickleball fine-tune) · alternative `pretrained/yolo26n.pt` (official COCO release) | 5,363,525 B / `b56ffb7f00ac8386ab04ba1e6c8910c4a3c9e21703383b11facf2feb60313012` · 5,544,453 B / `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` | `DetectionModel`, 640×640; fine-tuned = **2,504,190 params**, 1 class whose stored name is `item` (hence `classes: []` = accept every class); COCO = **2,572,280 params**, 80 classes, ball = class 32 `sports ball` | pickleball fine-tune (cloud Tesla T4 run 2026-12-21, 60 epochs requested, imgsz 640, lr0 0.01, batch 16, from `yolo26n.pt`); the COCO alternative is **not** pickleball-trained | AGPL-3.0 (Ultralytics code and YOLO26 weights) | **Integrated and runnable** (bbox model) |
| 4 | **WASB-SBDT** | `nttcom/WASB-SBDT` → `WASB_SBDT/third_party/WASB-SBDT-main/` (`src/models/hrnet.py`, `src/configs/model/wasb.yaml`, `LICENSE.md`, `MODEL_ZOO.md`) | `WASB_SBDT/pretrained/wasb_{badminton,basketball,soccer,tennis,volleyball}_best.pth.tar` — all five official sport weights | 6,102,633 B each / badminton `2856e3712560afac2be340303b7ff0195894bdfdfd963dcb61df7c284d4b93c8`, basketball `8d1ba9870d0a6ab37b06ab82bed593c6c09133e713810bac475d0c000bb7e948`, soccer `d0369572807c2baf751880d6cdf3cce9fc6283fa8d153f18af6baf4e64d2646c`, tennis `9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb`, volleyball `26a4e383bfae3216efacf1c6d89107512d580a84fbe125364e72f1cce558a048` | official `HRNet` + `wasb.yaml`, **1,481,427 params**, 3 frames → (1,9,288,512) frame-major → 3 heatmaps 288×512, ImageNet normalisation, uniform affine scale `512/max(h,w)` centred | badminton / basketball / soccer / tennis / volleyball (official MODEL_ZOO) — **none is pickleball-trained**. The project default is **badminton**: it was the only sport checkpoint that produced detections on the recorded pickleball clip (basketball, the official "closest ball" default, produced none) | MIT (c) 2023 NTT Communications Corporation — code + released weights | **Integrated and runnable** (heatmap model) |
| 5 | **DEIMv2** | `Intellindust/DEIMv2` → `DEIMv2/third_party/DEIMv2-main/` (official `engine/` package, imported via `sys.path`) | `DEIMv2/pretrained/DEIMv2_HGNetv2_ATTO_COCO/{model.safetensors, config.json}` (HuggingFace release) · alternative `training/pretrained_init/DEIMv2_HGNetv2_ATTO_COCO_torch.pth` | 2,120,688 B / `774dd877ef7b90e10d4136f31555f34627a62dc00a0d6908d9b1a48574002730` · 2,232,916 B / `1d7009deb22e1e4e36c0ef85df737b9d9ec28ee46b719a91193b28a6f142430d` | HGNetv2-Atto backbone + LiteEncoder + DEIMTransformer + `PostProcessor` (the official wrapper also supports a `DINOv3STAs` backbone and a `HybridEncoder`/`DFINETransformer` variant; the ATTO config uses HGNetv2 + LiteEncoder), **508,985 params**, 300 queries, input 320×320 (`eval_spatial_size`), /255 only, COCO ball = class 32 `sports ball`, official default confidence 0.4 | MS COCO 2017 (80 generic classes) — **not pickleball-trained** | Custom **NON-COMMERCIAL** licence (c) 2026 INTELLINDUST INFORMATION TECHNOLOGY (SHENZHEN) CO., LTD. — "No rights are granted for Commercial Use." | **Integrated and runnable** (bbox model); extra deps `torchvision, safetensors, huggingface_hub, faster_coco_eval, tensorboard` → `requirements-extras.txt` |

Nothing was retrained: every model that already has a usable checkpoint is used as-is (instruction 8), and none of the
five was replaced by an unrelated YOLO model (instruction 9). Total preserved model assets:
**486,271,476 bytes (≈463.7 MiB) under `PICKLEBALL_AI/models/`**, all five official implementations vendored
verbatim plus every checkpoint byte-identical to its source (of which 136,146,169 B is the TrackNetV4 smoke
checkpoint documented in section 2B).

### 2B. TrackNetV4 — exhaustive checkpoint search, and what was found

The official repository publishes no weights, so the missing-file report was re-run against every
project directory, archive and previous workspace reachable from this chat's resources:

| Searched | Result |
|---|---|
| project `models/ball_detection/TrackNetV4/{checkpoints,pretrained,results}` | only `.gitkeep` placeholders |
| earlier project `Ball_Detection/models/TrackNetV4/{checkpoints,pretrained,results}` | only `.gitkeep` placeholders |
| `cloud/dist/TrackNetV4_Training.zip` (8 entries) → nested `bundle/Ball_Detection_TrackNetV4_bundle.zip` (19,548 entries) | **0 weight-like files** |
| every `*.pt / *.pth / *.h5 / *.keras / *.ckpt / *.safetensors` in the workspace (77 files) | TrackNetV4 weights found **only** under `_build/kaggle_work/` |
| `_build/kaggle_work/smoke/tnv4_orig/models/TrackNetV4/checkpoints/` | `tracknetv4_scratch_20261226_183859_best.pt` and `_last.pt` (136,146,169 B each) + `.provenance.json` + `logs/tracknetv4_scratch_20261226_183859.jsonl` |
| `_build/kaggle_work/test/tnv4_work/pkg/models/TrackNetV4/checkpoints/` | `tracknetv4_scratch_20261226_192121_best.pt` and `_last.pt` (same size) |

The first run's `_best.pt` was copied **byte-identical** into
`models/ball_detection/TrackNetV4/checkpoints/best.pt` (sha256 `db0cd667…07a1`) together with its
provenance file. No weights were created, converted, renamed, truncated or fabricated, and no
original asset was moved or overwritten.

What that checkpoint is, measured:

```
origin         : this project's own training/train.py, run as an end-to-end smoke test of the
                 Kaggle TrackNetV4 training package (2026-12-26 18:40:56)
training run   : method=scratch, epochs=1, batch_size=2, optimizer=adadelta lr=1.0, device=cpu,
                 seed=13, max_samples=8  ->  8 training + 8 validation annotated pickleball samples
                 params total=11,334,149 trainable=11,334,149 frozen=0; epoch 1 took 115.1 s
losses         : train_loss 0.19151683524250984, val_loss 0.16119540482759476
                 (a second run of the same script reached val_loss 0.16272623650729656)
parameters     : 11,334,149 - an exact match for the preserved PyTorch port; loads with strict=True
weights health : 123 tensors, none all-zero, magnitudes consistent with the port
                 (so this is a training collapse, not a corrupted export)
measured output: INPUT-INDEPENDENT. Across a real recorded frame, an all-black frame, an all-white
                 frame and uniform noise the 3 heatmaps stay at ~0.489 (std ~0.003); the largest
                 deviation between any two inputs is 0.0066 and the peak (0.4946) is below the
                 adapter's 0.5 threshold -> zero detections on any input.
```

So the checkpoint **does** fix the "missing TrackNetV4 file" problem: the architecture, the PyTorch
port and the training path are all proven to work end to end, and `TrackNetV4_OCSORT` now runs
instead of stopping with a missing-file report. It does **not** make TrackNetV4 a working detector.
`checkpoint_kind: "SMOKE ARTIFACT"` and `known_limitation` are therefore printed by `--list-models`,
`--verify-weights`, the pipeline's `[init]` line and `info()`, and every TrackNetV4 number in the
reports is labelled a smoke-test result. A functional TrackNetV4 still requires a proper fine-tune
on annotated pickleball data (GPU, explicit approval) — that was NOT done in this revision.

### 2C. Optional baselines (kept, not primary)

`best.zip` → `models/ball_detection/best.zip` (Ultralytics **YOLOv8n**, `{0:'ball'}`, 3,138,003 params,
6,482,666 B, sha256 `95aa463c4160264183a4b2ddbc0c8b2a46d3bca749558ef0e2c6b528b9b45c0d`) and
`pickleball_ball_best.pt` → `models/ball_detection/pickleball_ball_best.pt` (Ultralytics **YOLO11n**,
`{0:'ball'}`, 2,604,883 params, 5,505,882 B, sha256 `b4c755620b78a91701c6b5d080ed19ebb6316f82ee43633e55da87e46b8c6326`)
remain registered as `yolov8n_ball` / `yolo11n_ball` with `role: optional baseline`. They are still useful as fast
bbox references in the comparison table, and their combos/launchers from the previous revision are unchanged.

## 2. Ball-detection models and checkpoints (complete list of what was found)

| Filename | Original location | File type | Model / algorithm name | Purpose | Usable? | Integration required? |
|---|---|---|---|---|---|---|
| `best.pt` | `%USERPROFILE%\Downloads\best.pt` | Ultralytics `.pt` | YOLOv8n `DetectionModel`, `{0:'ball'}` — identical to `best.zip` (same sha256) | Duplicate copy of the optional baseline `yolov8n_ball` | Yes | No (the `.zip` copy is canonical) |
| `pickleball_players_best.pt` | `%USERPROFILE%\Downloads\pickleball_players_best.pt` (5,482,074 B, sha `20c21e82…a357`) | Ultralytics `.pt` | YOLO11n, `{0:'players'}` (2026-11-19) | Person/player detector from the same training session — **not a ball model** | Yes (loads) | No — out of scope (ball detection only) |
| `pickleball_yolov8n.pt` (identical: `pickleball_yolov8n_broadcast.pt`, `runs/pickleball_v1/weights/best.pt`; variants `_ft2.pt`, `pre-restore-20261202.pt`) | `%USERPROFILE%\Documents\Qoder\Pickleball-AI-GitHub\models\`, `runs\pickleball_v1\weights\`, also `…\2026-12-02\<session>\pickleball-detector\models\` | Ultralytics `.pt` | YOLOv8n, `{0:'item'}` (deployment, 3,011,043 params, 2026-12-02); `_ft2` = `{0:'pickleball'}` | Deployment weights of the court-line referee system (must stay untouched) | Yes | No — referee system's own weights, not modified |
| `yolov8n.pt`, `yolov8n-seg.pt` | `Pickleball-AI-GitHub\models\pretrained\`, `experiments\court_seg_runs\pretrained\` | Ultralytics `.pt` | COCO base models | Pretrained bases, not ball models | Yes | No |
| `teachers/pickleball-12s.pt`, `pickleball-person-yolov8n.pt` | `Pickleball-AI-GitHub\models\teachers\`, `pickleball-detector\models\teachers\` | `.pt` | Teacher models (ball / person) | Distillation teachers | Yes | No |
| Court experiment weights (`pickleball_court_12kp_pranav_best.pt`, `…_small.pt`, `pickleball_court_yolov8pose_best.pt`, `tennis_court_detector_original.pth`, `tennis_keypoints_model.pth`, `yolov8n_seg_court_20261203/weights/{best,last}.pt`) | `Pickleball-AI-GitHub\experiments\court_model_survey\weights\`, `experiments\court_seg_runs\…` | `.pt` / `.pth` | Court detection / segmentation experiments | Court-line experiments (not ball detectors) | Yes | No |
| `best.pt` (YOLO26n) | `%USERPROFILE%\Documents\Qoder\2026-12-21\<session>\Ball_Detection\models\YOLO26n\checkpoints\best.pt` | Ultralytics `.pt` | **YOLO26n** (`yolo26n.yaml`), `nc=1`, `{0:'item'}`, 2,504,190 params, 60 epochs, imgsz 640, 2026-12-21, ultralytics 8.4.154 | Earlier cloud-trained ball detector of the `Ball_Detection` 5-model project | Yes | **Yes — required model 3** (section 2A); copied byte-identical into `PICKLEBALL_AI/models/ball_detection/YOLO26n/` |
| `yolo26n.pt` | `Ball_Detection\models\YOLO26n\pretrained\`, `%USERPROFILE%\yolo26n.pt` | `.pt` | COCO 80-class YOLO26n base (2,572,280 params) | Pretrained base / fine-tune initialisation | Yes | **Yes — kept as the COCO alternative** of required model 3 (`pretrained/yolo26n.pt`) |
| `TrackNetV3/checkpoints/best.pt` (+ `.provenance.json`) and `pretrained/TrackNet_best.pt`, `InpaintNet_best.pt` | `Ball_Detection\models\TrackNetV3\` | PyTorch state-dict checkpoint | TrackNetV3 (8-frame heatmap, 512×288); `best.pt` = pickleball fine-tune (cloud run 2026-12-22, provenance `trained_on: pickleball`, init badminton TrackNet) | Earlier 5-model project's ball tracker | Yes | **Yes — required model 1** (section 2A); all three weights + the official `model.py` copied byte-identical |
| WASB-SBDT weights `wasb_{badminton,basketball,soccer,tennis,volleyball}_best.pth.tar` | `Ball_Detection\models\WASB_SBDT\pretrained\` | `.pth.tar` | WASB-SBDT (3-frame heatmap); other-sport pretrained only | Earlier project / Kaggle packages | Yes | **Yes — required model 4** (section 2A); all five sport weights + official `hrnet.py`/`wasb.yaml` copied |
| DEIMv2 `model.safetensors`, `…_torch.pth` | `Ball_Detection\models\DEIMv2\pretrained\DEIMv2_HGNetv2_ATTO_COCO\`, `training\pretrained_init\` | safetensors / `.pth` | DEIMv2 HGNetv2-ATTO (COCO pretrained) | Earlier project / Kaggle packages | Yes | **Yes — required model 5** (section 2A); weights + config + official engine copied |
| `TrackNetV4` checkpoints | `Ball_Detection\models\TrackNetV4\checkpoints\` (empty) → **found instead** under `_build\kaggle_work\smoke\tnv4_orig\models\TrackNetV4\checkpoints\` (section 2B) | `.pt` (136,146,169 B) | TrackNetV4 | This project's own `training/train.py` smoke run (1 epoch / 8 samples / CPU) | **Yes — the file exists and loads**, but it is not a trained detector | **Yes — required model 2** (section 2A); copied byte-identical with its `.provenance.json` and labelled `SMOKE ARTIFACT` everywhere (adapter, registry, CLI, pipeline init, manifest, model card) |
| `best_model.pt` / `last_checkpoint.pt` (PIDNet-S) | `%USERPROFILE%\Downloads\PIDNet_Results-20261224T063440Z-1-001   model1.zip` → `PIDNet_Results/checkpoints/` (93 MB each) + `evaluation/evaluation_report.json`, `metrics.csv`, `logs/training.log` | Kaggle output ZIP | **PIDNet-S** 6-class pickleball court segmentation (Baseline, Sideline, Kitchen line, Centerline, Court surface, Background), input 512×288, test mIoU 0.8447 (report `created_at 2026-12-24 06:23:43`) | Court-line segmentation model (court detection for calibration) | Yes (weights present; inference code is *not* in the ZIP) | No — optional future court-segmentation path; classical court detector is used instead |

## 3. Tracking, camera, calibration and evaluation code located

| Filename | Original location | File type | Model / algorithm name | Purpose | Usable? | Integration required? |
|---|---|---|---|---|---|---|
| `common/camera_adapters/{base,opencv_local,media_file,network,synthetic,gopro_sdk,gopro_wifp,registry}.py` | `%USERPROFILE%\Documents\Qoder\2026-12-21\<session>\Ball_Detection\common\` | Python package | Camera transports: OpenCV DirectShow/MSMF (UVC: GoPro USB Webcam mode, HDMI capture, webcam), file, network, synthetic; **GoPro SDK** (`open_gopro`) and **GoPro WiFP** adapters are explicit availability gates only (not verified on hardware) | Camera abstraction + GoPro transport knowledge | Yes | **Yes (adapt)** — `camera/camera_manager.py`, `camera/camera_detection.py` follow these conventions; GoPro support = UVC "GoPro Webcam" via OpenCV, SDK/WiFi documented as optional & unverified |
| `common/camera_manager/{manager,stream,sync,events}.py` | `Ball_Detection\common\camera_manager\` | Python package | Threaded capture streams, timestamp pairing sync, events | Dual-camera capture & sync | Yes | **Yes (adapt)** — `camera/camera_manager.py`, `camera/camera_sync.py` |
| `common/camera_discovery/{finder,scanner}.py`, `common/camera_registry/loader.py` | `Ball_Detection\common\` | Python package | Device enumeration + compatibility registry | Camera detection | Yes | **Yes (adapt)** — `camera/camera_detection.py` |
| `common/inference/{base,factory,runner,result,weights}.py`, `common/evaluation/{metrics,report,runner}.py`, `common/utilities/system_info.py`, `common/video_processing/{frames,overlay}.py` | `Ball_Detection\common\` | Python package | Inference wrapper, evaluation metrics, psutil system info, overlay helpers | Reference / adaptation | Yes | Partial (ideas reused; code written for this project's detector/tracker interfaces) |
| `camera/{camera_manager,video_capture,feed_validation,frame_synchronizer}.py`, `automation/{sync,cameras,camera_selection}.py` | `Pickleball-AI-GitHub\src\pickleball_ai\` | Python package | Two-camera manager, timestamp-based frame pairing (`FrameSynchronizer`, 80 lines), feed validation | Dual-camera sync in the referee system | Yes | **Yes (adapt)** — timestamp pairing semantics for `camera/camera_sync.py` |
| `calibration/{camera_calibration,court_calibration,auto_calibration,segmentation_calibration}.py`, `geometry/{triangulation,stereo_contact,court_geometry,perspective_transform,contact_point_estimator,monocular_contact}.py`, `detection/court_boundary_detector.py`, `segmentation/court_line_segmenter.py`, `tools/calibrate_intrinsics.py`, `tools/calibrate_court.py`, `tools/extract_camera_pair.py` | `Pickleball-AI-GitHub\src\pickleball_ai\`, `tools\` | Python package | Court geometry (20×44 ft, 2 in lines, kitchen), court-plane homography, intrinsics, two-view geometry, court boundary detection | Calibration / triangulation building blocks | Yes | **Yes (adapt)** — `calibration/camera_calibration.py`, `stereo_calibration.py`, `auto_calibration.py`, `trajectory/triangulation.py`; court model constants reused |
| `tracking/{ball_tracker,bounce_detector,bounce_phases}.py` | `Pickleball-AI-GitHub\src\pickleball_ai\tracking\` | Python package | Single-ball Kalman tracker with coasting + two-tier confidence; bounce detection | Existing monocular tracker (referee system) | Yes | No — reference only; this project implements OC-SORT / ByteTrack / UKF adapters |
| OC-SORT / ByteTrack / UKF / MonoTrack / SynthNet implementations in the workspace | — **NONE FOUND** | — | — | — | — | **Implement from the papers** (OC-SORT: Cao et al., CVPR 2023, official repo MIT; ByteTrack: Zhang et al., ECCV 2022, official repo Apache-2.0; UKF: Julier & Uhlmann / Wan & van der Merwe, standard algorithm). Grep hits for `monotrack` are only WASB-SBDT's internal `third_party/WASB-SBDT-main/src/models/monotrack.py` (a WASB-SBDT sub-module, unrelated to the MonoTrack paper). |
| `ultralytics.trackers` (`byte_tracker.py`, `oc_sort.py`, `bot_sort.py`, …) | Installed site-packages (`ultralytics 8.4.154`) | Python package | Vendorised trackers inside Ultralytics | Upstream reference only | Present but **AGPL-3.0**; importing `ultralytics.trackers` also auto-installed `lap 0.5.14` during this inspection | No — not imported; clean implementations written instead |
| **MonoTrack** (external, investigated online) | `https://github.com/jhwang7628/monotrack` (CVPRW 2022, Liu et al., badminton) | External repo | End-to-end monocular 3D badminton system: court detection + MMPose/MMDet pose + modified TrackNet + HitNet (needs their dataset + training) | 3D trajectory reconstruction from monocular broadcast video | **No** — no pretrained weights released; README requires dataset prep + HitNet training; depends on MMPose/MMDet; licence NOASSERTION ("Other") | **Adapter only** (`tracking/monotrack/`) — reports `unavailable` with the reasons; no pretrained weights invented |
| **SynthNet** (external, investigated online) | `https://github.com/flexfalk/3DTennisBallTrajectory` (MMSports 2024, Ertner et al., tennis) | External repo (README: `src/`, `Utils/` only) | GRU hit/bounce segmentation + FC network reconstructing 3D trajectory from synthetic training data (tennis) | Monocular 3D ball trajectory | **No** — no weights or trained models published; tennis-specific; would need synthetic pickleball data generation + training | **Adapter only** (`tracking/synthnet/`) — reports `unavailable` with the reasons |

## 4. Datasets, test fixtures and videos

| Filename | Original location | File type | Model / algorithm name | Purpose | Usable? | Integration required? |
|---|---|---|---|---|---|---|
| `datasets/{processed,annotations,splits,raw,quality}` — 4,750 clips, 9,944 annotated frames | `Ball_Detection\datasets\` | Canonical dataset store (frames + JSON annotations; auto-generated pseudo-labels) | — | Ball-detection dataset (training not needed in this phase) | Yes | No |
| `synthetic_validation\datasets` | `Ball_Detection\synthetic_validation\` | Synthetic dataset store | — | Earlier synthetic validation | Yes | No |
| `data\synthetic\dual\{camera1.mp4,camera2.mp4,intrinsics_camera1.json,intrinsics_camera2.json,calibration_camera1.json,calibration_camera2.json,ground_truth.json}` | `Pickleball-AI-GitHub\data\synthetic\dual\` | Synthetic dual-camera fixture: 2 × 960×540, 30 fps, 111 frames; camera poses (ft), exact ball visibility, 3 bounces | — | Existing synthetic dual-camera fixture | Yes | **Yes (test)** — used as an additional synthetic stereo test clip pair |
| `data\synthetic\single_line\*`, `data\court_lines\*` | `Pickleball-AI-GitHub\data\` | Synthetic data / court-line datasets | — | Earlier referee datasets | Yes | No |
| `data\public\good_pickleball\videos\{demo,demo1,demo2}.mp4` | `%USERPROFILE%\Documents\Qoder\2026-12-02\<session>\pickleball-detector\data\public\` | Real recorded clip (monocular, no labels) | — | Public real pickleball clips | Yes | **Yes (test)** — real-footage monocular test |
| `data/public` in `Pickleball-AI-GitHub` | `Pickleball-AI-GitHub\data\public\` | **empty** | — | Clips referenced by `FINAL_SYSTEM_STATUS.md` | **No — missing** (the files live only in the Dec-2 project path above) | No |
| Recorded pickleball videos: `istockphoto-1253263447-640_adpp_is.mp4` (768×432, 30 fps, 394 f), `istockphoto-1255754954-640_adpp_is.mp4` (768×432, 30 fps, 899 f), `189681-886028714_small.mp4` (960×540, 30 fps, 216 f), `26799-359604172_small.mp4` (1920×1080, 30 fps, 600 f), `3189045-hd_1920_1080_25fps.mp4`, `7626887-hd_1920_1080_25fps.mp4`, `8941277-hd_1080_1920_25fps.mp4` (vertical), `Untitled.mp4` (1920×1080, 60 fps, 300 f), plus larger UHD clips | `%USERPROFILE%\Downloads\` | MP4 (some labelled "pickleball" by filename only — content not verified) | — | Real-footage recorded-video testing (monocular) | Yes (decodable by OpenCV) | **Yes (test)** — recorded-video test where a pickleball is actually visible |
| `Pickleball-AI-GitHub\output\dev_dual\dual_view.mp4` etc. | `Pickleball-AI-GitHub\output\` | Prior outputs (render of synthetic dual fixture etc.) | — | Reference | Yes | No |
| `Pickleball_AI_Hardware_Procurement.xlsx` | `%USERPROFILE%\Downloads\` | Spreadsheet | — | Hardware procurement (GoPro etc.) | Yes | No |

## 5. Earlier projects (context; not modified)

| Project | Location | What it is | Relation to this build |
|---|---|---|---|
| `Pickleball-AI-GitHub` | `%USERPROFILE%\Documents\Qoder\Pickleball-AI-GitHub\` | Two-camera single-line referee system (ball trajectory → bounce → IN/OUT), `src/pickleball_ai/{automation,calibration,camera,detection,tracking,geometry,decision,evidence,evaluation,segmentation,processing}`, `live_dual_cli.py`, `run_live_dual.py`, configs, tests | Source of reusable camera/sync/calibration/geometry/court modules and the synthetic dual fixture. **Read-only reuse.** |
| `Ball_Detection` | `%USERPROFILE%\Documents\Qoder\2026-12-21\<session>\Ball_Detection\` | Five independent ball-detection apps (TrackNetV3, TrackNetV4, YOLO26n, WASB-SBDT, DEIMv2) with shared `common/` (camera adapters incl. GoPro gates, camera manager/sync, discovery, dataset manager, evaluation, inference, GUI), datasets, results, `cloud/` packages | Source of reusable camera/GoPro/sync/evaluation conventions. **Read-only reuse.** |
| `pickleball-detector` | `%USERPROFILE%\Documents\Qoder\2026-12-02\<session>\pickleball-detector\` | Earlier monocular ball-line referee prototype (its `src/pickleball_ai` is the ancestor of `Pickleball-AI-GitHub`); holds the real public clips | Real recorded clips for testing |
| Kaggle-ready training packages (`_build/kaggle_work`) | workspace `_build\kaggle_work\`, release v2.0.0 on GitHub | Prior phase deliverables (WASB-SBDT / DEIMv2 / TrackNetV4 Kaggle packages) | Packages themselves untouched (read-only), **but their `TrackNetV4` smoke checkpoint was copied out** — it is the only TrackNetV4 checkpoint that exists anywhere (section 2B). No other file from `_build` is used by this build |
| Qoder auto-memory (`project-camera-topology.md`, `pickleball-*.md`) | `%USERPROFILE%\.qoder\projects\…\memory\` | Host camera topology: DirectShow indexes 0/1 = e2eSoft iVCam (virtual), 2 = HP TrueVision built-in, 3 = idle iVCam placeholder | Re-verified during camera tests |

## 6. Runtime environment found on this host (for the inventory's "usable?" column)

* Python 3.13.3 at `%USERPROFILE%\AppData\Local\Programs\Python\Python313\python.exe`; `torch 2.10.0+cpu` (no CUDA), `ultralytics 8.4.154`, `opencv 5.0.0`, `numpy 2.4.1`, `scipy 1.17.0`, `psutil`, `PyYAML`, `Pillow`, `matplotlib`, `pandas`, `scikit-learn`, `tkinter`.
* **Not installed:** `open_gopro` (GoPro USB control SDK), `gopro_wifi` (WiFi Webcam), `filterpy`. (`lap 0.5.14` was auto-installed by `ultralytics` when its `trackers` subpackage was imported during this inspection; it is not required by this project.)
* **No NVIDIA GPU** → CPU-only inference (the master prompt's target: Intel Core i5 12th gen, 8 GB RAM, Windows).
* **No physical GoPro camera attached** → GoPro camera paths can only be verified as far as device enumeration and code paths; real GoPro streaming is **not** claimed as tested.

## 7. Conclusions drawn from the inventory (reuse decisions)

1. **The ball-detection models required by this project are the five of section 2A** — TrackNetV3, TrackNetV4, YOLO26n,
   WASB-SBDT and DEIMv2. All five are registered, vendored and runnable. Four have usable checkpoints; the fifth
   (TrackNetV4) has a checkpoint file that an exhaustive search of every project directory, archive and previous
   workspace did find (section 2B) — it is this project's own 1-epoch/8-sample CPU **smoke artifact**, so it is
   integrated and labelled `SMOKE ARTIFACT` everywhere instead of being passed off as a trained detector. Nothing
   was retrained (instruction 8), no model was substituted (instruction 9), and no weights were fabricated.
   `best.zip` (YOLOv8n) and `pickleball_ball_best.pt` (YOLO11n) — the two models revision 1 of this inventory
   wrongly treated as the primary detectors — are kept as **optional baselines** (`role: optional baseline`)
   because they are still useful as fast bbox references; they were not deleted or overwritten.
2. **Integration is config-driven, never hardcoded**: `detection/detection_manager.py` holds one registry entry per
   model (id, display name, original filename, checkpoint path, architecture, SHA-256, output kind, licence,
   availability, alternatives). `config/combos/<Model>_<Tracker>.yaml` selects a model + tracker, and
   `tests/<Model>_<Tracker>.bat` launches it. Non-Ultralytics models share `detection/nn_base.py`
   (`NeuralDetectorBase`), which keeps the official architecture code untouched and reports whether a bounding box is
   predicted by the network or synthesised from a heatmap centre.
3. **No OC-SORT / ByteTrack / UKF code existed** → implemented in this project (clean implementations; Hungarian assignment via `scipy.optimize.linear_sum_assignment`).
4. **MonoTrack / SynthNet**: implementations are external, no pretrained weights are published, and both target other sports (badminton / tennis) → integration adapters exist and honestly report `UNAVAILABLE — missing pretrained weights`; the `.bat` files for those combinations run an availability check and explain what training/fine-tuning would be required.
5. **Camera / GoPro**: reuse the GoPro-as-UVC-webcam discovery logic (GoPro USB Webcam mode → DirectShow "GoPro Webcam" device; HDMI capture dongle as alternative); GoPro SDK / WiFP control is optional, not installed and documented as unverified on hardware.
6. **Synchronization**: adapt the timestamp-based pairing approach (`FrameSynchronizer`) with dropped-frame accounting; document the limits of software sync on USB webcams.
7. **Calibration / 3D**: reuse the 20×44 ft court model and two-view geometry; implement chessboard intrinsics/stereo calibration + court-based auto-calibration (homography → pose with assumed intrinsics); triangulation with reprojection error + confidence. State plainly that accurate 3D requires a valid calibration (chessboard pairs or measured court geometry) and a physical test with real stereo cameras was not possible here.
8. **Licences that restrict usage** (see `LICENSES.md`): DEIMv2 is **non-commercial only** (INTELLINDUST); the Ultralytics
   models (YOLO26n, YOLOv8n, YOLO11n) are **AGPL-3.0**; TrackNetV3, TrackNetV4 and WASB-SBDT are MIT. DEIMv2 also needs
   five extra open-source packages (`requirements-extras.txt`), which its launcher installs when missing.
   `tensorboard` is among them because the vendored official engine imports `torch.utils.tensorboard`
   at module level and neither torch nor ultralytics declares that package.
9. **Tests**: synthetic calibrated dual-camera video pairs (generated by this project's tool, and the existing `Pickleball-AI-GitHub\data\synthetic\dual` fixture) for 3D metrics; the real recorded clip
   (`tests/fixtures/recorded/demo.mp4`, 387 frames) for monocular detection/tracking/performance metrics of **every**
   registered model under identical tracker conditions; host camera enumeration for the camera layer. Real GoPro hardware remains untested.

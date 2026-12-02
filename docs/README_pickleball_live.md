# Pickleball Live Detection

Real-time Pickleball ball detection from a laptop webcam, an external USB camera,
or a video file. Frames are captured in a background thread, YOLO inference runs
in a second thread, and the UI keeps drawing at camera speed while detections are
overlaid with confidence, centre coordinates and live FPS counters.

## Deliverables

| Item | Path |
| --- | --- |
| Trained YOLO model (single class `pickleball`) | `models/pickleball_yolov8n.pt` |
| Live application source | `src/pickleball_live/` |
| One-command launcher | `run_live.py` |
| Dataset / training / benchmark tools | `tools/` |
| Offline test suite | `tests/test_pipeline.py` |
| UI layout preview | `docs/screenshots/ui_layout_preview.jpg` |

## Tested environment

* Windows 10 (10.0.26300), Intel Core i5-1235U, CPU-only (no CUDA).
* Python 3.13.3, torch 2.10.0+cpu, ultralytics 8.4.154, OpenCV 5.0.0.
* Built-in camera detected as index **0**, 1280x720, DirectShow backend.
* Python 3.9+ is supported by the code; GPU is used automatically when available.

## Install

```bash
pip install -r requirements.txt
# or, to get the `pickleball-live` command:
pip install -e .
```

The model file is already in `models/`. No Internet access is required at run time.

## Find the right camera

```bash
python run_live.py --list-cameras
```

Example output on the test machine:

```
Probing camera indexes 0..6 ...
  [0] 1280x720 backend=DSHOW
```

If your USB camera is not listed, close other apps that may hold it (Teams, Zoom,
browser tabs), try another cable/port, or force a backend:

```bash
python run_live.py --list-cameras --backend msmf
```

## Run the live application

```bash
# Built-in camera, 1280x720
python run_live.py

# External USB camera at index 1
python run_live.py --camera 1

# Lower resolution for maximum frame rate
python run_live.py --camera 0 --resolution 640x480 --conf 0.35

# Video file instead of a camera
python run_live.py --camera path/to/clip.mp4

# Record the annotated stream while running a camera
python run_live.py --camera 0 --out-video runs/session.mp4
```

After `pip install -e .` the same options work through `pickleball-live`.

### On-screen information

* Detection status: `PICKLEBALL DETECTED` / `BALL NOT DETECTED` (plus
  `CAMERA STOPPED`, `CAMERA DISCONNECTED`, `CAMERA ERROR`, `END OF VIDEO`).
* Green box around every detected Pickleball, label with confidence.
* Red centre dot/crosshair and `(x, y)` pixel centre for each detection.
* `FPS` = frames actually processed by YOLO per second, with mean inference time.
* `Display FPS` = new camera frames shown per second; `Capture FPS` = frames
  delivered by the camera. Both are measured, never estimated.
* Camera index, actual capture resolution, model file, confidence threshold,
  number of Pickleballs in the current frame.

### Controls

| Control | Keyboard | Action |
| --- | --- | --- |
| START / STOP CAMERA | `SPACE` | Open or release the camera |
| CAMERA n | `C` or `N` | Try the next camera index (invalid indexes are skipped) |
| CAMERA LIST | `O` | Pick an index from a small dialog |
| Resolution button | `R` | Cycle 320x240, 640x480, 854x480, 1280x720, 1920x1080 |
| CONF - / CONF + | `-` / `+` | Confidence threshold in 0.05 steps (0.05-0.95) |
| Save snapshot | `P` | Write the annotated frame to `snapshots/` |
| Help | `H` | Toggle the key legend |
| Fullscreen | `F` | Toggle the window |
| EXIT | `Q` / `ESC` | Stop and close |

All buttons are clickable in the window; the keyboard shortcuts are optional.

### Command-line options

| Option | Default | Meaning |
| --- | --- | --- |
| `--model` | `models/pickleball_yolov8n.pt` | Trained weights |
| `--camera` | `0` | Camera index or video/image path |
| `--resolution` | `1280x720` | Requested capture size |
| `--conf` | `0.35` | Confidence threshold |
| `--iou` | `0.45` | NMS IoU |
| `--imgsz` | `512` | Inference size |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, `0`, ... |
| `--backend` | `auto` | `auto`, `dshow`, `msmf`, `any`, ... |
| `--headless` | off | No window; validate on video/images and optionally record |
| `--max-frames` | `0` | Stop after N processed frames (headless) |
| `--out-video` | none | Record the annotated stream to MP4 |
| `--loop` | off | Loop a video-file source |
| `--no-auto-start` | off | Open the window without opening the camera |
| `--list-cameras` | off | Probe indexes 0..N and exit |
| `--max-camera-index` | `6` | Highest index offered by the selector |

## Robustness and failure handling

* On Windows each camera open tries **DirectShow -> Media Foundation -> any**,
  which covers most built-in and USB cameras; `--backend` forces one.
* Opening an index that does not exist shows `CAMERA UNAVAILABLE` with the
  driver error instead of crashing. `C` cycles past invalid indexes automatically.
* If a USB camera is unplugged during a session, the capture thread reports
  `CAMERA DISCONNECTED` and retries every 2 s; re-plugging resumes without
  restarting the application.
* If a requested resolution is not supported, the driver's actual size is shown
  in the HUD and the previous working format is restored when necessary.
* Inference never runs on the UI thread: a slow frame is dropped in favour of the
  newest one, so window controls and video stay responsive.

## Performance

Measured on the test machine (Intel i5-1235U, CPU-only, torch 2.10.0+cpu) with
`tools/benchmark.py`, 30 timed runs after 3 warm-ups. `throughput` is
`1000 / mean_latency` for a single inference stream, i.e. the maximum processing
rate; the app reports its own measured processed FPS at run time.

| imgsz | mean latency | p95 latency | single-stream throughput |
| --- | --- | --- | --- |
| 320 | 22.8 ms | 27.8 ms | 43.8 FPS |
| 416 | 31.7 ms | 35.5 ms | 31.5 FPS |
| 512 | 45.6 ms | 60.3 ms | 22.0 FPS |
| 640 | 72.6 ms | 78.9 ms | 13.8 FPS |

These figures are for the shipped near-range fine-tuned weights
(`models/pickleball_yolov8n.pt`, MD5 `476064b24ff83ec2153d89d050be72b6`).
In a headless camera run at 1280x720 / imgsz 512, the full pipeline processed
12.4 frames/s (60 frames, 4.85 s) and reported no detections on an empty scene.

Live behaviour to expect on this CPU: the camera delivers ~30 FPS at 720p while
YOLO processes roughly the inference rate above. Because detection is
asynchronous, the window still refreshes at camera rate; the HUD intentionally
shows the lower inference FPS as the true processing rate. On a CUDA GPU the
processed FPS rises to the GPU's rate without code changes.

## Model and training

Single-class YOLOv8n, run at `imgsz=512`, class name `pickleball`. The base
model was trained at 448 for 13 epochs; the shipped close-range model is a
fine-tune at 416 on the merged dataset (4 epochs before early stopping, with
the best mAP50-95 checkpoint selected) and the first 10 layers frozen. The
exported checkpoint's class name is normalised to `pickleball` even if
Ultralytics renames a single class to `item`.

### Data

* **kailucks/pickleball-full-data-imgs** (Kaggle mirror of the Roboflow project
  `pickleball-wavrj/auto_label_yolo_s`, CC BY 4.0): 11,721 broadcast frames,
  14,830 annotated balls. Split **by match** into 2,227 training images
  (900 full frames, 1,100 ball-centred crops, 220 natural empty-court negatives)
  and 300 validation images (120 frames, 120 crops, 60 negatives).
* **Synthetic close-range sets** (`tools/make_synthetic.py`): a high-resolution
  Pickleball photo is shaded into a sphere and composited onto real empty court
  frames to cover webcam distances. 700 images use 36-240 px balls and 900 use
  180-620 px balls, including balls clipped by the frame edge. All 1,600 images
  are merged into `data/dataset_ft` (3,827 training images) with
  `tools/make_finetune_dataset.py` for the near-range fine-tune.
* **Wikimedia Commons** close-up photos (free licences, see
  `data/raw/web/attribution.csv`), auto-labelled by the two teacher models and
  merged with NMS.
* Pretrained teacher models used only to label close-up photos:
  `PikleYOLO/pickleball-person-yolov8n` (Hugging Face) and
  `Crylimystics/pickle-ball` (Hugging Face). They are not required at run time.

### Commands

```bash
# 1. Download/extract kailucks/pickleball-full-data-imgs into data/raw/kailucks
# 2. Build the dataset (match-level split, crops, negatives)
python tools/build_dataset.py --extra-dir data/raw/web --clean

# 3. Optional: synthetic close-range images, then merge for a near-range fine-tune
python tools/make_synthetic.py --count 700
python tools/make_synthetic.py --out data/synthetic_large --count 900 \
    --min-diameter 180 --max-diameter 620 --seed 11
python tools/make_finetune_dataset.py \
    --extra data/synthetic --extra data/synthetic_large

# 4. Train the base model (CPU defaults, frozen backbone for speed)
python tools/train.py --epochs 13 --imgsz 448 --batch 16 --freeze 10

# 5. Fine-tune for close-range webcam use (recommended)
python tools/train.py --data data/dataset_ft/data.yaml \
    --weights models/pickleball_yolov8n.pt \
    --epochs 6 --imgsz 416 --batch 16 --freeze 10 --lr0 0.002 --patience 3 \
    --name pickleball_ft2 --export models/pickleball_yolov8n_ft2.pt

# 6. Measure latency honestly
python tools/benchmark.py --model models/pickleball_yolov8n.pt \
    --source data/raw/web/74789039_Pickle_Ball.jpg

# 7. Offline tests (no camera or weights needed)
python -m unittest discover -s tests -v
```

The shipped `models/pickleball_yolov8n.pt` is the fine-tuned
`pickleball_yolov8n_ft2.pt`; the base weights are preserved as
`models/pickleball_yolov8n_broadcast.pt` and in
`runs/pickleball_v1/weights/best.pt`.

### Measured validation

The final near-range checkpoint, evaluated on the 300-image broadcast validation
split at the run-time inference size (512):

| Metric | Value |
| --- | --- |
| mAP50 | 0.716 |
| mAP50-95 | 0.350 |
| Precision | 0.728 |
| Recall | 0.631 |

Close-range checks with the same weights:

* 74789039_Pickle_Ball.jpg (two balls filling the frame): two high-confidence
  detections (0.93 and 0.74) plus one low-confidence duplicate (0.37). This
  photo is one of the auto-labelled close-up images in the training data, so
  this is a sanity check, not held-out evidence.
* Large synthetic close-range frame: 0.95 confidence (also training data).
* Built-in camera index 0 at 1280x720, 60 processed frames of an empty scene:
  zero false detections; 12.4 processed FPS.
* Annotated UI preview: `docs/screenshots/ui_layout_preview.jpg`.

The broadcast validation split (300 images not used for training) is the
held-out measurement above. Real-camera evidence still requires the physical
ball-in-front-of-camera test, which must be executed by the user (see below).

### Known limitations

* Training frames are broadcast views plus synthetic/close-up augmentation. The
  shipped fine-tune was added specifically because the broadcast-only model did
  not detect balls that fill much of the frame; close-range performance is now
  verified on photos and synthetic frames, but real webcam lighting, motion
  blur and court/background combinations still need the physical test below.
  Very small balls against a busy crowd background remain the hardest case.
* The synthetic close-range frames are rendered from one ball photo, so they
  are not a substitute for testing with the actual physical ball under your
  camera and lighting.
* The detector has no tracker; a box can flicker when a frame is skipped. A
  detection is held for 0.25 s to reduce flicker.
* Confidence should be raised (0.45-0.6) in scenes with many yellow/green round
  objects; lower it (0.2-0.3) for fast or partially occluded balls.
* This is a detection aid, not a line-call or refereeing system.

## Offline validation (no physical ball needed)

```bash
# Annotated output for one image (image sources are supported)
python run_live.py --camera data/raw/web/74789039_Pickle_Ball.jpg \
    --headless --max-frames 1 --out-video runs/single_image.mp4

# Batch evaluation of close-up photos
python tools/evaluate_images.py --source data/raw/web --out runs/closeup_eval
```

## Physical acceptance test (mandatory)

The software and model can be validated offline, but the deliverable is only
accepted after running this test with a real Pickleball in front of a real
camera. The assistant cannot perform the physical placement of the ball, so
please execute these steps and record the result:

1. Connect the external USB webcam and confirm Windows sees it.
2. Run `python run_live.py --list-cameras`; identify the USB camera index.
3. Start `python run_live.py --camera <USB index> --resolution 1280x720`.
4. Confirm the live video feed appears and the HUD shows camera and resolution.
5. Hold a Pickleball 0.5-1 m from the lens: confirm a green box, confidence,
   centre coordinates, and `PICKLEBALL DETECTED`.
6. Move the ball left/right/up/down and closer/farther: the box must follow.
7. Test at approximately 0.3 m, 1 m, 2 m and 3 m; note the distance where
   detection starts to fail.
8. Test normal indoor light, dim light, and against a bright window.
9. Remove the ball from view: confirm the box disappears, the status becomes
   `BALL NOT DETECTED`, and no persistent false positives remain.
10. Change resolution (R), confidence (+/-) and camera (C) while running;
    the application must not freeze.
11. Run continuously for at least 10-15 minutes, then unplug and re-plug the USB
    camera: the app should recover without a restart.

Suggested evidence command:

```bash
python run_live.py --camera <USB index> --resolution 1280x720 \
    --out-video runs/physical_acceptance.mp4
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `camera N could not be opened` | Wrong index, camera in use, or OS permission; try `--list-cameras`, close other apps, try `--backend msmf` |
| Very low capture FPS | Lower `--resolution`; check USB 2.0 port / cable; avoid running other video apps |
| Model loads but no detections | Lower `--conf 0.2`; ensure the ball is a real Pickleball (not tennis); check lighting |
| Many false positives | Raise `--conf`; avoid other yellow-green round objects in frame |
| Slow inference on CPU | Use `--imgsz 416` or `320`; a CUDA GPU is used automatically when present |
| Window does not open | Use `--headless` to verify the pipeline; check OpenCV GUI support |

## Attribution and licences

* Detection dataset: Roboflow project `pickleball-wavrj/auto_label_yolo_s` v6
  (CC BY 4.0), mirrored on Kaggle as `kailucks/pickleball-full-data-imgs`.
* Broadcast frames used for additional auto-labelling: `helix-ai/picklecam`
  (Hugging Face).
* Wikimedia Commons photos: see `data/raw/web/attribution.csv` for author,
  licence and source page of every downloaded file.
* Kaggle `Ball Classification Integrated Dataset` was used only as negative
  material research; the final training set uses the empty Pickleball-court
  frames above as negatives.
* Teacher weights used for auto-labelling remain the property of their authors
  (`PikleYOLO`, `Crylimystics` on Hugging Face) and are not needed to run the app.
* The trained `models/pickleball_yolov8n.pt` inherits the CC BY 4.0 terms of the
  primary annotated dataset; keep this attribution when redistributing.

## Project layout

```
pickleball-detector/
  run_live.py                 # launcher, no install needed
  requirements.txt
  pyproject.toml
  models/pickleball_yolov8n.pt
  src/pickleball_live/
    app.py                    # GUI loop, controls, status, recording
    camera.py                 # capture thread, reconnect, probing
    detector.py               # YOLO wrapper + async inference worker
    overlay.py                # boxes, centre point, HUD, buttons
    config.py                 # dataclass configuration
    cli.py                    # command line interface
  tools/                      # dataset build, labelling, training, benchmark
  tests/test_pipeline.py      # offline tests
  data/                       # datasets and raw sources (not required to run)
  docs/screenshots/           # UI preview
```

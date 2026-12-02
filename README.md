# Pickleball Ball Detection (Live USB Camera)

Standalone real-time Pickleball ball detection from a laptop webcam or USB
camera. The application captures frames in a background thread, runs the
trained YOLO model in a second thread, and draws bounding boxes, confidence,
ball centre coordinates and measured FPS on the live video.

This project contains **only** ball detection. It has no court/line detection,
calibration, bounce tracking, IN/OUT decisions, landing prediction, player
detection or shot analysis.

## Files

```
C:\Pickleball_Ball_Detection\
  run.bat                         # Windows launcher
  run_live.py                     # Python launcher (adds src/ to sys.path)
  requirements.txt
  README.md
  models\
    pickleball_yolov8n.pt         # trained YOLO weights, class "pickleball"
  src\pickleball_live\
    __init__.py
    __main__.py                   # python -m pickleball_live
    app.py                        # live capture -> inference -> overlay loop
    camera.py                     # USB/webcam capture, probing, reconnect
    config.py                     # resolution/confidence/FPS configuration
    detector.py                   # YOLO wrapper + async inference worker
    overlay.py                    # boxes, centres, confidence, HUD, buttons
    cli.py                        # command line options
```

No files from the original multi-camera/court system are required or imported.

## Requirements

* Windows 10/11, Python 3.9+ (tested with Python 3.13.3, CPU-only).
* A working webcam or USB camera.
* `ultralytics`, `opencv-python`, `numpy`, `torch` (see `requirements.txt`).

Install the dependencies once:

```bat
cd /d C:\Pickleball_Ball_Detection
python -m pip install -r requirements.txt
```

A CUDA GPU is used automatically when available. The model file is included;
no download or training is required.

## Run

Double-click `run.bat`, or from a Command Prompt:

```bat
cd /d C:\Pickleball_Ball_Detection
run.bat
```

Equivalent direct Python command:

```bat
python run_live.py
```

Choose another camera index or resolution:

```bat
run.bat --camera 1
run.bat --camera 0 --resolution 640x480
run.bat --conf 0.5
```

List cameras if the default index does not open:

```bat
run.bat --list-cameras
```

The default source is camera **0** at **1280x720**, confidence **0.35**,
inference size **512**, device `auto`, Windows backend `auto`
(DirectShow -> Media Foundation -> any).

### Controls

| Control | Keyboard | Action |
| --- | --- | --- |
| START / STOP CAMERA | `SPACE` | Open or release the camera |
| CAMERA n | `C` / `N` | Try the next camera index |
| CAMERA LIST | `O` | Choose a camera index in a dialog |
| Resolution | `R` | Cycle 320x240, 640x480, 854x480, 1280x720, 1920x1080 |
| CONF - / CONF + | `-` / `+` | Confidence threshold in 0.05 steps (0.05-0.95) |
| Snapshot | `P` | Save the annotated frame to `snapshots\` |
| Fullscreen | `F` | Toggle window |
| Help | `H` | Toggle key legend |
| EXIT | `Q` / `ESC` | Stop and close |

All buttons are also clickable in the window.

### On-screen information

* `PICKLEBALL DETECTED` or `BALL NOT DETECTED` status.
* Green box around every detected Pickleball with `PICKLEBALL <confidence>`.
* Red centre dot/crosshair and pixel `(x, y)` centre.
* `FPS` = frames actually processed by YOLO per second, with inference time in ms.
* `Display FPS` and `Capture FPS` measured from the running stream.
* Camera index, actual capture resolution, model name and confidence threshold.

FPS values are measured from real frame timestamps; they are never estimated or
inflated.

## Command-line options

| Option | Default | Meaning |
| --- | --- | --- |
| `--camera` | `0` | Camera index or a video/image path |
| `--resolution` | `1280x720` | Requested capture size |
| `--conf` | `0.35` | Detection confidence threshold |
| `--iou` | `0.45` | NMS IoU threshold |
| `--imgsz` | `512` | YOLO inference size |
| `--model` | `models\pickleball_yolov8n.pt` | Trained weights |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, `0`, ... |
| `--backend` | `auto` | `auto`, `dshow`, `msmf`, `any` |
| `--list-cameras` | off | Probe indexes 0..N and exit |
| `--headless` | off | No window; process source and optionally record |
| `--max-frames` | `0` | Stop after N processed frames |
| `--out-video` | none | Record the annotated stream to MP4 |
| `--loop` | off | Loop a video-file source |
| `--no-auto-start` | off | Open the window without starting the camera |
| `--max-camera-index` | `6` | Highest index offered by the camera selector |

## Model

* Single-class YOLOv8n, class name `pickleball`.
* File: `models\pickleball_yolov8n.pt`, 6.2 MB,
  MD5 `476064b24ff83ec2153d89d050be72b6`.
* Near-range fine-tuned checkpoint copied from the trained ball-detection
  component; it is not retrained by this project.
* The detector filters pickleball-named classes and normalises a generic
  single-class name to `pickleball`, so labels always read `PICKLEBALL`.

## Verification performed

Tested from `C:\Pickleball_Ball_Detection` on 2026-12-02 with the bundled
weights (Windows 10, Intel i5-1235U, CPU-only, 1280x720 camera index 0):

| Check | Result |
| --- | --- |
| Package imports and compilation | PASS |
| No references to the original project | PASS |
| Camera enumeration (`--list-cameras`) | PASS: `[0] 1280x720 backend=DSHOW` |
| Live GUI window and video | PASS: 30.1 display FPS, 30.3 capture FPS |
| YOLO inference FPS | PASS: 14.0 processed FPS (57.7 ms) at imgsz 512 |
| Live bounding box + confidence | PASS: live detection labelled `PICKLEBALL 0.69` |
| Close-up photo | PASS: 3 boxes, top confidences 0.934 / 0.735 / 0.368 |
| Video source | PASS: 2/2 processed frames detected, 9.55 FPS |
| Headless camera capture | PASS: 61 frames, 16.6 FPS, empty-scene run |
| Annotated output recording | PASS: MP4 written with boxes and HUD |

The camera stream, inference worker, overlay and FPS counters all run from the
extracted folder; the original project is not on the import path.

> A live detection score depends on the ball, distance, lighting and
> background. Lower `--conf` if a real ball is missed; raise it if yellow/green
> objects cause false positives.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `camera N could not be opened` | Wrong index, camera in use, or permission; run `run.bat --list-cameras`, close other video apps, try `--backend msmf` |
| No live window | Check that Python has GUI (OpenCV) support; use a normal desktop session |
| Very low FPS | Lower `--resolution` and/or `--imgsz` (for example `run.bat --imgsz 416 --resolution 640x480`); close other CPU-heavy apps |
| Missing Python packages | Run `python -m pip install -r requirements.txt` |
| `python` not found in `run.bat` | Install Python 3.9+ and enable "Add Python to PATH" |
| Model not found | Keep `models\pickleball_yolov8n.pt` in this folder, or pass `--model PATH` |

## Attribution

The model was trained on the Roboflow/Kaggle Pickleball detection dataset
(`pickleball-wavrj/auto_label_yolo_s`, CC BY 4.0) and close-range synthetic
frames generated for this system. Keep the dataset attribution when
redistributing the weights.

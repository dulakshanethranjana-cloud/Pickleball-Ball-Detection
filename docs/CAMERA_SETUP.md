# Camera setup and troubleshooting guide — Pickleball AI

This guide covers the strict external-camera selection rules, GoPro and phone
cameras, automatic discovery, the connection checker, and troubleshooting. The
phone application install guide (with QR codes) is in
[`../phone_setup/PHONE_CAMERA_SETUP.md`](../phone_setup/PHONE_CAMERA_SETUP.md).

## 1. Non-negotiable camera rules

The application supports exactly these three live configurations:

| Scenario | Available cameras | Camera 1 | Camera 2 |
|---|---|---|---|
| **A** | Two GoPro cameras | GoPro 1 | GoPro 2 |
| **B** | One GoPro + external phone camera | GoPro | External phone |
| **C** | No GoPro; two external phone cameras | External phone 1 | External phone 2 |

**The laptop's built-in webcam is NEVER used.** It is not selected, not used as
a fallback, and is marked `EXCLUDED` in scans. Only GoPro cameras and external
phone cameras are eligible. Generic USB webcams, OBS/virtual cameras and capture
cards are not eligible either.

If two valid external cameras are not found, the AI pipeline refuses to start
and prints a specific error saying which scenario requirement is missing; the
laptop webcam is never substituted.

## 2. Device classification (`camera/camera_detection.py`)

Capture devices are classified by friendly name (Windows ordered DirectShow
names via `pygrabber` when installed, otherwise PnP camera names):

| Kind | Examples | Eligible? |
|---|---|---|
| `gopro` | `GoPro Webcam`, `GoPro Hero 12`, `HERO...` | Yes |
| `phone` | Direct streams `http://<ip>:8080/video` (IP Webcam), `http://<ip>:4747/video` (DroidCam); DirectShow `DroidCam Source 3`, `Iriun Webcam`, iVCam, EpocCam, Camo | Yes |
| `builtin` | `Integrated Camera`, `Integrated Webcam`, `HD Webcam`, `EasyCamera`, `HP TrueVision`, `USB2.0 HD UVC WebCam`, `IR Camera`, ... | **NEVER (forbidden)** |
| `other` | Generic USB camera, capture card, OBS virtual camera, unknown | No |

To make DirectShow index → name mapping accurate on Windows, install the
optional `pygrabber` package (it is listed in `requirements.txt` with a Windows
marker and is installed automatically on first launch by `run.bat`). Without it
the app falls back to PnP names and only classifies devices it can name; it
still never selects built-in webcams because only `gopro` and `phone` kinds are
eligible.

## 3. Startup camera workflow

At startup the app:

1. probes DirectShow camera indexes (`camera.auto.probe_max_index`);
2. discovers phone streams on the local private /24 network on ports **8080**
   (IP Webcam) and **4747** (DroidCam), plus configured `camera.phone.hosts`
   and `camera.phone.streams`;
3. classifies every device, excluding laptop built-in webcams;
4. applies the scenario rules above;
5. opens both selected feeds and verifies a first frame from each;
6. prints scenario, camera names, connection types and roles;
7. starts the AI pipeline only when both feeds are valid.

`summary.json` records the full scan and the selection under
`cameras.sources.selection` (scenario, `camera1`/`camera2` name, kind,
connection, role, ignored devices, `laptop_webcam_excluded: true`).

### Startup output example

```
camera scenario: Scenario B - GoPro + External Phone Camera
Camera 1: GoPro Webcam | type=gopro | connection=USB (GoPro Webcam mode / capture input) | feed verified 1280x720
Camera 2: IP Webcam phone stream (192.168.1.50:8080) | type=phone | connection=Wi-Fi/LAN HTTP stream (IP Webcam) | feed verified 1280x720
```

## 4. Configuration (`config/settings.yaml` → `camera`)

```yaml
camera:
  mode: auto
  auto:
    width: 1280
    height: 720
    fps: 30
    backend: dshow
    probe_max_index: 6
  phone:
    auto_discover: true
    scan_subnet: true
    hosts: []          # extra phone IPs, e.g. ["192.168.1.50"]
    ports: [8080, 4747]
    streams: []        # exact URLs, e.g. ["http://192.168.1.50:8080/video"]
    connect_timeout_s: 0.15
    probe_timeout_s: 0.8
    total_timeout_s: 3.0
    max_workers: 64
    network:
      open_timeout_s: 8.0
  reconnect:
    max_attempts: 3
    after_consecutive_failures: 60
    cooldown_s: 0.5
```

- `camera.mode: auto` runs the required scan/rules (default).
- `camera.mode: explicit` manually fixes `camera.explicit.camera1/camera2`
  sources (index or URL) for advanced troubleshooting; a configured name that
  classifies as built-in is refused.
- `camera.mode: files` is for recorded/synthetic test videos only.
- `camera.phone.auto_discover: false` keeps only explicit `streams` probing;
  `scan_subnet: false` limits automatic discovery to `hosts`.
- On Windows, allow Python through Windows Firewall on **Private** networks so
  it can receive phone streams.

## 5. GoPro setup

1. Connect each GoPro (Hero 9 or newer) by USB.
2. Enable **USB Webcam mode** (GoPro Quik / Open GoPro). Windows should show a
   camera named `GoPro Webcam` (or similar containing GoPro/Hero).
3. Close GoPro software that may hold the camera. Start USB Webcam mode again
   if the device disappears.
4. With two GoPro cameras detected, Scenario A is selected automatically:
   Camera 1 = first GoPro, Camera 2 = second GoPro.
5. With one GoPro, connect and start a phone camera (Scenario B).

GoPro HDMI capture dongles work if the capture device's name contains
`GoPro`/`Hero`; otherwise use `camera.mode: explicit` (the selection rules still
forbid built-in webcams).

## 6. Phone camera setup

See [`../phone_setup/PHONE_CAMERA_SETUP.md`](../phone_setup/PHONE_CAMERA_SETUP.md)
for the full phone guide, official app links and QR codes. Summary:

- **Android — IP Webcam (recommended):** install from Google Play, start server
  → `http://<phone-ip>:8080/video`.
- **Android / iPhone — DroidCam:** install from Play Store / App Store; direct
  WiFi URL `http://<phone-ip>:4747/video`, or use the official DroidCam Windows
  client (USB/Wi-Fi virtual webcam, recognized as `phone`).
- **iPhone / Android — Iriun Webcam:** official app + Iriun Windows driver
  (virtual webcam, recognized as `phone`).
- Apps cannot be installed silently on Android/iOS; the user installs them from
  the official store (QR codes included) and grants camera permission. No APK
  or vendor installer is redistributed in this ZIP.
- PC-side Python dependencies are installed automatically on first launch
  (`run.bat` → `tools/install_dependencies.py` → `requirements.txt`).

## 7. Connection checker

```bat
check_cameras.bat
```

or:

```bat
python main.py --check-cameras
python main.py --list-cameras
python main.py --check-cameras --phone-url http://192.168.1.50:8080/video
```

- `--check-cameras` prints the full device/stream table, marks built-in webcams
  `EXCLUDED`, prints the scenario and assigned roles, opens both selected feeds
  and verifies first frames (status `PASS`, exit 0) or explains the failure
  (exit 4).
- `--phone-url` adds an exact stream URL to the scan (repeatable).
- `--list-cameras` performs the same scan/selection but skips opening feeds.

## 8. Troubleshooting guide

| Problem | Cause / fix |
|---|---|
| `Only laptop built-in webcam(s) were found` | Built-in webcams are permanently excluded. Connect GoPro(s) in USB Webcam mode and/or install/start a phone camera app. |
| `One GoPro was found, but no external phone camera` | Scenario B needs a phone. Start IP Webcam/DroidCam and check `http://<phone-ip>:8080/video` or `:4747/video`. |
| `Only one external phone camera was found` | Scenario C needs two phones (or one GoPro + one phone). Start the second phone app; verify both phones are on the same Wi-Fi. |
| Phone stream not detected automatically | Check phone IP, same Wi-Fi, phone app server running, Windows firewall private network, router AP/client isolation. Add `camera.phone.hosts` or `streams`. |
| `could not open phone stream URL` | Phone app not streaming, screen locked/app killed, IP changed, port blocked, or FFmpeg cannot decode. Test URL in browser; use `/video` MJPEG endpoint. |
| `could not open camera index N` | Device busy in another app (Zoom/Teams/OBS), unplugged, or GoPro left USB Webcam mode. Close other apps and reconnect. |
| Frames drop / no synchronized pairs | Wi-Fi jitter or slow CPU. Keep phone and PC on 5 GHz Wi-Fi, reduce phone stream resolution/fps, increase `sync.tolerance_ms` (e.g. 100 ms), and check `summary.json` `sync`. |
| Camera disconnects and does not recover | Reconnection attempts are bounded by `camera.reconnect.max_attempts` (default 3) and after `after_consecutive_failures` failed reads. Restart the phone app / replug GoPro; restart the run. |
| Phone streams found but both phones show the same IP | Phones share a hotspot? Each phone must have its own IP; connect both to the same router Wi-Fi. |
| `pygrabber` missing | Optional Windows name-mapping helper; `run.bat` installs it from `requirements.txt`. Without it classification falls back to PnP names. |
| No physical cameras available | Use `camera.mode: files` with two recorded videos for testing; live auto mode intentionally refuses the laptop webcam. |

## 9. Hardware verification status

Physical GoPro cameras, physical Android/iPhones, vendor Windows clients and
`pygrabber` DirectShow name ordering were **not available in the development
sandbox**. The selection rules, classification, LAN/HTTP probing, URL parsing,
built-in exclusion and connection-check logic are validated by unit tests using
simulated devices and a local MJPEG test server; the live hardware path must be
validated on the target Windows PC with `check_cameras.bat`. This limitation is
reported honestly in `README.md` and `docs/TESTING_RESULTS.md`.

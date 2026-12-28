# Phone-camera setup guide — Pickleball AI

The application uses **only GoPro cameras and external phone cameras**. The
laptop's built-in webcam is never selected, never used as a fallback and not
even offered as a choice.

Two phone-to-PC streaming methods are supported:

| Method | Phones | PC-side app needed? | How Pickleball AI sees it |
|---|---|---|---|
| **Direct Wi-Fi stream (recommended)** | Android — IP Webcam; Android/iPhone — DroidCam | **No** (OpenCV reads the URL) | `phone` network stream on port 8080 or 4747 |
| **USB / Wi-Fi virtual webcam** | Android/iPhone — DroidCam or Iriun | Yes — vendor Windows client, installed manually | DirectShow camera named `DroidCam Source ...` / `Iriun Webcam` (`phone`) |

For a **two-phone setup (Scenario C)**, direct Wi-Fi streams are the most
reliable: both phones can stream at the same time without installing or running
two virtual-camera drivers. Android phones using **IP Webcam** are the
recommended primary choice; **DroidCam** works on Android and iPhone.

> **Important platform limitation:** Android and iOS do **not** allow a PC to
> silently install an app on a phone. You must install the phone app yourself
> from the official store (scan a QR code below) and grant camera permission.
> This ZIP does not bundle any APK or vendor installer: IP Webcam, DroidCam and
> Iriun are third-party proprietary applications that are not licensed for
> redistribution. Only **official download links and QR codes** are included.
> The PC-side Python libraries required by the direct-stream method are installed
> automatically on first launch by `run.bat` (see `tools/install_dependencies.py`).

---

## 1. Official apps and QR codes

All QR codes are also available as PNG files in `phone_setup/qr/` and as a
machine-readable list in `phone_setup/OFFICIAL_APPS.json`.

### Android — IP Webcam (recommended direct stream, no PC client)

Official Google Play page: <https://play.google.com/store/apps/details?id=com.pas.webcam>

![QR — IP Webcam Android](qr/qr_android_ip_webcam.png)

### Android — DroidCam

Official Google Play page: <https://play.google.com/store/apps/details?id=com.dev47apps.obsdroidcam>

![QR — DroidCam Android](qr/qr_android_droidcam.png)

### iPhone / iPad — DroidCam

Official App Store page: <https://apps.apple.com/us/app/droidcam-webcam-obs-camera/id1510258102>

![QR — DroidCam iOS](qr/qr_ios_droidcam.png)

### Android — Iriun Webcam (alternative, USB/Wi-Fi virtual webcam)

Official Google Play page: <https://play.google.com/store/apps/details?id=com.jacksoftw.webcam>

![QR — Iriun Android](qr/qr_android_iriun.png)

### iPhone / iPad — Iriun Webcam

Official App Store page: <https://apps.apple.com/us/app/iriun-webcam-for-pc-and-mac/id1439303579>

![QR — Iriun iOS](qr/qr_ios_iriun.png)

### Optional Windows clients (only needed for USB/virtual-webcam mode)

- DroidCam Windows client: <https://droidcam.app/windows/>
  ![QR — DroidCam Windows](qr/qr_windows_droidcam.png)
- Iriun Webcam for Windows: <https://iriun.com/>
  ![QR — Iriun Windows](qr/qr_windows_iriun.png)

DroidCam's official help page documents the WiFi video URL:
<https://droidcam.app/help/> (`http://<wifi-ip>:4747/video`).

`OPEN_PHONE_APP_LINKS.bat` opens all official pages in your browser.

---

## 2. Method A — Android IP Webcam (recommended, direct Wi-Fi MJPEG)

1. On each Android phone, open the **Play Store** and install **IP Webcam**
   (scan the QR above), or open the official link on the phone.
2. Connect the phone(s) and the Windows PC to the **same Wi-Fi network**.
3. Open IP Webcam on the phone → scroll down → **Start server**.
   The app shows an address like `http://192.168.1.50:8080`.
4. Keep the phone awake and the IP Webcam notification running (disable battery
   optimization for IP Webcam if the stream stops when the screen locks).
5. On the PC, verify the stream in a browser: open
   `http://192.168.1.50:8080/video` — you should see the live camera image.
6. Repeat on the second phone (a different IP address is assigned to each phone).
7. Run the connection checker:

   ```bat
   check_cameras.bat
   ```

   or

   ```bat
   python main.py --check-cameras
   ```

The application automatically scans the local network on port **8080** and
selects the phones in Scenario C (`Phone 1 + Phone 2`) when no GoPro is present,
or uses one phone as Camera 2 in Scenario B when one GoPro is present.

If your router blocks LAN scanning (client/AP isolation), either disable client
isolation or list the phone IPs/URLs explicitly in `config/settings.yaml`:

```yaml
camera:
  phone:
    hosts: ["192.168.1.50", "192.168.1.51"]
    # or exact URLs:
    streams:
      - "http://192.168.1.50:8080/video"
      - "http://192.168.1.51:8080/video"
```

You can also test a single URL from the command line:
`python main.py --check-cameras --phone-url http://192.168.1.50:8080/video`.

### USB with IP Webcam

IP Webcam streams over the network. For a USB-only link, use **USB tethering**
(or a phone hotspot) and connect the PC to the phone's USB-tethered network, then
use the tethering IP shown by the app/phone. Alternatively use DroidCam's
official Windows client (Method B) for USB virtual-camera streaming.

---

## 3. Method B — DroidCam (Android or iPhone; direct stream or USB/Wi-Fi virtual webcam)

### B1. Direct Wi-Fi stream (no Windows client)

1. Install **DroidCam** from the official store link/QR for your phone
   (Android or iPhone; see section 1). Grant camera permission.
2. Start the DroidCam app and note the Wi-Fi IP address shown by the app
   (or in your phone's Wi-Fi settings).
3. Verify on the PC: `http://<phone-ip>:4747/video` (DroidCam's official
   documented video URL).
4. Run `check_cameras.bat`. The app probes port **4747** automatically and
   recognises the stream as `DroidCam` (`phone`).

> **iPhone note:** DroidCam's iPhone app exposes its video to the DroidCam
> Windows client; the direct `http://<phone-ip>:4747/video` WiFi URL is the
> documented DroidCam video endpoint but has not been verified on physical iPhone
> hardware in this project. If the direct URL does not respond on your iPhone,
> use **Method B2** (DroidCam Windows client virtual camera) or **Method C**
> (Iriun). For two simultaneous phone streams on a mixed setup, a recommended
> reliable combination is: one Android phone with IP Webcam direct stream +
> one phone via DroidCam/Iriun virtual camera, or two Android phones with IP
> Webcam.

### B2. USB / Wi-Fi virtual webcam with the DroidCam Windows client

1. Install the DroidCam Windows client from the official page/QR:
   <https://droidcam.app/windows/> (install it yourself; this project does not
   bundle or silently install vendor installers).
2. In the Windows client, choose **Wi-Fi** (enter the phone's IP and port 4747)
   or **USB** (connect the phone by USB and enable USB debugging / follow the
   client's prompt).
3. Click **Start**. Windows now exposes a DirectShow camera named
   `DroidCam Source ...` / `DroidCam Virtual Camera`.
The application classifies names containing `DroidCam` as `phone` and recognises
   it automatically in Scenario B/C without ever using a laptop webcam.

**Multiple DroidCam phones:** the free DroidCam Windows client normally exposes
one virtual camera. For two simultaneous phone cameras, prefer IP Webcam direct
streams on both phones, or use one DroidCam direct stream + one virtual camera.

---

## 4. Method C — Iriun Webcam (iPhone or Android alternative, virtual webcam)

1. Install **Iriun Webcam** on the phone from the official store link/QR
   (App Store for iPhone; Google Play or Iriun's site for Android).
2. Install the **Iriun Webcam for Windows** driver from <https://iriun.com/>
   (official page/QR). Install it manually; the project never installs it
   silently.
3. Start the phone app and the Windows app; they find each other over Wi-Fi.
   For USB, connect the phone by USB and enable the app's USB mode.
4. Windows exposes a DirectShow device named `Iriun Webcam`; the application
   classifies it as `phone`.
5. As with DroidCam, one free Iriun Windows instance normally provides one
   virtual camera; two direct-stream phones (IP Webcam) are recommended when
   you need two phones at once.

---

## 5. How the application connects and selects cameras

At startup (`python main.py --config config/settings.yaml`) the application:

1. probes DirectShow camera indexes and obtains friendly names (Windows
   `pygrabber` ordered names when installed, otherwise PnP names);
2. discovers phone streams on the local private /24 network on ports 8080 and
   4747 (and any configured `camera.phone.hosts` / `streams`);
3. classifies each device:
   - `gopro` — name contains GoPro/Hero;
   - `phone` — phone stream URL or DirectShow phone virtual camera
     (DroidCam/Iriun/iVCam/EpocCam/Camo/etc.);
   - `builtin` — integrated/laptop webcam names — **permanently excluded**;
   - `other` — generic USB cameras, capture cards, OBS etc. — **not eligible**;
4. applies the exact rules:
   - **A:** two GoPro cameras → Camera 1 = GoPro 1, Camera 2 = GoPro 2;
   - **B:** one GoPro → Camera 1 = GoPro, Camera 2 = external phone;
   - **C:** no GoPro → Camera 1 = phone 1, Camera 2 = phone 2;
5. opens both selected feeds and reads a first frame from each to verify them;
6. prints the scenario, camera names, connection types and assigned roles, and
   writes them to `summary.json` (`cameras.selection`);
7. starts the AI pipeline **only after two valid external feeds are available**.
   If only one or zero valid external cameras exist, a clear error explains what
   is missing; the pipeline does not open cameras in a degraded laptop-webcam
   fallback mode.

### Connection checker

```bat
check_cameras.bat
:: or
python main.py --check-cameras
python main.py --list-cameras          (scan + selected pair, skips opening feeds)
python main.py --check-cameras --phone-url http://192.168.1.50:8080/video
```

The checker prints every detected device and phone stream with its type,
connection type and `USABLE`/`OFFLINE` status, marks ignored built-in cameras,
shows the selected scenario and roles, then opens each selected feed and reads a
frame to verify it. Exit code `0` means both feeds are ready; exit code `4`
means a camera is missing or failed verification.

### Automatic reconnection

Each live camera (USB or network stream) runs in its own capture thread
(`camera/camera_manager.py:LiveCamera`). If frames stop for
`camera.reconnect.after_consecutive_failures` reads, the camera is reopened up
to `camera.reconnect.max_attempts` times (Cooldown `cooldown_s`); every attempt
and the connection state is reported in `summary.json` and the dashboard.
Both phone streams run simultaneously in independent threads and are paired
by receive timestamps (`camera/camera_sync.py`). Phone Wi-Fi latency can be
higher than USB; if pairing drops frames, raise `sync.tolerance_ms` (for example
to 100 ms) in `config/settings.yaml`.

---

## 6. Phone connection troubleshooting

| Symptom | What to check / fix |
|---|---|
| `No GoPro and no external phone camera was found` | Phone app must be **started and streaming** (IP Webcam: "Start server"; DroidCam: running/connected). Connect phone and PC to the same Wi-Fi SSID (not guest/isolated network). |
| Phone stream not auto-discovered | Windows Firewall may block Python; allow Python on the **Private** network. Disable router AP/client isolation. Test `http://<phone-ip>:8080/video` or `:4747/video` in a PC browser. Add the phone IP in `camera.phone.hosts` or full URL in `camera.phone.streams`. |
| `HTTP 200 but not an MJPEG video stream` | Another web service is on that port, or the phone app's server is not actually streaming. Open the URL in a browser; start the app's server. |
| `connection timed out` | Wrong IP (phone DHCP lease changed), phone asleep, different network, VPN active on PC/phone, or firewall. Use the IP shown in the phone app; disable VPN; keep phone screen awake. |
| Stream works in browser but not in `check_cameras` | Check `python main.py --check-cameras --phone-url <url>` output. Some browsers accept codecs OpenCV/FFmpeg do not; use the documented `/video` MJPEG endpoint. Ensure OpenCV has FFmpeg support (`opencv-python`, installed by `run.bat`). |
| Phone disconnects intermittently | Weak Wi-Fi / power saving. Keep phone charging, disable battery optimization for the camera app, use 5 GHz if available, reduce resolution/fps in the app (e.g. 1280x720 @ 30 fps), and move PC closer to the router. Reconnection is automatic up to `camera.reconnect.max_attempts` (default 3). |
| Two phones cannot stream together | One phone app/server per phone; each phone must have its own IP. For USB virtual-camera drivers, the free client may expose only one virtual camera — use IP Webcam direct streams on both Android phones, or one direct stream + one virtual camera. |
| Built-in webcam appears in scan but is not used | **By design:** laptop built-in webcams are excluded permanently and never selected, even if no external cameras are found. |
| GoPro not detected | Connect GoPro by USB and enable **USB Webcam mode** (GoPro Quik / Open GoPro). Close GoPro software that may hold the camera. If using an HDMI capture dongle, its name may not contain "GoPro"; configure it manually or ensure the device is not classified as built-in. |
| iCloud/iPhone app shows no stream | Use DroidCam or Iriun with their official Windows clients for USB, or use an Android phone with IP Webcam direct stream. iPhone apps cannot be installed silently; install and open the app manually, grant camera permission, keep the app in the foreground. |
| Need to test without cameras | Use `camera.mode: files` with two recorded videos (see README); the AI pipeline still works in monocular file mode. |

## 7. What is not verified in this build

The development sandbox had **no physical GoPro, phone, or USB/Wi-Fi camera
hardware** and no Windows DirectShow device. Selection rules, classification,
phone URL probing, reconnection logic and the CLI connection checker are covered
by automated unit tests with simulated devices and a local test HTTP server.
Physical GoPro/phone streams and vendor Windows clients must be validated on
your PC; `check_cameras.bat` reports exactly what is detected and which step
failed. This limitation is also documented in `docs/TESTING_RESULTS.md` and
`README.md`.

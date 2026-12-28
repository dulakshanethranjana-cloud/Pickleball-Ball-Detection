# Release assets — PICKLEBALL_AI v2.2.0

This repository is the private source home of the `PICKLEBALL_AI` dual-camera 3D
pickleball analysis application. History is preserved: the first commit
(`748b6c6 Initial commit (empty) to enable releases`) and the prior
`v2.0.0-final` / `v2.1.0` tags/releases are untouched.

`v2.2.0` is the current **stable** release. It adds automatic three-scenario
external-camera selection (Scenario A GoPro+GoPro, B GoPro+Phone, C Phone+Phone)
with the laptop built-in webcam **never** used and never used as a fallback; phone
camera streaming/discovery (IP Webcam `:8080/video`, DroidCam `:4747/video`,
RTSP); automatic PC dependency installation; the phone setup package with
official app links, QR codes and guide; the camera connection checker
(`check_cameras.bat` / `--check-cameras` / `--phone-url`); and 26 unit tests.
CPU/CUDA auto-detection and safe CPU fallback from v2.1.0 are preserved. See
[`CHANGELOG.md`](CHANGELOG.md), [`docs/CAMERA_SETUP.md`](docs/CAMERA_SETUP.md),
[`phone_setup/PHONE_CAMERA_SETUP.md`](phone_setup/PHONE_CAMERA_SETUP.md) and
[`docs/DEVICE_COMPATIBILITY.md`](docs/DEVICE_COMPATIBILITY.md).

## Complete project archive (Release asset)

The complete, ready-to-extract project — source, documentation, tests, fixtures,
phone setup QR/guide assets and **every** model weight, including the three files
larger than GitHub's 100 MiB Git limit — is attached to the `v2.2.0` GitHub
Release:

| Asset | Bytes | SHA-256 |
|---|---|---|
| `PICKLEBALL_AI_v2.2.0.zip` | 446,886,465 | `0230cc3a424dab2ac543eb0204b9e40a2284ce8ae4739427c6b842634880ec88` |

Download:
`https://github.com/dulakshanethranjana-cloud/-Pickleball-AI-Training-Packages/releases/download/v2.2.0/PICKLEBALL_AI_v2.2.0.zip`

The ZIP contains 602 files under a single `PICKLEBALL_AI/` top-level folder
(242 Python source files, all configurations, docs, tests, fixtures, result
records, all weights, and the `phone_setup/` guide + 7 QR codes; **no APK or
vendor installer is bundled**). Virtual environments, `__pycache__`, `*.pyc`,
temporary files and personal data are excluded. This `RELEASE_ASSETS.md` and the
root `.gitignore` are kept in the repository only, because this file records the
ZIP's own SHA-256.

## Weight files that live only in the Release ZIP

GitHub rejects any Git blob larger than 100 MiB. Three original weight files are
bigger than that, so they are git-ignored here and are delivered byte-identical
inside `PICKLEBALL_AI_v2.2.0.zip` (their SHA-256 values are recorded in
`models/ball_detection/WEIGHTS_MANIFEST.json` and re-verified by
`python main.py --verify-weights`):

| Path inside the ZIP | Bytes |
|---|---|
| `models/ball_detection/TrackNetV3/checkpoints/best.pt` | 136,209,182 |
| `models/ball_detection/TrackNetV3/pretrained/TrackNet_best.pt` | 136,190,877 |
| `models/ball_detection/TrackNetV4/checkpoints/best.pt` | 136,146,169 |

Extract the ZIP to get a complete, runnable tree. Cloning this repository alone gives
you all code, docs, tests and every other weight, but not those three files.

## Verification status of this release

Verified on a CPU-only Linux sandbox (no NVIDIA GPU, no physical GoPro, phone or
Windows DirectShow): unit tests **26/26**, `--self-test` PASS,
`--verify-weights` 7/7, syntax audit 242 Python files / 0 errors, 76 configs / 0
issues, dry-run load of all 7 registered detectors, five-model recorded CPU smoke
(2 frames each, all exit 0), synthetic stereo smoke (12 frames, 11/11
triangulations OK), `--list-cameras` / `--check-cameras` clear exit-4 failure on
a camera-less host, and the final ZIP was extracted to a clean directory where
the same unit/self-test/weights/syntax/config/dry-run/smoke checks passed.
**Physical GoPro / phone / Windows DirectShow hardware and physical NVIDIA GPU
execution were NOT validated** — see `docs/TESTING_RESULTS.md` §9 and
`docs/DEVICE_COMPATIBILITY.md` §7. Phone apps (IP Webcam, DroidCam, Iriun) are
proprietary, are not redistributed (no APK/installer) and must be installed
manually by the user from the official links/QR codes in `phone_setup/`.

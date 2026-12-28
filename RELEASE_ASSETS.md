# Release assets — PICKLEBALL_AI v2.1.0

This repository is the private source home of the `PICKLEBALL_AI` dual-camera 3D
pickleball analysis application. History is preserved: the first commit
(`748b6c6 Initial commit (empty) to enable releases`) and the prior `v2.0.0-final`
tag/release are untouched.

`v2.1.0` is the current **stable** release. It adds automatic CPU/CUDA
execution-device selection with safe CPU fallback (see
[`docs/DEVICE_COMPATIBILITY.md`](docs/DEVICE_COMPATIBILITY.md) and
[`CHANGELOG.md`](CHANGELOG.md)) while keeping every existing source file,
architecture, configuration, test, fixture and pretrained weight.

## Complete project archive (Release asset)

The complete, ready-to-extract project — source, documentation, tests, fixtures and
**every** model weight, including the three files larger than GitHub's 100 MiB Git
limit — is attached to the `v2.1.0` GitHub Release:

| Asset | Bytes | SHA-256 |
|---|---|---|
| `PICKLEBALL_AI_v2.1.0.zip` | 446,827,621 | `cf8d9f30e1bea59c619807abfa7897935501e11668a6e6e8573da69647554a72` |

Download:
`https://github.com/dulakshanethranjana-cloud/-Pickleball-AI-Training-Packages/releases/download/v2.1.0/PICKLEBALL_AI_v2.1.0.zip`

The ZIP contains 587 files under a single `PICKLEBALL_AI/` top-level folder
(239 Python source files, all configurations, docs, tests, fixtures, result
records and all weights). Virtual environments, `__pycache__`, `*.pyc`, temporary
files and personal data are excluded. This `RELEASE_ASSETS.md` and the root
`.gitignore` are kept in the repository only, because this file records the ZIP's
own SHA-256.

## Weight files that live only in the Release ZIP

GitHub rejects any Git blob larger than 100 MiB. Three original weight files are
bigger than that, so they are git-ignored here and are delivered byte-identical
inside `PICKLEBALL_AI_v2.1.0.zip` (their SHA-256 values are recorded in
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

Verified on a CPU-only Linux sandbox (no NVIDIA GPU): unit tests 22/22,
`--self-test` PASS, `--verify-weights` 7/7, dry-run load of all 7 registered
detectors, five-model recorded CPU smoke tests, synthetic stereo smoke, and
`--device auto` / `--device cpu` / `--device cuda` (falls back to CPU with a
recorded reason). **Physical NVIDIA GPU execution has NOT been validated** — see
`docs/TESTING_RESULTS.md` §8 and `docs/DEVICE_COMPATIBILITY.md` §7.

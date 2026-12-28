# Release assets — PICKLEBALL_AI v2.0.0

This repository is the private source home of the `PICKLEBALL_AI` dual-camera 3D
pickleball analysis application. History is preserved: the first commit
(`748b6c6 Initial commit (empty) to enable releases`) is untouched.

## Complete project archive (Release asset)

The complete, ready-to-extract project — source, documentation, tests, fixtures and
**every** model weight — is attached to the `v2.0.0` GitHub Release:

| Asset | Bytes | SHA-256 |
|---|---|---|
| `PICKLEBALL_AI_v2.0.0.zip` | 480,301,953 | `8e54d267c745660b22c0e931264b1fbe1f0245ce9b50114f70c62a39568a463d` |

Download:
`https://github.com/dulakshanethranjana-cloud/-Pickleball-AI-Training-Packages/releases/download/v2.0.0/PICKLEBALL_AI_v2.0.0.zip`

## Weight files that live only in the Release ZIP

GitHub rejects any Git blob larger than 100 MiB. Three original weight files are
bigger than that, so they are git-ignored here and are delivered byte-identical
inside `PICKLEBALL_AI_v2.0.0.zip` (their SHA-256 values are recorded in
`models/ball_detection/WEIGHTS_MANIFEST.json` and re-verified by
`python main.py --verify-weights`):

| Path inside the ZIP | Bytes |
|---|---|
| `models/ball_detection/TrackNetV3/checkpoints/best.pt` | 136,209,182 |
| `models/ball_detection/TrackNetV3/pretrained/TrackNet_best.pt` | 136,190,877 |
| `models/ball_detection/TrackNetV4/checkpoints/best.pt` | 136,146,169 |

Extract the ZIP to get a complete, runnable tree. Cloning this repository alone gives
you all code, docs, tests and every other weight, but not those three files.

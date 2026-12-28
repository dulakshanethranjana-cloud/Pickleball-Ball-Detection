# models/tracking — no pretrained weights bundled

This folder is intentionally empty of checkpoints. No pretrained weights were
found in the available resources for the MonoTrack and SynthNet tracking
methods, and none were invented.

* `monotrack` — expects (none present): `court_detection_checkpoint*`,
  `pose_checkpoint*`, `tracknet_checkpoint*`, `hitnet_checkpoint*` under
  `models/tracking/monotrack/`. No checkpoints are published by the authors;
  HitNet must be trained on their dataset.
* `synthnet` — expects (none present): `hit_bounce_gru*`, `trajectory_fc*`,
  `ball_tracker_checkpoint*`, `camera_calibration*` under
  `models/tracking/synthnet/`. No pretrained weights are published; the
  networks must be trained on synthetic data and fine-tuned for pickleball.

Until assets exist, `tracking/monotrack/adapter.py` and
`tracking/synthnet/adapter.py` report UNAVAILABLE with the exact reasons, and
`main.py` exits with code 5. See `docs/MONOTRACK_SYNTHNET_INVESTIGATION.md`.

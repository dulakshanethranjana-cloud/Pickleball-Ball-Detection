"""Generate a synthetic calibrated dual-camera pickleball fixture.

The fixture is *synthetic* test data, not real footage: a rendered court
(world frame of calibration/court_model.py), a ballistic ball trajectory with
bounces, and two virtual cameras with known intrinsics/extrinsics.  Because
the camera poses are exact, the ground-truth 3D positions and 2D pixel centres
are known precisely, which lets the test matrix measure 3D reconstruction
error against truth.

Usage:
    python tools/make_synthetic_stereo.py [--out tests/fixtures/synthetic_dual]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration import CourtModel, Intrinsics, StereoCalibration, extrinsics_from_look_at  # noqa: E402

WIDTH, HEIGHT, FPS = 960, 540, 30.0
N_FRAMES = 100
HFOV_DEG = 45.0
BALL_RADIUS_M = 0.037

CAMERAS = {
    "camera1": {"eye": [-4.8, -5.8, 3.4], "target": [0.0, 0.8, 0.9]},
    "camera2": {"eye": [5.2, -5.2, 3.1], "target": [0.0, 0.8, 0.9]},
}

BG = (30, 80, 34)          # dark green surround
COURT_COLOR = (178, 120, 46)  # pickleball blue (BGR)
LINE_COLOR = (240, 240, 240)
NET_COLOR = (125, 125, 125)
NET_TOP_COLOR = (60, 60, 60)
BALL_OUTER = (0, 205, 250)
BALL_INNER = (135, 240, 255)


def build_stereo() -> tuple[StereoCalibration, dict]:
    poses = {}
    intr = {}
    for cid in ("camera1", "camera2"):
        c = CAMERAS[cid]
        R, t = extrinsics_from_look_at(np.array(c["eye"], float), np.array(c["target"], float))
        poses[cid] = (R, t)
        f = (WIDTH / 2.0) / np.tan(np.radians(HFOV_DEG) / 2.0)
        intr[cid] = Intrinsics(fx=float(f), fy=float(f), cx=(WIDTH - 1) / 2.0, cy=(HEIGHT - 1) / 2.0,
                               distortion=[0.0] * 5, width=WIDTH, height=HEIGHT, rms=0.0, source="synthetic_exact")
    stereo = StereoCalibration(camera1=intr["camera1"], camera2=intr["camera2"],
                               R1=poses["camera1"][0], t1=poses["camera1"][1],
                               R2=poses["camera2"][0], t2=poses["camera2"][1],
                               rms=0.0, source="synthetic_exact",
                               metadata={"synthetic": True, "hfov_deg": HFOV_DEG,
                                         "note": "Ground-truth virtual cameras rendered by tools/make_synthetic_stereo.py"})
    return stereo, poses


def simulate_trajectory(court: CourtModel) -> tuple[np.ndarray, list[dict]]:
    """Ballistic ball with gravity, light drag and floor bounces (simulation, not measurement)."""
    p = np.array([-0.40, -2.40, 1.10], float)
    v = np.array([0.15, 2.90, 3.30], float)
    r = BALL_RADIUS_M
    g, drag, rest, keep_h = 9.81, 0.05, 0.72, 0.92
    dt = 1.0 / FPS
    out = np.zeros((N_FRAMES, 3), float)
    bounces: list[dict] = []
    sub = 10
    h = dt / sub
    for i in range(N_FRAMES):
        out[i] = p
        for _ in range(sub):
            a = np.array([0.0, 0.0, -g]) - drag * np.linalg.norm(v) * v
            v = v + a * h
            p = p + v * h
            if p[2] < r:
                p[2] = r
                if v[2] < -0.5:
                    fr = (i + 1) / FPS
                    bounces.append({"frame": i + 1, "t": round(fr, 4), "x": round(float(p[0]), 4),
                                    "y": round(float(p[1]), 4), "speed_before_mps": round(float(np.linalg.norm(v)), 3)})
                    v[2] = -v[2] * rest
                    v[0] *= keep_h
                    v[1] *= keep_h
                else:
                    # rolling contact: no vertical motion, horizontal friction
                    v[2] = 0.0
                    v[0] *= 0.985
                    v[1] *= 0.985
    return out, bounces


def _project(stereo: StereoCalibration, cam: int, pts3d) -> tuple[np.ndarray, np.ndarray]:
    P = np.asarray(pts3d, float).reshape(-1, 3)
    return stereo.project(cam, P), stereo.depth(cam, P)


def _draw_polyline3d(img, stereo, cam, pts3d, color, thickness, closed=False):
    uv, depth = _project(stereo, cam, pts3d)
    ok = depth > 0.2
    # split into visible runs
    run = []
    runs = []
    for k in range(len(uv)):
        if ok[k] and -400 < uv[k, 0] < WIDTH + 400 and -400 < uv[k, 1] < HEIGHT + 400:
            run.append(uv[k])
        else:
            if len(run) >= 2:
                runs.append(np.array(run))
            run = []
    if len(run) >= 2:
        runs.append(np.array(run))
    for rr in runs:
        cv2.polylines(img, [np.round(rr).astype(np.int32)], closed, color, thickness, cv2.LINE_AA)


def _dense(p1, p2, n=40):
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    s = np.linspace(0.0, 1.0, n)[:, None]
    return p1[None, :] * (1 - s) + p2[None, :] * s


def draw_scene(stereo: StereoCalibration, cam: int, court: CourtModel, ball_pos) -> np.ndarray:
    img = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    corners = np.array(court.corners(), float)
    uv, depth = _project(stereo, cam, corners)
    if np.all(depth > 0.2):
        cv2.fillPoly(img, [np.round(uv).astype(np.int32)], COURT_COLOR, cv2.LINE_AA)
    for seg in court.line_segments():
        if seg["kind"] == "line":
            _draw_polyline3d(img, stereo, cam, _dense(seg["p1"], seg["p2"], 48), LINE_COLOR, 3)
    # net: posts, top cable with slight centre sag, vertical mesh
    hw = court.half_width
    for post in court.net_posts():
        _draw_polyline3d(img, stereo, cam, _dense(post, (post[0], post[1], court.net_height_post_m), 6), NET_COLOR, 4)

    def top_z(x):
        return court.net_height_post_m - (court.net_height_post_m - court.net_height_centre_m) * (1.0 - (x / hw) ** 2)

    xs = np.linspace(-hw, hw, 61)
    top = np.stack([xs, np.zeros_like(xs), np.array([top_z(x) for x in xs])], axis=1)
    _draw_polyline3d(img, stereo, cam, top, NET_TOP_COLOR, 3)
    for x in np.linspace(-hw + 0.12, hw - 0.12, 41):
        zt = top_z(x)
        _draw_polyline3d(img, stereo, cam, _dense((x, 0.0, zt), (x, 0.0, max(0.0, zt - 0.55)), 6), NET_COLOR, 1)
    for frac in (0.25, 0.5, 0.75):
        band = np.stack([xs, np.zeros_like(xs), np.array([top_z(x) * (1 - 0.18 * frac * 2.2) for x in xs])], axis=1)
        _draw_polyline3d(img, stereo, cam, band, NET_COLOR, 1)

    # ball sprite (shaded disc) at the exact projected centre
    b = np.asarray(ball_pos, float).reshape(1, 3)
    buv, bd = _project(stereo, cam, b)
    if bd[0] > 0.3:
        u, v = float(buv[0, 0]), float(buv[0, 1])
        rad = max(3.5, float(stereo.intrinsics(cam).fx * BALL_RADIUS_M / bd[0]))
        cxy = (int(round(u)), int(round(v)))
        cv2.circle(img, cxy, int(round(rad)), BALL_OUTER, -1, cv2.LINE_AA)
        hi = (int(round(u - 0.30 * rad)), int(round(v - 0.30 * rad)))
        cv2.circle(img, hi, max(1, int(round(0.45 * rad))), BALL_INNER, -1, cv2.LINE_AA)
    return img


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic calibrated dual-camera pickleball fixture")
    ap.add_argument("--out", default=str(ROOT / "tests" / "fixtures" / "synthetic_dual"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    court = CourtModel()
    stereo, _ = build_stereo()
    traj, bounces = simulate_trajectory(court)

    # ---- sanity: trajectory must be inside both views with smooth pixel motion ----
    gt_frames = []
    prev = {"camera1": None, "camera2": None}
    max_step = {"camera1": 0.0, "camera2": 0.0}
    for i in range(N_FRAMES):
        rec = {"frame": i, "t": round(i / FPS, 5), "p3d": [round(float(x), 5) for x in traj[i]]}
        for ci, cid in enumerate(("camera1", "camera2"), start=1):
            uv, d = _project(stereo, ci, traj[i])
            u, v = float(uv[0, 0]), float(uv[0, 1])
            vis = bool(d[0] > 0.3 and 12 <= u <= WIDTH - 12 and 12 <= v <= HEIGHT - 12)
            rec[cid] = {"u": round(u, 3), "v": round(v, 3),
                        "radius_px": round(float(stereo.intrinsics(ci).fx * BALL_RADIUS_M / d[0]), 3),
                        "depth_m": round(float(d[0]), 3), "visible": vis}
            if prev[cid] is not None:
                max_step[cid] = max(max_step[cid], float(np.hypot(u - prev[cid][0], v - prev[cid][1])))
            prev[cid] = (u, v)
        gt_frames.append(rec)
    for cid in ("camera1", "camera2"):
        assert all(f[cid]["visible"] for f in gt_frames), f"ball leaves {cid} view; adjust trajectory/cameras"
    print(f"[traj] start={np.round(traj[0], 2).tolist()} end={np.round(traj[-1], 2).tolist()} "
          f"z_max={traj[:, 2].max():.2f} m  bounces={len(bounces)}")
    print(f"[traj] max per-frame pixel step: camera1={max_step['camera1']:.1f}px camera2={max_step['camera2']:.1f}px")
    assert max(max_step.values()) < 45.0, "pixel motion too fast for tracking; slow the trajectory"

    for ci, cid in enumerate(("camera1", "camera2"), start=1):
        path = out / f"{cid}.mp4"
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
        assert vw.isOpened(), f"cannot open writer {path}"
        for i in range(N_FRAMES):
            vw.write(draw_scene(stereo, ci, court, traj[i]))
        vw.release()
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        print(f"[render] {path.name}: {n} frames, {WIDTH}x{HEIGHT} @ {FPS} fps, {path.stat().st_size / 1024:.0f} KB")
        assert n == N_FRAMES, f"written video has {n} frames, expected {N_FRAMES}"

    stereo.save(out / "stereo_calibration.json")
    gt = {
        "synthetic": True,
        "note": ("Synthetic fixture rendered by tools/make_synthetic_stereo.py: rendered court + simulated ballistic ball, "
                 "exact virtual cameras. NOT real footage; results on it measure plumbing and geometric accuracy only."),
        "units": "metres; world frame: origin court centre on floor, +X across, +Y along court, +Z up",
        "fps": FPS, "width": WIDTH, "height": HEIGHT, "frame_count": N_FRAMES, "ball_radius_m": BALL_RADIUS_M,
        "hfov_deg": HFOV_DEG,
        "cameras": {cid: {"eye_m": CAMERAS[cid]["eye"], "target_m": CAMERAS[cid]["target"],
                          "R": np.asarray(stereo.pose(i)[0]).tolist(), "t": np.asarray(stereo.pose(i)[1]).tolist()}
                    for i, cid in enumerate(("camera1", "camera2"), start=1)},
        "calibration_file": "stereo_calibration.json",
        "bounces": bounces,
        "frames": gt_frames,
    }
    with (out / "ground_truth.json").open("w", encoding="utf-8") as fh:
        json.dump(gt, fh, indent=1)
    print(f"[done] wrote {out / 'stereo_calibration.json'} and {out / 'ground_truth.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

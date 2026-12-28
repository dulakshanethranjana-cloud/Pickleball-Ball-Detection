"""Unit tests for Pickleball AI components (no cameras, no network).

Run:  python tests/test_units.py   (or double-click tests/run_unit_tests.bat)
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------- helpers
def _det(cx, cy, w=10.0, h=10.0, score=0.9):
    from detection.base import Detection
    return Detection(cx=cx, cy=cy, w=w, h=h, score=score, class_name="ball")


def _ball_sequence(n=40, gap=(18, 21), speed=8.0):
    """Ball moving left->right at constant speed with a short detection gap, plus a distractor."""
    frames = []
    for i in range(n):
        x = 200.0 + speed * i
        dets = []
        if not (gap[0] <= i <= gap[1]):
            dets.append(_det(x, 300.0, 12, 12, 0.9))
        dets.append(_det(640.0, 120.0, 14, 14, 0.3))
        frames.append((i / 30.0, dets))
    return frames


# ---------------------------------------------------------------------- config
REQUIRED_MODELS = ("tracknetv3", "tracknetv4", "yolo26n", "wasb_sbdt", "deimv2")
BASELINE_MODELS = ("yolov8n_ball", "yolo11n_ball")


def test_config_loading_and_combos():
    from config_loader import load_config, validate_config, deep_merge
    base = load_config(ROOT / "config" / "settings.yaml")
    assert validate_config(base) == [], validate_config(base)
    combos = sorted((ROOT / "config" / "combos").glob("*.yaml"))
    assert len(combos) == 25, len(combos)
    names = set()
    for c in combos:
        cfg = load_config(c)
        issues = validate_config(cfg)
        assert issues == [], (c.name, issues)
        if cfg["detection"]["model"] == "tracknetv4":
            # its checkpoint is a smoke artifact: it must validate, but stay labelled
            from detection.detection_manager import REGISTRY
            assert "SMOKE ARTIFACT" in REGISTRY["tracknetv4"]["checkpoint_kind"]
        assert cfg["_config_path"].endswith(c.name)
        names.add((cfg["detection"]["model"], cfg["tracking"]["method"], cfg["tracking"].get("motion_filter")))
    assert ("yolov8n_ball", "ocsort", "none") in names
    assert ("yolo11n_ball", "ocsort", "ukf") in names
    assert len(names) == 25, names
    used = {n[0] for n in names}
    assert set(REQUIRED_MODELS) <= used, sorted(used)
    # every recorded/synthetic test profile resolves and points at the same combo
    for combo in combos:
        for kind in ("recorded", "synthetic"):
            p = ROOT / "tests" / "configs" / f"{kind}_{combo.stem}.yaml"
            assert p.is_file(), p
            pc = load_config(p)
            assert pc["detection"]["model"] == load_config(combo)["detection"]["model"]
            assert pc["camera"]["mode"] == "files" and pc["display"]["show"] is False
            assert pc["calibration"]["mode"] == ("file" if kind == "synthetic" else "none")
    merged = deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 5}, "b": 3})
    assert merged == {"a": {"x": 1, "y": 5}, "b": 3}
    bad = dict(base)
    bad["detection"] = {"model": "nonexistent"}
    assert validate_config(bad), "unknown model id must be rejected"


# ---------------------------------------------------------------------- detection
def test_detector_parse_and_unloaded_state():
    from detection.base import DetectorBase, Detection
    from detection import available_models, verify_weights

    class _Arr:
        def __init__(self, a):
            self._a = np.asarray(a)

        def cpu(self):
            return self

        def numpy(self):
            return self._a

    class _Boxes:
        xyxy = _Arr([[10, 20, 24, 36], [100, 100, 100, 110]])
        conf = _Arr([0.9, 0.8])
        cls = _Arr([0.0, 0.0])

        def __len__(self):
            return len(self.conf._a)

    det = DetectorBase("dummy.pt", max_detections=5)
    det._model = SimpleNamespace(names={0: "ball"})
    out = det._parse([SimpleNamespace(boxes=_Boxes())])
    assert len(out) == 1, "zero-area box must be dropped"
    d = out[0]
    assert isinstance(d, Detection) and abs(d.cx - 17) < 1e-9 and abs(d.cy - 28) < 1e-9 and d.score == 0.9
    models = available_models()
    assert set(models) == set(REQUIRED_MODELS) | set(BASELINE_MODELS), sorted(models)
    rep = {r["model_id"]: r for r in verify_weights(ROOT)}
    assert set(rep) == set(models)
    # TrackNetV4: the official repo publishes no checkpoint. What ships is this project's
    # own 1-epoch smoke artifact, so it must verify by hash AND stay labelled as such.
    from detection import detector_tracknetv4 as tn4mod
    tn4 = rep["tracknetv4"]
    assert tn4["weights_available"] is True and tn4["exists"] and tn4["sha256_ok"], tn4
    assert tn4["bytes"] == 136146169 and tn4["sha256"] == tn4mod.SHA256, tn4
    assert "SMOKE ARTIFACT" in tn4["checkpoint_kind"], tn4
    assert "input-independent" in tn4["known_limitation"], tn4
    for mid, r in rep.items():
        if r["weights_available"]:
            assert r["exists"] and r["sha256_ok"], (mid, r)
            assert r["licence"] and r["output_kind"] in ("bbox", "heatmap"), (mid, r)
    # modified weights must be rejected without touching the original files
    from detection.base import DetectorError
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "fake.pt"
        tmp.write_bytes(b"not the real weights")
        bad = DetectorBase(tmp, expected_sha256="0" * 64)
        try:
            bad.load()
            raise AssertionError("integrity check did not fire")
        except DetectorError as exc:
            assert "integrity" in str(exc).lower() or "sha256" in str(exc).lower()


def test_empty_class_filter_accepts_every_checkpoint_class():
    """YOLO26n's fine-tuned checkpoint stores its single class as 'item', not 'ball'."""
    from detection.base import DetectorBase

    class _Arr:
        def __init__(self, a):
            self._a = np.asarray(a)

        def cpu(self):
            return self

        def numpy(self):
            return self._a

    class _Boxes:
        xyxy = _Arr([[10, 20, 24, 36], [100, 100, 120, 130]])
        conf = _Arr([0.9, 0.8])
        cls = _Arr([0.0, 0.0])

        def __len__(self):
            return 2

    results = [SimpleNamespace(boxes=_Boxes())]
    accept_all = DetectorBase("dummy.pt", class_names=())
    accept_all._model = SimpleNamespace(names={0: "item"})
    out = accept_all._parse(results)
    assert len(out) == 2 and {d.class_name for d in out} == {"item"}, out
    ball_only = DetectorBase("dummy.pt", class_names=("ball",))
    ball_only._model = SimpleNamespace(names={0: "item"})
    assert ball_only._parse(results) == [], "a non-empty filter must still drop other class names"


# ---------------------------------------------------------------------- five required ball detection models
def test_required_models_are_registered_not_replaced():
    from detection import REGISTRY
    from detection import detector_1, detector_2
    for mid in REQUIRED_MODELS:
        spec = REGISTRY[mid]
        for key in ("display_name", "short_name", "original_filename", "checkpoint_rel",
                    "architecture", "class", "output_kind", "licence"):
            assert spec.get(key), (mid, key)
        assert Path(ROOT / spec["checkpoint_rel"]).is_file() or not spec.get("weights_available", True), mid
    kinds = {mid: REGISTRY[mid]["output_kind"] for mid in REQUIRED_MODELS}
    assert kinds == {"tracknetv3": "heatmap", "tracknetv4": "heatmap", "yolo26n": "bbox",
                     "wasb_sbdt": "heatmap", "deimv2": "bbox"}, kinds
    # licences: DEIMv2 is non-commercial, the Ultralytics models are AGPL-3.0, the rest MIT
    assert "non-commercial" in REGISTRY["deimv2"]["licence"].lower()
    assert "AGPL-3.0" in REGISTRY["yolo26n"]["licence"]
    assert all("MIT" in REGISTRY[m]["licence"] for m in ("tracknetv3", "tracknetv4", "wasb_sbdt"))
    # the two original checkpoints survive as optional baselines, not as the primary models
    for mid in BASELINE_MODELS:
        assert REGISTRY[mid].get("role") == "optional baseline", mid
        assert (ROOT / REGISTRY[mid]["checkpoint_rel"]).is_file(), mid
    assert detector_1.MODEL_ID == "yolov8n_ball" and detector_2.MODEL_ID == "yolo11n_ball"
    # vendored official code + licences are preserved next to the weights
    for rel in ("models/ball_detection/TrackNetV3/third_party/TrackNetV3-master/model.py",
                "models/ball_detection/TrackNetV3/third_party/TrackNetV3-master/LICENSE",
                "models/ball_detection/TrackNetV4/third_party/TrackNetV4-main/LICENSE",
                "models/ball_detection/TrackNetV4/model/architecture.py",
                "models/ball_detection/WASB_SBDT/third_party/WASB-SBDT-main/src/models/hrnet.py",
                "models/ball_detection/WASB_SBDT/third_party/WASB-SBDT-main/src/configs/model/wasb.yaml",
                "models/ball_detection/DEIMv2/third_party/DEIMv2-main/engine/deim/deim.py",
                "models/ball_detection/DEIMv2/pretrained/DEIMv2_HGNetv2_ATTO_COCO/config.json"):
        assert (ROOT / rel).is_file(), rel


def test_tracknetv4_checkpoint_is_labelled_and_the_architecture_runs():
    from detection import DetectorError, build_detector
    from detection import detector_tracknetv4 as tn4
    from detection.nn_base import load_vendored_module
    from config_loader import load_config

    # The official repository publishes no checkpoint. What ships is this project's own
    # 1-epoch/8-sample CPU smoke artifact, so it is labelled everywhere and never claimed
    # to be a trained detector.
    assert tn4.WEIGHTS_AVAILABLE is True and tn4.SHA256
    assert "SMOKE ARTIFACT" in tn4.CHECKPOINT_KIND, tn4.CHECKPOINT_KIND
    assert "input-independent" in tn4.KNOWN_LIMITATION, tn4.KNOWN_LIMITATION
    assert tn4.TrackNetV4Detector.known_limitation == tn4.KNOWN_LIMITATION
    assert tn4.TrackNetV4Detector.checkpoint_kind == tn4.CHECKPOINT_KIND
    assert any("TrackNetV4/checkpoints/best.pt" in f for f in tn4.MISSING_FILES), tn4.MISSING_FILES

    ck = ROOT / tn4.CHECKPOINT_REL
    assert ck.is_file() and ck.stat().st_size == 136146169, ck
    prov = json.loads((ROOT / tn4.PROVENANCE_REL).read_text(encoding="utf-8"))
    assert prov["model"] == "TrackNetV4" and prov["method"] == "scratch"
    assert prov["epochs_completed"] == 1 and prov["config"]["max_samples"] == 8
    assert prov["config"]["device"] == "cpu" and prov["config"]["model_type"] == "TrackNetV4_TypeA"
    assert abs(prov["best_val_loss"] - 0.16119540482759476) < 1e-12, prov["best_val_loss"]

    # the recorded combo now resolves and loads, and its info carries the labels
    cfg = load_config(ROOT / "tests" / "configs" / "recorded_TrackNetV4_OCSORT.yaml")
    det = build_detector(cfg, ROOT)
    try:
        assert det.model_id == "tracknetv4" and det.loaded
        info = det.info()
        assert info["checkpoint_kind"] == tn4.CHECKPOINT_KIND
        assert info["known_limitation"] == tn4.KNOWN_LIMITATION
        assert info["output_kind"] == "heatmap" and info["frame_stack"] == 3
        assert "SMOKE-TEST" in info["provenance"], info["provenance"]
    finally:
        det.unload()

    # with the checkpoint absent the adapter must still refuse, naming the exact file
    ghost = tn4.TrackNetV4Detector(ROOT / "models/ball_detection/TrackNetV4/checkpoints/absent.pt")
    try:
        ghost.load()
        raise AssertionError("a missing TrackNetV4 checkpoint must be reported, not ignored")
    except DetectorError as exc:
        msg = str(exc)
        assert "no TrackNetV4 checkpoint present" in msg and "TrackNetV4/checkpoints/best.pt" in msg, msg

    # the preserved PyTorch port of the official architecture still builds and runs
    import torch
    arch = ROOT / "models" / "ball_detection" / "TrackNetV4" / "model" / "architecture.py"
    mod = load_vendored_module(arch, "test_tracknetv4_port")
    net = mod.TrackNetV4(height=288, width=512, fusion_layer_type="TypeA")
    params = sum(p.numel() for p in net.parameters())
    assert params == 11334149, params
    with torch.no_grad():
        out = net(torch.zeros(1, 9, 288, 512))
    assert tuple(out.shape) == (1, 3, 288, 512) and 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    x, penalty = net(torch.zeros(1, 9, 288, 512), return_motion_penalty=True)
    assert tuple(x.shape) == (1, 3, 288, 512) and penalty is not None


def test_heatmap_peak_threshold_and_synthesised_box():
    from detection.nn_base import NeuralDetectorBase, peak_from_heatmap
    hm = np.zeros((288, 512), np.float32)
    hm[100, 200] = 0.9
    px, py, pv = peak_from_heatmap(hm)          # float32, so compare the value with a tolerance
    assert (px, py) == (200, 100) and abs(pv - 0.9) < 1e-6, (px, py, pv)
    hm3 = np.zeros((3, 288, 512), np.float32)
    hm3[1, 50, 60] = 0.7
    assert peak_from_heatmap(hm3)[:2] == (60, 50)

    class _Stub(NeuralDetectorBase):
        model_id = "stub"
        display_name = "stub"
        output_kind = "heatmap"
        frame_stack = 3
        input_size = (512, 288)
        PEAK = 0.7

        def _build_net(self):
            return object()

        def _infer(self, stack, camera_id=None):
            assert len(stack) == 3, f"expected a 3-frame stack, got {len(stack)}"
            self.last_stack = list(stack)
            self.seen_camera = camera_id
            out = np.zeros((3, 288, 512), np.float32)
            out[-1, 144, 256] = self.PEAK
            return out

        def _to_detections(self, raw, frame_shape):
            return self._peak_detection(raw[-1], frame_shape)

    det = _Stub("fake.pt", threshold=0.5, heatmap_box_frac=0.01)
    det._net = object()                      # loaded state without reading any weights
    frame_a = np.zeros((720, 1280, 3), np.uint8)
    frame_b = np.full((720, 1280, 3), 7, np.uint8)
    frame_c = np.full((720, 1280, 3), 9, np.uint8)
    dets = det.detect(frame_a, camera_id="camera1")
    assert len(dets) == 1, dets
    d = dets[0]
    # the network centre maps to the frame centre and the box is synthesised, not predicted
    assert abs(d.cx - 640.0) < 1e-6 and abs(d.cy - 360.0) < 1e-6, (d.cx, d.cy)
    assert abs(d.w - 12.8) < 1e-6 and d.h == d.w and d.class_name == "ball"
    assert det.seen_camera == "camera1", "camera_id must reach _infer (per-camera background)"
    info = det.info()
    assert info["output_kind"] == "heatmap" and info["frame_stack"] == 3 and info["input_size"] == [512, 288]
    assert info["box_source"].startswith("synthesised") and "0.010" in info["box_source"]
    assert info["ultralytics_version"] is None and info["licence"] == "unknown"
    det.threshold = 0.95                     # a peak below the threshold yields nothing
    assert det.detect(frame_a, camera_id="camera1") == []
    det.threshold = 0.5
    # the two cameras interleave: each keeps its OWN window, neither view loses its history
    det.detect(frame_b, camera_id="camera2")
    assert len(det._stacks["camera2"]) == 3 and all(np.array_equal(f, frame_b) for f in det._stacks["camera2"])
    det.detect(frame_c, camera_id="camera1")
    assert np.array_equal(det._stacks["camera1"][0], frame_a) and np.array_equal(det._stacks["camera1"][-1], frame_c)
    det.detect(frame_a, camera_id="camera1")
    assert np.array_equal(det._stacks["camera1"][-2], frame_c), "camera1 must slide its own window"
    assert np.array_equal(det._stacks["camera1"][-1], frame_a)
    assert all(np.array_equal(f, frame_b) for f in det._stacks["camera2"]), "camera1 frames must not leak into camera2"
    det.reset_temporal()
    assert det._stacks == {}
    det.unload()
    assert not det.loaded and det._stacks == {}


def test_wasb_inverse_mapping_matches_the_official_affine():
    from detection.detector_wasb_sbdt import WasbSbdtDetector, _affine_to_net, HEIGHT, WIDTH
    ck = ROOT / "models" / "ball_detection" / "WASB_SBDT" / "pretrained" / "wasb_badminton_best.pth.tar"
    det = WasbSbdtDetector(ck)               # constructor only: no weights are read here
    assert (WIDTH, HEIGHT) == (512, 288) and det.input_size == (WIDTH, HEIGHT) and det.frame_stack == 3
    for (w, h) in ((1280, 720), (512, 288), (1920, 1080), (640, 480)):
        m = _affine_to_net((h, w))
        for sx, sy in ((w / 2.0, h / 2.0), (w * 0.25, h * 0.75), (0.0, 0.0), (float(w - 1), float(h - 1))):
            nx = float(m[0, 0] * sx + m[0, 2])
            ny = float(m[1, 1] * sy + m[1, 2])
            bx, by = det._heatmap_to_source(nx, ny, (w, h))
            assert abs(bx - min(max(sx, 0.0), w - 1.0)) < 0.05, (w, h, sx, sy, bx)
            assert abs(by - min(max(sy, 0.0), h - 1.0)) < 0.05, (w, h, sx, sy, by)
    # the uniform scale is the same on both axes: a square in the source stays a square in the net
    m = _affine_to_net((720, 1280))
    assert m[0, 0] == m[1, 1] and abs(m[0, 0] - WIDTH / 1280.0) < 1e-6


def test_build_detector_applies_the_five_model_configs():
    from detection import build_detector
    from config_loader import load_config
    combos = ROOT / "config" / "combos"

    y = build_detector(load_config(combos / "YOLO26n_OCSORT.yaml"), ROOT)
    assert y.model_id == "yolo26n" and y.loaded and y.class_names == (), "classes: [] must reach the detector"
    assert y.info()["raw_class_names"] == {0: "item"}
    assert y.info()["checkpoint_kind"].startswith("pickleball fine-tuned")
    assert y.info()["licence"].startswith("AGPL-3.0") and y.parameter_count() == 2504190
    y.unload()

    t3 = build_detector(load_config(combos / "TrackNetV3_OCSORT.yaml"), ROOT)
    assert t3.output_kind == "heatmap" and t3.frame_stack == 8 and t3.input_size == (512, 288)
    assert t3.threshold == 0.5 and t3.heatmap_box_frac == 0.01 and t3.parameter_count() == 11341000
    assert "pickleball" in t3.trained_on and "MIT" in t3.licence
    t3.unload()

    w = build_detector(load_config(combos / "WASB_SBDT_OCSORT.yaml"), ROOT)
    assert w.output_kind == "heatmap" and w.frame_stack == 3 and w.parameter_count() == 1481427
    assert w.threshold == 0.5 and "not pickleball" in w.trained_on
    w.unload()

    d = build_detector(load_config(combos / "DEIMv2_OCSORT.yaml"), ROOT)
    assert d.output_kind == "bbox" and d.input_size == (320, 320) and d.conf == 0.4
    assert d.parameter_count() == 508985 and d._ball_ids == [32] and d.class_names == ("sports ball",)
    assert "non-commercial" in d.licence.lower()
    d.unload()


# ---------------------------------------------------------------------- sync
def test_frame_synchronizer_pairing_and_dropped_frames():
    from camera.camera_sync import FrameSynchronizer
    s = FrameSynchronizer(tolerance_s=0.05)
    assert s.push("camera1", 0.000, "a0") == []
    p = s.push("camera2", 0.010, "b0")
    assert len(p) == 1 and p[0][4] == pytest_approx(0.010)
    s.push("camera1", 0.033, "a1")
    s.push("camera1", 0.066, "a2")
    p = s.push("camera2", 0.100, "b2")
    assert len(p) == 1 and p[0][1] == "a2" and p[0][3] == "b2"
    st = s.stats()
    assert st["paired"] == 2 and st["unmatched_camera1"] == 1 and st["unmatched_camera2"] == 0
    assert abs(st["max_delta_ms"] - 34.0) < 1e-6


def test_camera_reconnect_recovers_a_stalled_stream():
    """A camera that stops delivering frames is reopened a bounded number of times."""
    import time as _time
    from camera.camera_manager import LiveCamera

    class FakeCap:
        """read() fails `failures` times, then delivers frames."""

        def __init__(self, failures):
            self.failures = int(failures)
            self.reads = 0
            self.released = False

        def read(self):
            self.reads += 1
            if self.failures > 0:
                self.failures -= 1
                return False, None
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self):
            self.released = True

        def get(self, *_a, **_k):
            return 0

    never = 10 ** 6
    cam = LiveCamera("camera1", 0, max_reconnects=2, reconnect_after=3, reconnect_cooldown_s=0.0)
    dead = FakeCap(never)
    good = FakeCap(0)
    cam.cap = dead
    cam.open = lambda: _rebind(cam, good)
    assert cam._try_reconnect() is True
    assert cam.cap is good and dead.released is True
    assert cam.reconnects == 1 and cam.reconnect_attempts == 1 and cam.reconnect_failures == 0
    assert cam.reconnecting is False and cam.error == ""

    # a failed reopen is counted and reported, it never raises out of the capture thread
    def broken_open():
        raise RuntimeError("device is busy")
    cam.open = broken_open
    cam.cap = FakeCap(never)
    assert cam._try_reconnect() is False
    assert cam.reconnect_attempts == 2 and cam.reconnect_failures == 1
    assert "reconnect 2/2 failed" in cam.error and cam.cap is None and cam.reconnecting is False

    # the bound is respected: no further attempt is made
    assert cam._try_reconnect() is False and cam.reconnect_attempts == 2
    assert cam.stats()["reconnect"] == {"max_attempts": 2, "attempts": 2, "succeeded": 1,
                                        "failed": 1, "in_progress": False}

    # max_attempts: 0 disables reconnection completely
    off = LiveCamera("camera2", 1, max_reconnects=0, reconnect_after=2, reconnect_cooldown_s=0.0)
    off.cap = FakeCap(never)
    assert off._try_reconnect() is False and off.reconnect_attempts == 0

    # the capture thread itself reconnects and keeps delivering frames
    cam3 = LiveCamera("camera1", 0, max_reconnects=1, reconnect_after=3, reconnect_cooldown_s=0.0)
    dead3, live3 = FakeCap(never), FakeCap(0)
    cam3.cap = dead3
    cam3.open = lambda: _rebind(cam3, live3)
    cam3.start()
    frames: list = []
    deadline = _time.perf_counter() + 5.0
    while _time.perf_counter() < deadline and not frames:
        frames = cam3.pop_frames()
        _time.sleep(0.005)
    cam3.stop()
    assert frames and frames[0][1].shape == (480, 640, 3), frames
    assert cam3.reconnects == 1 and dead3.released is True and cam3.ended is False
    assert cam3.frames_read >= 1 and cam3.read_failures >= 3


def _rebind(cam, cap):
    """Stand-in for LiveCamera.open(): swap in a working capture object."""
    cam.cap = cap
    cam.width, cam.height, cam.actual_fps = 640, 480, 30.0
    return cam


def pytest_approx(v, tol=1e-9):
    class _A:
        def __eq__(self, other):
            return abs(other - v) <= tol
    return _A()


# ---------------------------------------------------------------------- trackers
def test_kalman_and_assignment_primitives():
    from tracking.kalman import KalmanBoxFilter, iou_matrix, center_distance_matrix, linear_assignment
    iou = iou_matrix(np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float), np.array([[0, 0, 10, 10], [52, 50, 62, 60]], float))
    assert abs(iou[0, 0] - 1.0) < 1e-9 and iou[1, 1] > 0.6 and iou[0, 1] == 0.0
    dist = center_distance_matrix(np.array([[5, 5, 2, 2]]), np.array([[5, 8, 2, 2], [50, 5, 2, 2]]))
    assert dist.shape == (1, 2) and abs(dist[0, 0] - 3.0) < 1e-9
    rows, cols, ur, uc = linear_assignment(np.array([[1.0, 100.0], [100.0, 2.0]]), max_cost=10.0)
    assert list(zip(rows, cols)) == [(0, 0), (1, 1)] and len(ur) == 0 and len(uc) == 0
    rows, cols, ur, uc = linear_assignment(np.array([[50.0, 60.0]]), max_cost=10.0)
    assert len(rows) == 0 and list(ur) == [0]
    kf = KalmanBoxFilter([0, 0, 10, 10], 0.0)
    kf.predict(0.1)
    kf.update([1.0, 0.5, 10.0, 10.0])
    assert kf.bbox[0] > 0.0 and kf.velocity[0] > 0.0, (kf.bbox, kf.velocity)
    xx, yy = kf.bbox[0], kf.bbox[1]
    assert abs(xx - 1.0) < 1.0 and abs(yy - 0.5) < 1.0


def test_trackers_keep_id_across_detection_gap():
    from tracking import build_tracker
    from tracking.base import select_primary
    for method in ("ocsort", "bytetrack", "ukf"):
        tr = build_tracker(method, {"tracking": {method: {}}})
        gap = (18, 21)
        ball_ids, gap_states, primary_ok = set(), [], True
        for i, (t, dets) in enumerate(_ball_sequence(gap=gap)):
            tracks = tr.update(dets, t)
            expected_x = 200.0 + 8.0 * i
            on_ball = [tk for tk in tracks if abs(tk.cx - expected_x) < 25.0 and abs(tk.cy - 300.0) < 25.0]
            assert len(on_ball) == 1, f"{method} frame {i}: expected one ball track, got {tracks}"
            ball = on_ball[0]
            ball_ids.add(ball.track_id)
            if gap[0] <= i <= gap[1]:
                gap_states.append(ball.state)
            else:
                assert ball.state == "tracked", f"{method} frame {i}: ball not tracked"
                p = select_primary(tracks)
                primary_ok &= p is not None and p.track_id == ball.track_id
        assert len(ball_ids) == 1, f"{method}: ball ID switched -> {ball_ids}"
        assert gap_states == ["coasted"] * (gap[1] - gap[0] + 1), f"{method}: {gap_states}"
        assert primary_ok, f"{method}: primary was not the ball track outside the gap"
        info = tr.info()
        assert info["name"] == method


def test_unavailable_adapters_report_truthfully():
    from tracking import build_tracker, method_table, describe_method, TrackerUnavailableError
    for method in ("monotrack", "synthnet"):
        try:
            build_tracker(method, {"_project_root": str(ROOT)})
            raise AssertionError(f"{method} should be unavailable")
        except TrackerUnavailableError as exc:
            msg = str(exc).lower()
            assert "not available" in msg and ("pretrained" in msg or "weights" in msg), msg
        d = describe_method(method, {}, ROOT)
        assert d["available"] is False and d["missing_assets"] and d["license"]
    rows = {r["method"]: r for r in method_table(ROOT)}
    assert rows["ocsort"]["available"] and rows["bytetrack"]["available"] and rows["ukf"]["available"]
    assert not rows["monotrack"]["available"] and not rows["synthnet"]["available"]


def test_ukf_motion_filter_states():
    from tracking import UKFMotionFilter, MotionEstimate
    from tracking.base import Track
    mf = UKFMotionFilter({})
    est = None
    for i in range(6):
        t = i / 30.0
        tr = Track(track_id=1, cx=100 + 6 * i, cy=200.0, w=10, h=10, score=0.9, confidence=0.9, state="tracked")
        est = mf.update(tr, t)
    assert isinstance(est, MotionEstimate) and est.state == "filtered"
    assert est.vx > 100.0, est.vx  # ~180 px/s
    pred = mf.update(None, 6 / 30.0)
    assert pred is not None and pred.state == "predicted"
    assert mf.update(None, 6 / 30.0 + 2.0) is None, "beyond prediction horizon must return None"


# ---------------------------------------------------------------------- calibration
def test_court_model_and_pose_from_corners():
    from calibration import CourtModel, extrinsics_from_look_at, default_intrinsics, StereoCalibration
    from calibration.auto_calibration import solve_pose_from_corners, build_stereo_from_court, _line_intersection
    court = CourtModel()
    assert court.region(0.5, -1.0) == "near_kitchen"
    assert court.region(0.5, 1.0) == "far_kitchen"
    assert court.region(0.5, -3.0) == "near_service"
    assert court.region(0.5, 5.0) == "far_service"
    assert court.region(4.0, 0.0) == "out"
    assert court.region(0.0, 1.0) == "on_line"
    assert court.region(court.half_width, 1.0) == "on_line"
    assert len([s for s in court.line_segments() if s["kind"] == "line"]) == 8

    eye = np.array([-6.0, -9.0, 4.0])
    R, t = extrinsics_from_look_at(eye, np.array([0.0, 1.0, 0.8]))
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1) < 1e-9
    assert np.allclose(-R.T @ t, eye, atol=1e-9)
    assert R[2, 0] > 0, "camera z axis must point toward the target (+Y from behind the court)"

    intr = default_intrinsics(1280, 720, hfov_deg=70.0)
    corners3d = np.array(court.corners(), float)
    uv = StereoCalibration(camera1=intr, camera2=intr, R2=R, t2=t).project(2, corners3d)
    sol = solve_pose_from_corners(uv, intr.K(), court)
    assert sol["reprojection_error_px"] < 1e-3, sol["reprojection_error_px"]
    assert np.allclose(sol["R"], R, atol=1e-3) and np.allclose(sol["t"], t, atol=1e-2)

    eye2 = np.array([7.0, -8.0, 3.5])
    R2, t2 = extrinsics_from_look_at(eye2, np.array([0.0, 1.2, 0.8]))
    st2 = StereoCalibration(camera1=intr, camera2=default_intrinsics(1280, 720, 66.0), R2=R2, t2=t2)
    uv2 = st2.project(2, corners3d)
    stereo = build_stereo_from_court(uv, uv2, (1280, 720), (1280, 720), 70.0, 66.0, court)
    c1, c2 = stereo.camera_center(1), stereo.camera_center(2)
    assert np.linalg.norm(c1 - eye) < 0.05 and np.linalg.norm(c2 - eye2) < 0.05, (c1, c2)
    val = stereo.validate()
    assert not val["ok"] and any("assumed" in i for i in val["issues"]), "assumed intrinsics must warn"

    from calibration.auto_calibration import order_corners_tl_tr_br_bl
    # Trapezoid-like quad where min/max (x+y, x-y) heuristics collide on one vertex.
    trap = np.array([[180.0, 200.0], [700.0, 260.0], [520.0, 420.0], [200.0, 400.0]], np.float32)
    o = order_corners_tl_tr_br_bl(trap)
    assert len({tuple(np.round(p, 1)) for p in o}) == 4, o
    assert np.allclose(o, [[180.0, 200.0], [700.0, 260.0], [520.0, 420.0], [200.0, 400.0]]), o


def test_stereo_calibration_roundtrip_and_rectify():
    from calibration import StereoCalibration, Intrinsics, extrinsics_from_look_at
    i1 = Intrinsics(fx=900, fy=900, cx=639.5, cy=359.5, width=1280, height=720, rms=0.2, source="test")
    i2 = Intrinsics(fx=910, fy=905, cx=640, cy=360, width=1280, height=720, rms=0.2, source="test")
    R1, t1 = extrinsics_from_look_at(np.array([-5.0, -8.0, 3.0]), np.array([0, 1, 1]))
    R2, t2 = extrinsics_from_look_at(np.array([5.0, -7.5, 3.0]), np.array([0, 1, 1]))
    st = StereoCalibration(camera1=i1, camera2=i2, R1=R1, t1=t1, R2=R2, t2=t2, rms=0.3, source="test")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cal.json"
        st.save(p)
        st2 = StereoCalibration.load(p)
    assert abs(st2.baseline_m() - st.baseline_m()) < 1e-9
    assert np.allclose(st2.project(2, np.array([[0.0, 1.0, 0.5]]))[0], st.project(2, np.array([[0.0, 1.0, 0.5]]))[0], atol=1e-6)
    rect = st.rectify(1280, 720)
    assert rect["map1x"].shape == (720, 1280) and rect["Q"].shape == (4, 4)
    assert st.validate()["ok"], st.validate()


# ---------------------------------------------------------------------- 3D
def test_triangulation_exact_and_outlier_rejection():
    from calibration import StereoCalibration, Intrinsics, extrinsics_from_look_at
    from trajectory import Triangulator
    i1 = Intrinsics(fx=1000, fy=1000, cx=480, cy=270, width=960, height=540, rms=0.0, source="test")
    i2 = Intrinsics(fx=1000, fy=1000, cx=480, cy=270, width=960, height=540, rms=0.0, source="test")
    R1, t1 = extrinsics_from_look_at(np.array([-4.8, -5.8, 3.4]), np.array([0.0, 0.8, 0.9]))
    R2, t2 = extrinsics_from_look_at(np.array([5.2, -5.2, 3.1]), np.array([0.0, 0.8, 0.9]))
    stereo = StereoCalibration(camera1=i1, camera2=i2, R1=R1, t1=t1, R2=R2, t2=t2, rms=0.0, source="test")
    tri = Triangulator(stereo)
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(30):
        X = np.array([rng.uniform(-2, 2), rng.uniform(-2, 4), rng.uniform(0.2, 2.5)])
        uv1 = stereo.project(1, X)[0] + rng.normal(0, 0.5, 2)
        uv2 = stereo.project(2, X)[0] + rng.normal(0, 0.5, 2)
        res = tri.triangulate(uv1, uv2)
        assert res.ok, res.message
        assert res.reproj_error_px < 4.0 and res.epipolar_error_px < 4.0, (res.reproj_error_px, res.epipolar_error_px)
        errs.append(float(np.linalg.norm(np.array(res.X) - X)))
    assert float(np.mean(errs)) < 0.08, np.mean(errs)
    X = np.array([0.3, 0.5, 2.0])
    bad = tri.triangulate(stereo.project(1, X)[0], stereo.project(2, X + np.array([3.0, -4.0, 1.0]))[0])
    assert not bad.ok, "mismatched rays must be rejected"
    behind = tri.triangulate(np.array([-500.0, -500.0]), np.array([-600.0, 400.0]))
    assert not behind.ok


def test_trajectory_3d_labels_coasting_and_floor_guard():
    from calibration import CourtModel
    from trajectory import Trajectory3DEstimator
    from trajectory.triangulation import TriangulationResult
    from trajectory.motion_prediction import predict_ballistic, fit_ballistic
    court = CourtModel()
    est = Trajectory3DEstimator({}, court=court)
    g = 9.81
    p0 = np.array([0.0, -1.0, 1.2])
    v0 = np.array([0.2, 2.0, 3.0])
    n = 20
    for i in range(n):
        t = i / 30.0
        X = p0 + v0 * t + np.array([0, 0, -0.5 * g * t * t])
        if X[2] < 0.037:
            break
        tri = TriangulationResult(ok=True, X=tuple(X), reproj_error_px=0.5, epipolar_error_px=0.3, confidence=0.9,
                                  depth1_m=6.0, depth2_m=7.0)
        wu = est.update(t, tri, tracking_confidence=0.9, sync_dt_s=0.002)
        assert wu.accepted and wu.measured is not None and wu.measured.state == "measured"
        assert wu.estimate is not None and wu.estimate.state == "estimated" and wu.estimate.source == "ukf_filtered"
    assert len(est.measured_history) >= 10
    t_last = (n - 1) / 30.0
    wu = est.update(t_last + 0.05, None, tracking_confidence=0.5)
    assert wu.measured is None and wu.estimate is not None and wu.estimate.state == "predicted"
    assert wu.estimate.source == "ukf_coasted" and not wu.accepted
    # coast until the predicted state reaches the floor: must be dropped, never reported below ground
    lost_msg = ""
    for k in range(2, 30):
        wu = est.update(t_last + 0.05 * k, None, tracking_confidence=0.5)
        if est.kf is None:
            lost_msg = wu.message
            break
        assert wu.estimate is not None and wu.estimate.z >= court.ball_radius_m - 0.06, wu.estimate.z
    assert est.kf is None and "floor" in lost_msg.lower(), lost_msg
    # estimated_input relabels the triangulated point and skips measured history
    est2 = Trajectory3DEstimator({}, court=court)
    tri = TriangulationResult(ok=True, X=(0.0, 0.0, 1.5), reproj_error_px=0.4, epipolar_error_px=0.2, confidence=0.8,
                              depth1_m=6.0, depth2_m=7.0)
    wu = est2.update(0.0, tri, estimated_input=True)
    assert wu.measured is not None and wu.measured.state == "estimated" and wu.measured.source == "triangulation_ukf2d"
    assert len(est2.measured_history) == 0

    # ballistic forecast shows a floor bounce and fit recovers initial conditions
    pts = predict_ballistic((0.0, -2.0, 0.8), (0.0, 2.0, 3.0), 0.0, horizon_s=0.8, step_s=0.02)
    zs = [p["z"] for p in pts]
    assert min(zs) < 0.2 and max(zs) > 0.5
    assert any(b["z"] < a["z"] - 0.02 for a, b in zip(pts[1:], pts[2:])), "expected a bounce (z rising after falling)"
    assert all(p["state"] == "predicted" for p in pts)
    samples = []
    for k in range(10):
        dt = k * 0.02
        p = p0 + v0 * dt + np.array([0, 0, -0.5 * g * dt * dt])
        samples.append((dt, float(p[0]), float(p[1]), float(p[2])))
    fit = fit_ballistic(samples)
    assert fit["rms_m"] < 1e-3 and np.allclose(fit["v0"], v0, atol=0.05) and abs(fit["gravity"] - g) < 0.01


def test_trajectory_2d_keeps_measured_and_estimated_separate():
    from tracking.base import Track
    from trajectory import Trajectory2D
    tr = Trajectory2D("camera1", max_points=50, max_age_s=2.0)
    tr.add_track(Track(track_id=1, cx=10, cy=20, w=8, h=8, confidence=0.9, state="tracked"), 0.0)
    tr.add_track(Track(track_id=1, cx=16, cy=20, w=8, h=8, confidence=0.8, state="coasted"), 1 / 30)
    tr.add_track(Track(track_id=1, cx=22, cy=20, w=8, h=8, confidence=0.9, state="tracked"), 2 / 30)
    assert tr.measured_points() == [(10.0, 20.0), (22.0, 20.0)]
    assert tr.estimated_points() == [(16.0, 20.0)]
    vx, vy = tr.velocity()
    assert abs(vx - (12.0 / (2 / 30))) < 1e-6 and abs(vy) < 1e-9
    tr.add_track(Track(track_id=1, cx=30, cy=20, w=8, h=8, state="tracked"), 3.0)
    assert len(tr.samples) == 1, "samples older than max_age_s must be dropped"


def test_dashboard_renders_all_states_without_error():
    from calibration import CourtModel
    from tracking.base import Track
    from trajectory import Trajectory3DEstimator
    from trajectory.trajectory_3d import Trajectory3DPoint, WorldUpdate
    from trajectory.triangulation import TriangulationResult
    from visualization import Dashboard, DashboardState
    dash = Dashboard(model_name="YOLOv8n-ball", tracker_name="ocsort", motion_filter="none",
                     source_label="UNIT TEST", court=CourtModel())
    frame = np.zeros((540, 960, 3), np.uint8)
    tr = Track(track_id=1, cx=300, cy=200, w=14, h=14, score=0.8, confidence=0.8, state="tracked", vx=120, vy=-40)
    est = Trajectory3DEstimator({}, court=CourtModel())
    tri = TriangulationResult(ok=True, X=(0.1, 0.3, 1.2), reproj_error_px=0.6, epipolar_error_px=0.4, confidence=0.85,
                              depth1_m=6.0, depth2_m=7.0)
    wu = est.update(0.0, tri, tracking_confidence=0.8)
    img = dash.render(DashboardState(frame_index=0, timestamp=0.0, frames=(frame, None), tracks=([tr], []),
                                     primaries=(tr, None), n_detections=(1, 0), world_update=wu,
                                     world_history_measured=list(est.measured_history),
                                     world_history_estimated=list(est.history),
                                     stats={"fps": 12.0, "frame_ms": 80.0, "detect_ms": 70.0, "track_ms": 1.2,
                                            "tri_ms": 2.0, "cpu_percent": 55.0, "rss_mb": 400.0, "dropped_pairs": 0},
                                     cameras={"camera1": "unit", "camera2": "none"},
                                     sync={"paired": 1, "dt_ms": 0.0, "sync_ok_ratio": 1.0, "status_camera1": "OK",
                                           "status_camera2": "N/A", "status_sync": "OK", "status_detector": "OK",
                                           "status_tracker": "OK", "status_calibration": "WARN"}))
    assert img.shape == (900, 1600, 3) and img.dtype == np.uint8 and int(img.max()) > 100
    # coasting state renders too (no measurement)
    wu2 = est.update(0.04, None, tracking_confidence=0.4)
    assert wu2.measured is None
    img2 = dash.render(DashboardState(frame_index=1, timestamp=0.04, frames=(frame, frame), tracks=([tr], [tr]),
                                      primaries=(tr, tr), n_detections=(0, 0), world_update=wu2,
                                      world_history_measured=list(est.measured_history),
                                      world_history_estimated=list(est.history), stats={}, cameras={}, sync={}))
    assert img2.shape == (900, 1600, 3)
    est.reset()
    assert est.update(0.0, None).message.startswith("no valid triangulation")


def test_device_selection_and_cuda_fallback():
    from hardware import (detect_hardware, is_cuda_device, resolve_device,
                          ultralytics_device_arg)
    cpu_hw = {"cuda": {"available": False, "reason": "unit test: no CUDA",
                       "device_count": 0, "devices": []}}
    gpu_hw = {"cuda": {"available": True, "reason": "CUDA available", "device_count": 2,
                       "devices": [{"index": 0, "name": "Fake GPU 0"},
                                   {"index": 1, "name": "Fake GPU 1"}]}}
    # auto: GPU when usable, CPU otherwise
    r = resolve_device("auto", hardware=cpu_hw)
    assert r["device"] == "cpu" and r["accelerator"] == "cpu" and r["fallback"] is False
    r = resolve_device("auto", hardware=gpu_hw)
    assert r["device"] == "cuda:0" and r["accelerator"] == "cuda" and r["fallback"] is False
    # explicit cpu always wins
    r = resolve_device("cpu", hardware=gpu_hw)
    assert r["device"] == "cpu" and r["accelerator"] == "cpu" and r["fallback"] is False
    # requested cuda on a CPU-only machine: safe CPU fallback, never an error
    r = resolve_device("cuda", hardware=cpu_hw)
    assert r["device"] == "cpu" and r["fallback"] is True and "CUDA" in r["reason"]
    r = resolve_device("cuda:1", hardware=gpu_hw)
    assert r["device"] == "cuda:1" and r["fallback"] is False
    r = resolve_device("cuda:7", hardware=gpu_hw)
    assert r["device"] == "cpu" and r["fallback"] is True
    r = resolve_device("tpu", hardware=gpu_hw)
    assert r["device"] == "cpu" and r["fallback"] is True
    # Ultralytics wants an integer index for CUDA and "cpu" for CPU
    assert ultralytics_device_arg("cuda:0") == 0 and ultralytics_device_arg("cuda:1") == 1
    assert ultralytics_device_arg("cpu") == "cpu"
    assert is_cuda_device("cuda:0") and not is_cuda_device("cpu")
    # live probe is internally consistent on this host (CPU-only or GPU)
    hw = detect_hardware()
    assert hw["recommended_device"] == ("cuda:0" if hw["cuda"]["available"] else "cpu")
    from config_loader import load_config, validate_config
    cfg = load_config(ROOT / "config" / "settings.yaml")
    assert cfg["detection"]["device"] == "auto" and validate_config(cfg) == []


def test_detector_cuda_error_falls_back_to_cpu():
    from detection.base import DetectorBase, DetectorError
    from detection.nn_base import NeuralDetectorBase

    class FakeUltralytics:
        def __init__(self):
            self.calls = []

        def predict(self, **kw):
            self.calls.append(kw.get("device"))
            if kw.get("device") != "cpu":
                raise RuntimeError("CUDA out of memory")
            return []

        def to(self, device):
            pass

    det = DetectorBase("unused.pt", device="cuda:0")
    det.device_requested = "cuda"
    det.device_reason = "requested cuda"
    det._model = FakeUltralytics()
    assert det.detect(np.zeros((16, 16, 3), dtype=np.uint8)) == []
    assert det.device == "cpu" and det.device_fallback is True
    assert "CUDA out of memory" in det.device_reason
    assert det._model.calls == [0, "cpu"]        # first attempt cuda:0 -> retried on cpu
    assert det.inference_failures == 0 and det.inference_calls == 1
    info = det.info()
    assert info["device"] == "cpu" and info["device_fallback"] is True

    class FakeNet:
        def to(self, device):
            pass

    class TinyNeural(NeuralDetectorBase):
        model_id = "tiny_unit"
        frame_stack = 3
        output_kind = "heatmap"
        input_size = (8, 8)

        def _build_net(self):
            return FakeNet()

        def _infer(self, stack, camera_id=None):
            self.attempts.append((id(stack), len(stack), str(self.device)))
            if str(self.device).startswith("cuda"):
                raise RuntimeError("CUDA error: device-side assert")
            return np.zeros((4, 4), np.float32)

        def _to_detections(self, raw, frame_shape):
            return []

    nd = TinyNeural("unused.pt", device="cuda:0")
    nd.attempts = []
    nd._net = FakeNet()
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    assert nd.detect(frame, camera_id="camera1") == []
    assert nd.device == "cpu" and nd.device_fallback is True
    assert len(nd.attempts) == 2
    assert nd.attempts[0][1] == 3 and nd.attempts[1][1] == 3
    assert nd.attempts[0][0] == nd.attempts[1][0]   # same frame window, not advanced twice
    assert nd.attempts[1][2] == "cpu"

    # load-time CUDA failure (e.g. OOM while moving weights to GPU) also retries on CPU
    import detection.detection_manager as dm

    class FakeCudaLoadDetector(DetectorBase):
        model_id = "fake_cuda_load"

        def load(self):
            if str(self.device).startswith("cuda"):
                raise DetectorError("CUDA out of memory while loading")
            self._model = object()
            return self

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "fake.pt"
        ckpt.write_bytes(b"fake checkpoint")
        key = "fake_cuda_load"
        dm.REGISTRY[key] = {
            "model_id": key, "display_name": "fake", "class": FakeCudaLoadDetector,
            "checkpoint_rel": str(ckpt), "sha256": None, "weights_available": True,
        }
        orig_resolve = dm.resolve_device

        def fake_resolve(requested=None, **kw):
            return {"requested": str(requested), "device": "cuda:0", "accelerator": "cuda",
                    "fallback": False, "reason": "unit test fake GPU", "cuda_available": True,
                    "hardware": {"cuda": {"available": True}}}

        try:
            dm.resolve_device = fake_resolve
            loaded = dm.build_detector({"detection": {"model": key, "device": "auto"}}, ROOT)
            assert loaded.device == "cpu" and loaded.device_fallback is True
            assert loaded.device_requested == "auto"
            assert "CUDA initialisation failed" in loaded.device_reason
        finally:
            dm.resolve_device = orig_resolve
            dm.REGISTRY.pop(key, None)


# ---------------------------------------------------------------------- camera selection / phone setup
def test_camera_classification_and_selection_rules():
    from camera.camera_detection import (CameraDevice, CameraUnavailableError, classify_name,
                                         select_cameras, select_two_cameras, scan_external_cameras)
    from camera.phone_streams import OFFICIAL_APPS

    # name classification: GoPro first, phone next, built-in explicitly recognised
    assert classify_name("GoPro Webcam") == "gopro"
    assert classify_name("GoPro Hero 12") == "gopro"
    assert classify_name("DroidCam Source 3") == "phone"
    assert classify_name("Iriun Webcam") == "phone"
    assert classify_name("Integrated Camera") == "builtin"
    assert classify_name("HP TrueVision HD Camera") == "builtin"
    assert classify_name("USB2.0 HD UVC WebCam") == "builtin"
    assert classify_name("EasyCamera") == "builtin"
    assert classify_name("USB Video Capture") == "other"
    assert classify_name(None) == "unknown"

    def dev(idx, name, kind, usable=True, url=None, app=""):
        return CameraDevice(index=idx, backend="dshow", name=name, kind=kind,
                            width=1280, height=720, fps=30.0, usable=usable,
                            url=url, app=app, transport="network" if url else "usb")

    builtin = dev(0, "Integrated Camera", "builtin")

    # Scenario A: two GoPros win, built-in is ignored and never selected
    g1 = dev(1, "GoPro Webcam 1", "gopro")
    g2 = dev(2, "GoPro Webcam 2", "gopro")
    sel = select_cameras([builtin, g1, g2])
    assert sel.scenario == "gopro_gopro" and sel.camera1 is g1 and sel.camera2 is g2
    assert any(i["kind"] == "builtin" and "NEVER" in i["not_selected_reason"] for i in sel.ignored)
    assert sel.to_dict()["laptop_webcam_excluded"] is True
    assert sel.to_dict()["camera1"]["role"] == "Camera 1"
    assert sel.to_dict()["camera2"]["connection"].startswith("USB")

    # Scenario B: one GoPro + phone (phone is a network stream or virtual camera)
    ph = dev(-1, "IP Webcam phone stream (192.168.1.50:8080)", "phone", url="http://192.168.1.50:8080/video", app="IP Webcam")
    sel = select_cameras([builtin, g1, ph, dev(3, "GoPro extra", "gopro", usable=False)])
    # extra GoPro is not usable, so still scenario B
    assert sel.scenario == "gopro_phone" and sel.camera1 is g1 and sel.camera2 is ph
    assert sel.to_dict()["camera2"]["connection"].startswith("Wi-Fi/LAN")
    assert "Scenario B" in sel.label

    # Scenario C: two phone streams, no GoPro
    ph2 = dev(-1, "DroidCam phone stream (192.168.1.51:4747)", "phone", url="http://192.168.1.51:4747/video", app="DroidCam")
    sel = select_cameras([builtin, ph, ph2])
    assert sel.scenario == "phone_phone" and sel.camera1 is ph and sel.camera2 is ph2
    assert "Scenario C" in sel.label
    assert select_two_cameras([builtin, ph, ph2]) == (ph, ph2)

    # STRICT: built-in webcam is never a fallback even when nothing else works
    try:
        select_cameras([builtin])
        raise AssertionError("built-in webcam must never be selected")
    except CameraUnavailableError as exc:
        msg = str(exc)
        assert "NEVER" in msg and "built-in" in msg.lower()
        assert "two external" in msg.lower() or "two external cameras" in msg.lower()

    # STRICT: one GoPro alone does not fall back to built-in; clear missing-phone error
    try:
        select_cameras([builtin, g1])
        raise AssertionError("one GoPro + builtin must not start")
    except CameraUnavailableError as exc:
        msg = str(exc)
        assert "phone" in msg.lower() and "Scenario B" in msg

    # STRICT: only one phone -> clear two-phone error
    try:
        select_cameras([builtin, ph])
        raise AssertionError("one phone + builtin must not start")
    except CameraUnavailableError as exc:
        assert "ONE external phone" in str(exc) or "one external phone" in str(exc).lower()

    # generic external USB camera / OBS are not eligible either
    other = dev(4, "USB Video Capture", "other")
    try:
        select_cameras([builtin, other, g1])
        raise AssertionError("only GoPro + phone are eligible")
    except CameraUnavailableError:
        pass
    # official app links exist for both Android and iPhone + PC clients; no APK bundled
    urls = " ".join(v["url"] for v in OFFICIAL_APPS.values())
    assert "play.google.com" in urls and "apps.apple.com" in urls
    assert all(v["url"].startswith("https://") for v in OFFICIAL_APPS.values())


def test_phone_stream_probing_and_discovery():
    import socket
    import threading
    import time as _time
    from camera.phone_streams import (default_stream_url, discover_phone_streams,
                                      probe_phone_url, subnet_hosts)

    assert default_stream_url("192.168.1.50", 8080) == "http://192.168.1.50:8080/video"
    assert default_stream_url("192.168.1.50", 4747) == "http://192.168.1.50:4747/video"
    assert "192.168.1.50" not in subnet_hosts("192.168.1.50")
    assert len(subnet_hosts("192.168.1.50")) == 253
    assert subnet_hosts("127.0.0.1") == []

    def serve_once(response: bytes):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(5)
        port = srv.getsockname()[1]
        stop = threading.Event()

        def run():
            srv.settimeout(2.0)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    break
                except OSError:
                    break
                try:
                    conn.settimeout(1.0)
                    try:
                        conn.recv(2048)
                    except Exception:
                        pass
                    conn.sendall(response)
                finally:
                    conn.close()
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return srv, port, stop

    # real local socket test: MJPEG headers accepted, HTML rejected
    srv, port, stop = serve_once(
        b"HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n--frame\r\n")
    try:
        res = probe_phone_url(f"http://127.0.0.1:{port}/video", connect_timeout_s=1.0, read_timeout_s=1.0)
        assert res.ok is True and "multipart" in res.content_type
    finally:
        stop.set()
        srv.close()
    srv, port, stop = serve_once(b"HTTP/1.0 200 OK\r\nContent-Type: text/html\r\n\r\n<html></html>")
    try:
        res = probe_phone_url(f"http://127.0.0.1:{port}/video", connect_timeout_s=1.0, read_timeout_s=1.0)
        assert res.ok is False and "not an MJPEG" in res.error
    finally:
        stop.set()
        srv.close()
    # RTSP OPTIONS probe
    srv, port, stop = serve_once(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\n\r\n")
    try:
        res = probe_phone_url(f"rtsp://127.0.0.1:{port}/live", connect_timeout_s=1.0, read_timeout_s=1.0)
        assert res.ok is True and res.content_type == "video/rtsp"
    finally:
        stop.set()
        srv.close()
    # closed port yields a clean error, never raises
    dead_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    dead_sock.bind(("127.0.0.1", 0))
    dead_port = dead_sock.getsockname()[1]
    dead_sock.close()
    res = probe_phone_url(f"http://127.0.0.1:{dead_port}/video", connect_timeout_s=0.3, read_timeout_s=0.3)
    assert res.ok is False and res.error

    # discovery with mocked probe: only working streams returned from LAN scan,
    # explicit failing streams reported with reason
    from camera.phone_streams import PhoneStream

    def fake_probe(url, *, connect_timeout_s=0.15, read_timeout_s=0.8):
        ok = ("192.168.1.50" in url and ":8080" in url) or ("192.168.1.51" in url and ":4747" in url)
        return PhoneStream(url=url, host=url.split("//")[1].split(":")[0],
                           port=int(url.split(":")[2].split("/")[0]),
                           app="IP Webcam" if ":8080" in url else "DroidCam",
                           ok=ok, error="" if ok else "connection refused")

    found = discover_phone_streams(auto_discover=True, hosts=["192.168.1.50", "192.168.1.51"],
                                   streams=["http://192.168.1.99:8080/video"], ports=[8080, 4747],
                                   scan_subnet=False, local_ip="127.0.0.1", probe_fn=fake_probe)
    good = [s for s in found if s.ok]
    bad = [s for s in found if not s.ok]
    assert {s.url for s in good} == {
        "http://192.168.1.50:8080/video", "http://192.168.1.51:4747/video"}
    assert len(bad) == 1 and bad[0].configured is True and "refused" in bad[0].error


def test_camera_manager_auto_selects_and_never_uses_builtin():
    import camera.camera_manager as cm
    from camera.camera_detection import CameraDevice

    builtin = CameraDevice(index=0, backend="dshow", name="Integrated Camera", kind="builtin",
                           width=1280, height=720, fps=30.0, usable=True)
    gopro = CameraDevice(index=1, backend="dshow", name="GoPro Webcam", kind="gopro",
                         width=1280, height=720, fps=30.0, usable=True)
    phone = CameraDevice(index=-1, backend="network", name="IP Webcam phone stream (192.168.1.50:8080)",
                         kind="phone", width=0, height=0, fps=0.0, usable=True,
                         url="http://192.168.1.50:8080/video", app="IP Webcam", transport="network")

    class FakeLive:
        init_calls = []

        def __init__(self, cam_id, source, *a, **kw):
            FakeLive.init_calls.append((cam_id, source, kw))
            self.cam_id, self.source = cam_id, source
            self.width, self.height, self.actual_fps = 1280, 720, 30.0

        def open(self):
            return self

        def start(self):
            pass

        def stop(self):
            pass

        def stats(self):
            return {"cam_id": self.cam_id, "source": self.source, "transport":
                    "network" if isinstance(self.source, str) else "usb"}

    orig_scan = cm.scan_external_cameras
    orig_live = cm.LiveCamera
    cm.scan_external_cameras = lambda _auto, _phone: [builtin, gopro, phone]
    cm.LiveCamera = FakeLive
    try:
        mgr = cm.CameraManager({"mode": "auto", "auto": {"width": 1280, "height": 720, "fps": 30},
                                "phone": {"streams": []}}, ROOT)
        mgr.open()
        try:
            assert mgr.selection is not None
            assert mgr.selection.scenario == "gopro_phone"
            src = mgr.source_info["sources"]
            assert src["camera1"]["name"] == "GoPro Webcam"
            assert src["camera1"]["role"] == "Camera 1" and src["camera1"]["kind"] == "gopro"
            assert src["camera2"]["name"].startswith("IP Webcam phone stream")
            assert src["camera2"]["url"] == "http://192.168.1.50:8080/video"
            assert src["camera2"]["kind"] == "phone"
            assert any(i["kind"] == "builtin" for i in mgr.selection.ignored)
            # indexed camera uses dshow; network stream passes URL string
            calls = {cid: (srcv, kw) for cid, srcv, kw in FakeLive.init_calls}
            assert calls["camera1"][0] == 1
            assert calls["camera2"][0] == "http://192.168.1.50:8080/video"
            lines = "\n".join(mgr.describe_assignment())
            assert "Scenario B" in lines and "Camera 1: GoPro Webcam" in lines
            assert "Camera 2:" in lines and "Wi-Fi/LAN" in lines
            assert mgr.status()["selection"]["scenario"] == "gopro_phone"
        finally:
            mgr.close()

        # Auto mode with only a built-in webcam never starts / never falls back
        cm.scan_external_cameras = lambda _auto, _phone: [builtin]
        mgr2 = cm.CameraManager({"mode": "auto"}, ROOT)
        try:
            mgr2.open()
            raise AssertionError("built-in-only auto mode must fail")
        except Exception as exc:
            assert "NEVER" in str(exc) or "never" in str(exc).lower()
        finally:
            mgr2.close()
    finally:
        cm.scan_external_cameras = orig_scan
        cm.LiveCamera = orig_live


def test_phone_setup_assets_and_cli_commands():
    import main
    from camera.phone_streams import OFFICIAL_APPS

    for key, app in OFFICIAL_APPS.items():
        qr = ROOT / app["qr"]
        assert qr.is_file() and qr.stat().st_size > 100, (key, qr)
        assert qr.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", qr
    assert (ROOT / "phone_setup" / "PHONE_CAMERA_SETUP.md").is_file()
    assert (ROOT / "phone_setup" / "OFFICIAL_APPS.json").is_file()
    assert (ROOT / "phone_setup" / "OPEN_PHONE_APP_LINKS.bat").is_file()
    assert (ROOT / "docs" / "CAMERA_SETUP.md").is_file()
    assert (ROOT / "check_cameras.bat").is_file()
    assert (ROOT / "tools" / "install_dependencies.py").is_file()
    p = main.build_parser()
    opts = {o.lstrip("-") for a in p._actions for o in a.option_strings}
    assert "check-cameras" in opts and "phone-url" in opts and "list-cameras" in opts
    assert "list-cameras" in opts


# ---------------------------------------------------------------------- runner
def main() -> int:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} unit tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Pickleball AI - entry point for the automated dual-camera 3D ball system.

Typical use (double-click run.bat or a tests/<combination>.bat):
    python main.py --config config/settings.yaml

Maintenance commands:
    python main.py --list-cameras           probe and list capture devices
    python main.py --list-models            list registered detection models
    python main.py --verify-weights         verify detection checkpoint integrity
    python main.py --list-combos            list every test combination + availability
    python main.py --config <yaml> --dry-run   load model/tracker/calibration, no cameras
    python main.py --config <yaml> --self-test static checks only (no heavy imports)
    python main.py --device auto|cpu|cuda  override config detection.device (default: auto)
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_DEPS = 3
EXIT_CAMERAS = 4
EXIT_TRACKER = 5
EXIT_RUNTIME = 6

REQUIRED_MODULES = [
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("yaml", "PyYAML"),
    ("scipy", "scipy"),
    ("torch", "torch"),
    ("ultralytics", "ultralytics"),
    ("psutil", "psutil"),
]


def _missing_modules() -> list[str]:
    missing = []
    for mod, pkg in REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pkg)
    return missing


def _load(path: str) -> dict:
    from config_loader import load_config
    return load_config(Path(path) if Path(path).is_absolute() else PROJECT_ROOT / path)


# ---------------------------------------------------------------------- commands
def cmd_list_models() -> int:
    from detection import available_models
    models = available_models()
    print(f"{'model_id':<14} {'display':<12} {'output':<8} {'weights':<8} {'checkpoint':<62} licence")
    for mid, spec in models.items():
        weights = "YES" if spec.get("weights_available", True) else "NO"
        print(f"{mid:<14} {spec['display_name']:<12} {spec.get('output_kind', 'bbox'):<8} {weights:<8} "
              f"{spec['checkpoint_rel']:<62} {spec.get('licence', 'unknown')[:60]}")
        print(f"{'':<14} {spec['architecture'][:150]}")
        if spec.get("checkpoint_kind"):
            print(f"{'':<14} checkpoint: {spec['checkpoint_kind']}")
        if spec.get("known_limitation"):
            print(f"{'':<14} limitation: {spec['known_limitation'][:200]}")
    unavailable = [m for m, s in models.items() if not s.get("weights_available", True)]
    if unavailable:
        print(f"\nNo weights available for: {', '.join(unavailable)} "
              "(adapter registered and runnable, but a checkpoint must be trained or supplied first).")
    return EXIT_OK


def cmd_verify_weights() -> int:
    from detection import verify_weights
    report = verify_weights(PROJECT_ROOT)
    all_ok = True
    for e in report:
        if not e.get("weights_available", True):
            print(f"[N/A]  {e['model_id']}  {e['display_name']} - no weights published or present")
            for mf in e.get("missing_files", []):
                print(f"       missing: {mf}")
            continue
        ok = e["exists"] and e.get("sha256_ok")
        all_ok = all_ok and ok
        print(f"[{'OK' if ok else 'FAIL'}] {e['model_id']}  {e['display_name']}")
        print(f"       checkpoint : {e['checkpoint']}")
        if e["exists"]:
            print(f"       bytes      : {e['bytes']}")
            print(f"       sha256     : {e.get('sha256')}")
            print(f"       sha256 ok  : {e.get('sha256_ok')}")
        else:
            print("       MISSING - restore the original trained weights file "
                  "(see models/ball_detection/WEIGHTS_MANIFEST.json)")
        if e.get("checkpoint_kind"):
            print(f"       kind       : {e['checkpoint_kind']}")
        if e.get("known_limitation"):
            print(f"       limitation : {e['known_limitation'][:200]}")
    print(f"\nVerified {sum(1 for e in report if e.get('weights_available', True))} of {len(report)} "
          f"registered models; {'all weights intact' if all_ok else 'SOME WEIGHTS MISSING OR MODIFIED'}")
    return EXIT_OK if all_ok else EXIT_DEPS


def _camera_scan_context(args) -> tuple[dict, dict, list[str]]:
    """Load camera config (auto + phone) for scanning/checking."""
    try:
        cfg = _load(getattr(args, "config", "config/settings.yaml") or "config/settings.yaml")
    except Exception:
        cfg = {}
    cam_cfg = dict(cfg.get("camera") or {})
    auto_cfg = dict(cam_cfg.get("auto") or {})
    phone_cfg = dict(cam_cfg.get("phone") or {})
    extra_urls = list(getattr(args, "phone_url", None) or [])
    if extra_urls:
        streams = [str(x) for x in (phone_cfg.get("streams") or [])]
        for u in extra_urls:
            if u not in streams:
                streams.append(u)
        phone_cfg["streams"] = streams
    return auto_cfg, phone_cfg, extra_urls


def _print_camera_table(devices) -> None:
    if not devices:
        print("  (no capture devices or phone streams were detected)")
        return
    print(f"  {'role/source':<44} {'kind':<8} {'connection':<44} {'status':<10} name")
    print("  " + "-" * 118)
    for d in devices:
        src = str(d.url) if d.url else f"index {d.index}"
        role = "EXCLUDED" if d.kind == "builtin" else ("ELIGIBLE" if d.kind in ("gopro", "phone") else "IGNORED")
        status = "USABLE" if d.usable else "OFFLINE"
        conn = d.connection_label
        note = d.error if d.error else ""
        print(f"  {role:<8} {src:<35} {d.kind:<8} {conn:<44} {status:<10} {d.name or 'unknown'}"
              + (f"  ({note})" if note else ""))


def _print_phone_help() -> None:
    from camera import OFFICIAL_APPS
    print("\nPhone-camera setup (official links + QR codes are in phone_setup/):")
    for key, app in OFFICIAL_APPS.items():
        print(f"  - {app['platform']:<16} {app['name']}: {app['url']}")
    print("  Guide: phone_setup/PHONE_CAMERA_SETUP.md  |  camera guide: docs/CAMERA_SETUP.md")
    print("  Android APKs are NOT redistributed (proprietary); install the app from the official store.")


def _camera_scan(args, *, verify_feeds: bool) -> int:
    from camera import (CameraUnavailableError, LiveCamera, scan_external_cameras,
                        select_cameras, go_pro_transport_status)
    auto_cfg, phone_cfg, extra_urls = _camera_scan_context(args)
    print("== Pickleball AI camera scan ==")
    print("Selection rules: A) GoPro+GoPro  B) GoPro+Phone  C) Phone+Phone. "
          "Laptop built-in webcams are NEVER used.")
    print("GoPro transport status:", json.dumps(go_pro_transport_status()))
    if extra_urls:
        print("Explicit --phone-url probes: " + ", ".join(extra_urls))
    print("\nScanning DirectShow devices and phone streams "
          "(auto_discover=%s, scan_subnet=%s) ..." % (
              bool(phone_cfg.get("auto_discover", True)), bool(phone_cfg.get("scan_subnet", True))))
    devices = scan_external_cameras(auto_cfg, phone_cfg)
    print("\nDetected devices / streams:")
    _print_camera_table(devices)
    builtins = [d for d in devices if d.kind == "builtin"]
    if builtins:
        print(f"\n[info] {len(builtins)} laptop built-in webcam(s) detected and permanently excluded "
              "(never selected, never used as fallback).")
    try:
        sel = select_cameras(devices)
    except CameraUnavailableError as exc:
        print("\n[CAMERA ERROR] " + str(exc))
        _print_phone_help()
        print("\nCAMERA CHECK: FAIL")
        return EXIT_CAMERAS
    print(f"\n[ok] Selection: {sel.label}  (scenario={sel.scenario})")
    for cid in ("camera1", "camera2"):
        rec = sel.to_dict()[cid]
        print(f"  {rec['role']}: {rec['name']} | type={rec['kind']} | connection={rec['connection']}")
    for ig in sel.ignored:
        print(f"  not selected: {ig.get('source')} {ig.get('name')} - {ig.get('not_selected_reason')}")
    if not verify_feeds:
        print("\nCAMERA CHECK: selected pair found (feed open verification skipped by --list-cameras).")
        return EXIT_OK
    print("\nVerifying both live camera feeds (opening and reading a frame) ...")
    ok_all = True
    width, height, fps = int(auto_cfg.get("width", 1280)), int(auto_cfg.get("height", 720)), int(auto_cfg.get("fps", 30))
    backend = str(auto_cfg.get("backend", "dshow"))
    net = phone_cfg.get("network") or {}
    open_timeout = float(net.get("open_timeout_s", phone_cfg.get("open_timeout_s", 8.0)))
    for cid, dev in (("camera1", sel.camera1), ("camera2", sel.camera2)):
        role = "Camera 1" if cid == "camera1" else "Camera 2"
        cam = LiveCamera(cid, dev.source_value, width, height, fps,
                         "ffmpeg" if dev.url else backend, max_reconnects=0,
                         open_timeout_s=open_timeout)
        try:
            cam.open()
            st = cam.stats()
            print(f"[OK]   {role}: {dev.name} | {dev.connection_label} | "
                  f"{cam.width}x{cam.height} @ {cam.actual_fps:.1f} fps | first frame verified")
            cam.stop()
        except Exception as exc:  # noqa: BLE001
            ok_all = False
            print(f"[FAIL] {role}: {dev.name} | {dev.connection_label} | {type(exc).__name__}: {exc}")
            cam.stop()
    print("\nCAMERA CHECK: " + ("PASS - two valid external camera feeds are ready." if ok_all
                                else "FAIL - at least one selected camera feed could not be opened."))
    if not ok_all:
        _print_phone_help()
    return EXIT_OK if ok_all else EXIT_CAMERAS


def cmd_list_cameras(args=None) -> int:
    if args is None:
        args = SimpleNamespace(config="config/settings.yaml", phone_url=[])
    return _camera_scan(args, verify_feeds=False)


def cmd_check_cameras(args) -> int:
    return _camera_scan(args, verify_feeds=True)


def cmd_list_combos() -> int:
    from config_loader import load_config
    from detection import available_models
    from tracking import describe_method
    models = available_models()
    combos = sorted((PROJECT_ROOT / "config" / "combos").glob("*.yaml"))
    print(f"{'combination':<34} {'model':<14} {'tracker':<10} {'motion':<6} {'available':<9} note")
    for c in combos:
        cfg = load_config(c)
        method = cfg["tracking"]["method"]
        desc = describe_method(method, cfg, PROJECT_ROOT)
        name = cfg.get("name") or c.stem
        model_id = cfg["detection"]["model"]
        spec = models.get(model_id, {})
        det_avail = bool(spec.get("weights_available", True))
        if det_avail:
            override = ((cfg["detection"].get("models") or {}).get(model_id) or {}).get("checkpoint")
            if override and not (PROJECT_ROOT / override).is_file():
                det_avail = False
                det_note = f"detection checkpoint not found: {override}"
            else:
                det_note = ""
        else:
            det_note = "; ".join(spec.get("missing_files") or ["detection weights not published"])
        trk_avail = bool(desc.get("available"))
        avail = det_avail and trk_avail
        note = det_note if not det_avail else ("" if trk_avail else (desc.get("reason") or "unavailable"))
        print(f"{name:<34} {model_id:<14} {method:<10} "
              f"{str(cfg['tracking'].get('motion_filter', 'none')):<6} {'YES' if avail else 'NO':<9} {note[:96]}")
    return EXIT_OK


def cmd_self_test(config_path: str) -> int:
    from config_loader import load_config, validate_config
    from detection import verify_weights, available_models
    from tracking import method_table
    from calibration.auto_calibration import load_or_build_calibration
    from calibration.court_model import CourtModel
    ok = True

    def check(cond: bool, label: str, detail: str = "") -> None:
        nonlocal ok
        ok = ok and bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""))

    print("== Pickleball AI self-test ==")
    missing = _missing_modules()
    check(not missing, "python dependencies", "missing: " + ", ".join(missing) if missing else f"python {sys.version.split()[0]}")
    from hardware import detect_hardware, describe_hardware
    hw = detect_hardware()
    check(True, "execution device", describe_hardware(hw))
    weights = verify_weights(PROJECT_ROOT)
    with_weights = [w for w in weights if w.get("weights_available", True)]
    check(all(w["exists"] and w.get("sha256_ok") for w in with_weights),
          "detection weights sha256 (models that have weights)",
          ", ".join(f"{w['model_id']}={'ok' if w['exists'] and w.get('sha256_ok') else 'BAD'}" for w in with_weights))
    models = available_models()
    required = ("tracknetv3", "tracknetv4", "yolo26n", "wasb_sbdt", "deimv2")
    missing_models = [m for m in required if m not in models]
    check(not missing_models, "five required ball detection models registered",
          "missing: " + ", ".join(missing_models) if missing_models else ", ".join(required))
    no_weights = [m for m, s in models.items() if not s.get("weights_available", True)]
    check(True, "models without published weights (reported, not failed)",
          ", ".join(no_weights) if no_weights else "none")
    try:
        cfg = load_config(config_path)
        issues = validate_config(cfg)
        check(not issues, f"config {config_path}", "; ".join(issues) if issues else f"model={cfg['detection']['model']} "
              f"tracker={cfg['tracking']['method']} motion_filter={cfg['tracking'].get('motion_filter', 'none')}")
    except Exception as exc:  # noqa: BLE001
        check(False, f"config {config_path}", str(exc))
        cfg = None
    rows = method_table(PROJECT_ROOT)
    check(all(r.get("method") for r in rows), "tracker methods",
          ", ".join(f"{r['method']}={'available' if r.get('available') else 'UNAVAILABLE'}" for r in rows))
    if cfg is not None:
        stereo, report = load_or_build_calibration(cfg, PROJECT_ROOT, None)
        print(f"[INFO] calibration mode={report.get('mode')} stereo={'loaded' if stereo is not None else 'not available'}"
              + (f" ({report.get('message')})" if report.get("message") else ""))
        court = CourtModel.from_dict(cfg.get("court"))
        check(abs(court.half_length - 6.7056) < 1e-3 and abs(court.half_width - 3.048) < 1e-3, "court dimensions",
              f"{court.length_m:.4f} m x {court.width_m:.4f} m")
    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return EXIT_OK if ok else EXIT_DEPS


def cmd_run(args) -> int:
    missing = _missing_modules()
    if missing:
        print("[error] missing Python packages: " + ", ".join(missing))
        print("        install them with:  pip install -r requirements.txt")
        return EXIT_DEPS
    from config_loader import validate_config
    from detection import DetectorError
    from camera import CameraUnavailableError
    from tracking import TrackerUnavailableError
    from pipeline import PickleballPipeline

    try:
        cfg = _load(args.config)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] cannot load config {args.config}: {exc}")
        return EXIT_CONFIG
    if getattr(args, "device", None):
        # explicit CLI override for benchmarking/ troubleshooting (auto | cpu | cuda[:N])
        cfg.setdefault("detection", {})["device"] = args.device
    issues = validate_config(cfg)
    if issues:
        print("[error] invalid configuration:")
        for i in issues:
            print("   -", i)
        return EXIT_CONFIG

    print("=" * 78)
    print(" Pickleball AI - Dual-Camera 3D Ball Detection, Tracking & Trajectory")
    print("=" * 78)
    print(f" config : {cfg.get('_config_path')}")
    print(f" combo  : {cfg.get('name')}")
    print(f" model  : {cfg['detection']['model']}   tracker: {cfg['tracking']['method']}"
          f"   motion filter: {cfg['tracking'].get('motion_filter', 'none')}")
    print(f" camera : mode={cfg['camera']['mode']}   calibration: mode={cfg['calibration']['mode']}")
    from hardware import describe_hardware, resolve_device
    sel_preview = resolve_device(str(cfg["detection"].get("device", "auto")))
    print(f" device : {sel_preview['device']}  (requested={sel_preview['requested']}; {sel_preview['reason']})")
    print(f" hardware: {describe_hardware(sel_preview['hardware'])}")

    pipeline = PickleballPipeline(cfg, PROJECT_ROOT)
    try:
        desc = pipeline.prepare(warmup=not args.no_warmup)
    except TrackerUnavailableError as exc:
        print("\n[unavailable] " + str(exc))
        print("This tracking combination cannot run in this build (no pretrained weights were invented).")
        return EXIT_TRACKER
    except DetectorError as exc:
        print("\n[error] detector: " + str(exc))
        return EXIT_DEPS
    except Exception as exc:  # noqa: BLE001
        print(f"\n[error] initialisation failed: {type(exc).__name__}: {exc}")
        return EXIT_RUNTIME
    m = desc["model"]
    print(f" [ok] detector loaded: {m.get('display_name')}  sha256={str(m.get('sha256'))[:16]}...  "
          f"params={m.get('parameters')}  classes={m.get('names')}  load={m.get('load_seconds')} s")
    print(f" [ok] execution device: {m.get('device')}  requested={m.get('device_requested') or 'auto'}"
          f"  fallback={bool(m.get('device_fallback'))}  ({m.get('device_reason') or 'n/a'})")
    print(f" [ok] tracker ready   : {desc['tracker'].get('name')}  motion_filter={desc['motion_filter']}")
    cal = desc["calibration"]
    if pipeline.stereo is None:
        print(f" [warn] calibration  : 3D unavailable ({cal.get('message', 'not configured')}) -> 2D tracking only")
    else:
        print(f" [ok] calibration    : source={cal.get('source')}  baseline={cal.get('baseline_m')} m")
        for w in cal.get("warnings", []):
            print(f"        warning: {w}")
    if args.dry_run:
        print("[dry-run] initialisation complete; cameras were not opened.")
        pipeline.detector.unload()
        return EXIT_OK

    try:
        summary = pipeline.run(display=not args.no_display, max_frames=args.max_frames,
                               duration_s=args.duration, quiet=False)
    except CameraUnavailableError as exc:
        print("\n[error] camera: " + str(exc))
        print("Run 'python main.py --check-cameras' (or double-click check_cameras.bat) for a full scan.")
        print("GoPro must be in USB Webcam mode; phone apps must be open and streaming on the same Wi-Fi.")
        print("Phone setup guide + QR codes: phone_setup/PHONE_CAMERA_SETUP.md. "
              "For recorded videos use cameras.mode: files.")
        return EXIT_CAMERAS
    except KeyboardInterrupt:
        print("\n[stopped] interrupted by user")
        return EXIT_OK
    except Exception as exc:  # noqa: BLE001
        print(f"\n[error] runtime failure: {type(exc).__name__}: {exc}")
        return EXIT_RUNTIME

    perf = summary["performance"]
    print("-" * 78)
    print(f" frames processed : {summary['frames_processed']}   runtime: {summary['runtime_s']} s")
    print(f" throughput       : {perf['fps_mean']} fps mean / {perf['fps_median']} fps median")
    print(f" timing per frame : total {perf['frame_ms_mean']} ms | detect {perf['detect_ms_mean']} ms | "
          f"track {perf['track_ms_mean']} ms | tri+3D {perf['tri_3d_ms_mean']} ms")
    print(f" resources        : cpu {perf['cpu_percent_mean']} %  rss max {perf['rss_mb_max']} MB")
    for cid, tf in summary["tracker_frames"].items():
        print(f" {cid}           : tracked={tf['tracked']} coasted={tf['coasted']} frames_with_primary={tf['frames_with_primary']}")
    w3 = summary["world_3d"]
    if w3["available"]:
        print(f" 3D               : measured={w3['measured_updates']} coasted={w3['coasted_updates']} "
              f"tri_ok={summary['triangulation']['ok']}/{summary['triangulation']['attempted']}"
              f"  recon_conf={w3['mean_reconstruction_confidence']}")
    print(f" sync             : mean dt {summary['sync']['mean_dt_ms']} ms, max dt {summary['sync']['max_dt_ms']} ms")
    for k, v in summary.get("outputs", {}).items():
        print(f" saved {k:<20}: {v}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pickleball AI - dual-camera 3D ball detection, tracking and trajectory reconstruction")
    p.add_argument("--config", default="config/settings.yaml", help="config YAML (default: config/settings.yaml)")
    p.add_argument("--list-cameras", action="store_true",
                   help="scan external cameras and phone streams, apply selection rules and exit")
    p.add_argument("--check-cameras", action="store_true",
                   help="scan + select external cameras and verify both live feeds (connection checker)")
    p.add_argument("--phone-url", action="append", default=[],
                   help="extra phone stream URL to probe, e.g. http://192.168.1.50:8080/video (repeatable)")
    p.add_argument("--list-models", action="store_true", help="list registered detection models and exit")
    p.add_argument("--verify-weights", action="store_true", help="verify model checkpoint sha256 and exit")
    p.add_argument("--list-combos", action="store_true", help="list test combinations with availability and exit")
    p.add_argument("--self-test", action="store_true", help="run static checks (config, weights, trackers, deps)")
    p.add_argument("--no-display", action="store_true", help="run headless (no dashboard window)")
    p.add_argument("--max-frames", type=int, default=None, help="stop after N frame pairs")
    p.add_argument("--duration", type=float, default=None, help="stop after N seconds of stream time")
    p.add_argument("--dry-run", action="store_true", help="load model/tracker/calibration only, do not open cameras")
    p.add_argument("--device", default=None,
                   help="execution device override: auto | cpu | cuda[:N] (default: config detection.device, auto)")
    p.add_argument("--no-warmup", action="store_true", help="skip detector warmup inference")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_models:
        return cmd_list_models()
    if args.verify_weights:
        return cmd_verify_weights()
    if args.list_cameras:
        return cmd_list_cameras(args)
    if args.check_cameras:
        return cmd_check_cameras(args)
    if args.list_combos:
        return cmd_list_combos()
    if args.self_test:
        return cmd_self_test(args.config)
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())

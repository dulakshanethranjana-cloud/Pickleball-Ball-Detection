"""Run every model x tracker combination on the recorded/synthetic fixtures and report metrics.

Tests (no physical cameras involved):
  * synthetic : rendered stereo pair + exact virtual cameras (tests/fixtures/synthetic_dual)
                -> detection/tracking accuracy vs ground truth, 3D reconstruction error,
                   prediction error, FPS, CPU, RAM.  SYNTHETIC data: geometric truth only.
  * recorded  : real pickleball clip, single camera, no labels (tests/fixtures/recorded/demo.mp4)
                -> detection counts, tracking continuity, ID switches, performance.  No accuracy vs GT.

Outputs: results/test_results/comparison/{synthetic,recorded}_<combo>.json,
         comparison_synthetic.csv, comparison_recorded.csv, comparison.md

Usage:
    python tools/run_test_matrix.py --suite all
    python tools/run_test_matrix.py --suite synthetic --combos YOLOv8n_ball_OCSORT,YOLO11n_ball_UKF
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config_loader import load_config  # noqa: E402
from detection import DetectorError  # noqa: E402
from pipeline import PickleballPipeline  # noqa: E402
from tracking import TrackerUnavailableError  # noqa: E402

GT_TOL_PX = 12.0
COMPARISON_DIR = ROOT / "results" / "test_results" / "comparison"


def _read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _dist(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "rmse": None, "median": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=float)
    return {"n": int(arr.size), "mean": round(float(arr.mean()), 4),
            "rmse": round(float(np.sqrt(np.mean(arr ** 2))), 4),
            "median": round(float(np.median(arr)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4), "max": round(float(arr.max()), 4)}


def _gt_interp(gt_frames: list[dict], t: float) -> np.ndarray | None:
    times = np.array([f["t"] for f in gt_frames])
    if t < times[0] or t > times[-1]:
        return None
    P = np.array([f["p3d"] for f in gt_frames])
    return np.array([np.interp(t, times, P[:, k]) for k in range(3)])


# ---------------------------------------------------------------------- evaluation
def evaluate_synthetic(summary: dict, gt: dict) -> dict:
    recs = _read_jsonl(summary["outputs"]["tracking_jsonl"])
    by_frame = {r["frame"]: r for r in recs}
    frames_gt = gt["frames"]
    n = len(frames_gt)

    det = {}
    trk = {}
    for cid in ("camera1", "camera2"):
        hits = missed = false_dets = total_dets = 0
        errs, scores = [], []
        for i in range(n):
            r = by_frame.get(i)
            g = frames_gt[i][cid]
            dets = r["detections"][cid] if r else []
            total_dets += len(dets)
            if not dets:
                missed += 1
                continue
            dd = [(_dist((d["cx"], d["cy"]), (g["u"], g["v"])), d["score"]) for d in dets]
            k = int(np.argmin([e for e, _ in dd]))
            e, s = dd[k]
            if e <= GT_TOL_PX:
                hits += 1
                errs.append(e)
                scores.append(s)
                false_dets += sum(1 for j, (ee, _) in enumerate(dd) if j != k and ee > GT_TOL_PX)
            else:
                false_dets += len(dets)
                missed += 1
        prec = hits / (hits + false_dets) if (hits + false_dets) else 0.0
        rec = hits / n if n else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        det[cid] = {"frames": n, "frames_with_detection_matching_gt": hits, "missed_frames": missed,
                    "false_detections": false_dets, "total_detections": total_dets,
                    "recall": round(rec, 4), "precision": round(prec, 4), "f1": round(f1, 4),
                    "mean_center_error_px": round(float(np.mean(errs)), 3) if errs else None,
                    "mean_score": round(float(np.mean(scores)), 3) if scores else None}

        # tracking
        prim_series = []
        for i in range(n):
            r = by_frame.get(i)
            p = r["primary"][cid] if r else None
            prim_series.append(p)
        present = [p for p in prim_series if p is not None]
        tracked = [p for p in present if p["state"] == "tracked"]
        errs_trk = [_dist((p["cx"], p["cy"]), (frames_gt[i][cid]["u"], frames_gt[i][cid]["v"]))
                    for i, p in enumerate(prim_series) if p is not None and p["state"] == "tracked"]
        errs_any = [_dist((p["cx"], p["cy"]), (frames_gt[i][cid]["u"], frames_gt[i][cid]["v"]))
                    for i, p in enumerate(prim_series) if p is not None]
        ids = sorted({p["track_id"] for p in present})
        switches = 0
        for a, b in zip(prim_series[:-1], prim_series[1:]):
            if a is not None and b is not None and a["track_id"] != b["track_id"]:
                switches += 1
        # re-acquisitions: primary present after a missing frame with a new track id
        reacq = 0
        last_id = None
        for i, p in enumerate(prim_series):
            if p is None:
                continue
            prev_missing = i > 0 and prim_series[i - 1] is None
            if prev_missing and last_id is not None and p["track_id"] != last_id:
                reacq += 1
            last_id = p["track_id"]
        trk[cid] = {"frames": n, "frames_with_primary": len(present), "tracked_frames": len(tracked),
                    "coasted_frames": len(present) - len(tracked), "continuity": round(len(present) / n, 4),
                    "tracked_coverage": round(len(tracked) / n, 4), "distinct_primary_ids": len(ids),
                    "id_switches": switches, "reacquisitions_new_id": reacq,
                    "mean_center_error_px_tracked": round(float(np.mean(errs_trk)), 3) if errs_trk else None,
                    "rmse_center_error_px_tracked": round(float(np.sqrt(np.mean(np.square(errs_trk)))), 3) if errs_trk else None,
                    "mean_center_error_px_all_primary": round(float(np.mean(errs_any)), 3) if errs_any else None,
                    "mean_confidence": round(float(np.mean([p["confidence"] for p in present])), 3) if present else None}

    # 3D
    raw_err, est_err, coast_err, pred_err = [], [], [], []
    pred_by_h = {0.1: [], 0.2: [], 0.3: []}
    n_measured = n_estimated = n_coasted = n_pred_points = 0
    recon_confs, tri_ok_frames, tri_attempts = [], 0, 0
    for i in range(n):
        r = by_frame.get(i)
        if not r:
            continue
        t = r["t"]
        gt_p = np.array(frames_gt[i]["p3d"], dtype=float)
        tri = r.get("triangulation")
        if tri is not None:
            tri_attempts += 1
            if tri.get("ok") and tri.get("X") is not None:
                tri_ok_frames += 1
                raw_err.append(float(np.linalg.norm(np.array(tri["X"], dtype=float) - gt_p)))
        w = r.get("world")
        if not w:
            continue
        m, e = w.get("measured"), w.get("estimate")
        if m is not None and m.get("state") == "measured":
            n_measured += 1
        if m is not None:
            est_err.append(float(np.linalg.norm(np.array([m["x"], m["y"], m["z"]]) - gt_p)))
        elif e is not None and e.get("state") == "estimated":
            n_estimated += 1
            est_err.append(float(np.linalg.norm(np.array([e["x"], e["y"], e["z"]]) - gt_p)))
        elif e is not None:
            n_coasted += 1
            coast_err.append(float(np.linalg.norm(np.array([e["x"], e["y"], e["z"]]) - gt_p)))
        if e is not None:
            recon_confs.append(float(w.get("reconstruction_confidence", 0.0)))
        for p in w.get("predicted") or []:
            t_rel = float(p["t"]) - t
            if t_rel <= 1e-6:
                continue
            gt_future = _gt_interp(frames_gt, p["t"])
            if gt_future is None:
                continue
            err = float(np.linalg.norm(np.array([p["x"], p["y"], p["z"]]) - gt_future))
            n_pred_points += 1
            pred_err.append(err)
            for h in (0.1, 0.2, 0.3):
                if abs(t_rel - h) <= 0.026:
                    pred_by_h[h].append(err)

    world3d = {
        "frames_measured_updates": n_measured, "frames_estimated_ukf_filtered": n_estimated,
        "frames_coasted_predicted": n_coasted, "prediction_points": n_pred_points,
        "tri_ok_frames": tri_ok_frames, "tri_attempts": tri_attempts,
        "raw_triangulation_error_m": _stats(raw_err),
        "ukf_state_error_m": _stats(est_err),
        "ukf_coasted_error_m": _stats(coast_err),
        "prediction_error_m": _stats(pred_err),
        "prediction_error_at_0.1s_m": _stats(pred_by_h[0.1]),
        "prediction_error_at_0.2s_m": _stats(pred_by_h[0.2]),
        "prediction_error_at_0.3s_m": _stats(pred_by_h[0.3]),
        "mean_reconstruction_confidence": round(float(np.mean(recon_confs)), 4) if recon_confs else None,
    }
    perf = dict(summary["performance"])
    return {"suite": "synthetic", "synthetic": True, "note": gt.get("note"),
            "frames_processed": summary["frames_processed"], "detection": det, "tracking": trk,
            "world_3d": world3d, "performance": perf, "session": summary["session"],
            "outputs": summary["outputs"]}


def evaluate_recorded(summary: dict) -> dict:
    recs = _read_jsonl(summary["outputs"]["tracking_jsonl"])
    n = len(recs)
    dets = [r["detections"]["camera1"] for r in recs]
    total = sum(len(d) for d in dets)
    frames_with = sum(1 for d in dets if d)
    scores = [d[0]["score"] for d in dets if d]
    prim = [r["primary"]["camera1"] for r in recs]
    present = [p for p in prim if p is not None]
    tracked = [p for p in present if p["state"] == "tracked"]
    ids = sorted({p["track_id"] for p in present})
    switches = 0
    for a, b in zip(prim[:-1], prim[1:]):
        if a is not None and b is not None and a["track_id"] != b["track_id"]:
            switches += 1
    # 2D motion smoothness from tracked samples: frame-to-frame acceleration of the primary centre
    acc = []
    pts = [(r["t"], p["cx"], p["cy"]) for r, p in zip(recs, prim) if p is not None and p["state"] == "tracked"]
    for (t0, x0, y0), (t1, x1, y1), (t2, x2, y2) in zip(pts[:-2], pts[1:-1], pts[2:]):
        if 0 < t1 - t0 < 0.1 and 0 < t2 - t1 < 0.1:
            v1x, v1y = (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
            v2x, v2y = (x2 - x1) / (t2 - t1), (y2 - y1) / (t2 - t1)
            acc.append(float(np.hypot(v2x - v1x, v2y - v1y)))
    speeds = [p.get("speed", 0.0) for p in tracked]
    return {
        "suite": "recorded_monocular", "synthetic": False,
        "note": ("Real recorded pickleball clip (tests/fixtures/recorded/demo.mp4), single camera, "
                 "NO ground-truth labels: only detection counts, tracking continuity and performance are reported."),
        "frames_processed": n,
        "detection": {"frames": n, "frames_with_detection": frames_with,
                      "detection_rate": round(frames_with / max(n, 1), 4), "total_detections": total,
                      "mean_detections_per_frame": round(total / max(n, 1), 3),
                      "mean_top_score": round(float(np.mean(scores)), 3) if scores else None},
        "tracking": {"frames_with_primary": len(present), "tracked_frames": len(tracked),
                     "coasted_frames": len(present) - len(tracked),
                     "continuity": round(len(present) / max(n, 1), 4),
                     "tracked_coverage": round(len(tracked) / max(n, 1), 4),
                     "distinct_primary_ids": len(ids), "id_switches": switches,
                     "mean_confidence": round(float(np.mean([p["confidence"] for p in present])), 3) if present else None,
                     "mean_speed_px_s_tracked": round(float(np.mean(speeds)), 1) if speeds else None,
                     "median_speed_px_s_tracked": round(float(np.median(speeds)), 1) if speeds else None,
                     "smoothness_accel_px_s2_mean": round(float(np.mean(acc)), 1) if acc else None,
                     "smoothness_accel_px_s2_p95": round(float(np.percentile(acc, 95)), 1) if acc else None},
        "performance": dict(summary["performance"]),
        "session": summary["session"], "outputs": summary["outputs"],
    }


# ---------------------------------------------------------------------- runner
def run_suite_combo(suite: str, combo: str) -> dict:
    cfg_path = ROOT / "tests" / "configs" / f"{suite}_{combo}.yaml"
    cfg = load_config(cfg_path)
    entry = {"combo": combo, "config": str(cfg_path.relative_to(ROOT)).replace("\\", "/"),
             "model": cfg["detection"]["model"], "method": cfg["tracking"]["method"],
             "motion_filter": cfg["tracking"].get("motion_filter", "none")}
    pipe = PickleballPipeline(cfg, ROOT)
    t0 = time.perf_counter()
    try:
        desc = pipe.prepare(warmup=True)
    except (TrackerUnavailableError, DetectorError) as exc:
        entry.update({"available": False, "reason": str(exc)})
        return entry
    entry["available"] = True
    entry["model_display_name"] = desc["model"].get("display_name")
    summary = pipe.run(display=False, quiet=True)
    entry["wall_s"] = round(time.perf_counter() - t0, 1)
    if suite == "synthetic":
        gt = json.loads((ROOT / "tests" / "fixtures" / "synthetic_dual" / "ground_truth.json").read_text(encoding="utf-8"))
        metrics = evaluate_synthetic(summary, gt)
    else:
        metrics = evaluate_recorded(summary)
    entry["metrics"] = metrics
    return entry


def _fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_reports(results: dict[str, list[dict]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suite, entries in results.items():
        for e in entries:
            (out_dir / f"{suite}_{e['combo']}.json").write_text(json.dumps(e, indent=2), encoding="utf-8")
        with (out_dir / f"comparison_{suite}.csv").open("w", encoding="utf-8") as fh:
            if suite == "synthetic":
                fh.write("combo,model,tracker,motion_filter,available,cam1_recall,cam1_precision,cam1_tracked_coverage,"
                         "cam2_recall,cam2_precision,cam2_tracked_coverage,id_switches_cam1,id_switches_cam2,"
                         "track_px_rmse_cam1,track_px_rmse_cam2,raw_tri_rmse_m,ukf_state_rmse_m,ukf_coasted_mean_m,"
                         "pred_err_0.2s_m,recon_conf,fps_mean,frame_ms_mean,detect_ms_mean,track_ms_mean,tri_ms_mean,"
                         "cpu_mean,rss_max_mb\n")
                for e in entries:
                    if not e.get("available"):
                        fh.write(f"{e['combo']},{e['model']},{e['method']},{e['motion_filter']},NO" + "," * 20 + "\n")
                        continue
                    m = e["metrics"]
                    d1, d2, t1, t2 = m["detection"]["camera1"], m["detection"]["camera2"], m["tracking"]["camera1"], m["tracking"]["camera2"]
                    w3, p = m["world_3d"], m["performance"]
                    row = [e["combo"], e["model"], e["method"], e["motion_filter"], "YES",
                           d1["recall"], d1["precision"], t1["tracked_coverage"], d2["recall"], d2["precision"],
                           t2["tracked_coverage"], t1["id_switches"], t2["id_switches"],
                           t1["rmse_center_error_px_tracked"], t2["rmse_center_error_px_tracked"],
                           w3["raw_triangulation_error_m"]["rmse"], w3["ukf_state_error_m"]["rmse"],
                           w3["ukf_coasted_error_m"]["mean"], w3["prediction_error_at_0.2s_m"]["mean"],
                           w3["mean_reconstruction_confidence"], p["fps_mean"], p["frame_ms_mean"],
                           p["detect_ms_mean"], p["track_ms_mean"], p["tri_3d_ms_mean"], p["cpu_percent_mean"], p["rss_mb_max"]]
                    fh.write(",".join(str(x) if x is not None else "" for x in row) + "\n")
            else:
                fh.write("combo,model,tracker,motion_filter,available,detection_rate,mean_det_per_frame,mean_top_score,"
                         "continuity,tracked_coverage,distinct_ids,id_switches,mean_confidence,accel_px_s2_p95,"
                         "fps_mean,frame_ms_mean,detect_ms_mean,track_ms_mean,cpu_mean,rss_max_mb\n")
                for e in entries:
                    if not e.get("available"):
                        fh.write(f"{e['combo']},{e['model']},{e['method']},{e['motion_filter']},NO" + "," * 15 + "\n")
                        continue
                    m = e["metrics"]
                    d, t, p = m["detection"], m["tracking"], m["performance"]
                    row = [e["combo"], e["model"], e["method"], e["motion_filter"], "YES", d["detection_rate"],
                           d["mean_detections_per_frame"], d["mean_top_score"], t["continuity"], t["tracked_coverage"],
                           t["distinct_primary_ids"], t["id_switches"], t["mean_confidence"],
                           t["smoothness_accel_px_s2_p95"], p["fps_mean"], p["frame_ms_mean"], p["detect_ms_mean"],
                           p["track_ms_mean"], p["cpu_percent_mean"], p["rss_mb_max"]]
                    fh.write(",".join(str(x) if x is not None else "" for x in row) + "\n")
    # markdown summary
    lines = ["# Automated test matrix (generated by tools/run_test_matrix.py)", "",
             f"Generated: {datetime.now().isoformat(timespec='seconds')}", "",
             "> Synthetic results use a rendered fixture with exact virtual cameras - they are NOT real-footage accuracy. "
             "Recorded results use a real clip WITHOUT ground-truth labels.", ""]
    if "synthetic" in results:
        lines += ["## Synthetic calibrated stereo fixture (100 frames, 2 cameras)", "",
                  "| Combination | Det recall c1/c2 | Det precision c1/c2 | Track coverage c1/c2 (tracked) | ID switches c1/c2 | Track rmse px c1/c2 | Raw tri rmse m | UKF state rmse m | Coast mean m | Pred err @0.2s m | Recon conf | FPS | frame ms | detect ms | track ms | tri+3D ms | CPU % | RSS MB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in results["synthetic"]:
            if not e.get("available"):
                lines.append(f"| {e['combo']} | UNAVAILABLE | {e.get('reason', '')[:80]} |" + " |" * 15)
                continue
            m = e["metrics"]
            d1, d2, t1, t2, w3, p = (m["detection"]["camera1"], m["detection"]["camera2"], m["tracking"]["camera1"],
                                     m["tracking"]["camera2"], m["world_3d"], m["performance"])
            lines.append("| " + " | ".join([
                e["combo"], f"{_fmt(d1['recall'],2)}/{_fmt(d2['recall'],2)}", f"{_fmt(d1['precision'],2)}/{_fmt(d2['precision'],2)}",
                f"{_fmt(t1['tracked_coverage'],2)}/{_fmt(t2['tracked_coverage'],2)}", f"{t1['id_switches']}/{t2['id_switches']}",
                f"{_fmt(t1['rmse_center_error_px_tracked'],2)}/{_fmt(t2['rmse_center_error_px_tracked'],2)}",
                _fmt(w3["raw_triangulation_error_m"]["rmse"]), _fmt(w3["ukf_state_error_m"]["rmse"]),
                _fmt(w3["ukf_coasted_error_m"]["mean"]), _fmt(w3["prediction_error_at_0.2s_m"]["mean"]),
                _fmt(w3["mean_reconstruction_confidence"]), _fmt(p["fps_mean"], 2), _fmt(p["frame_ms_mean"], 1),
                _fmt(p["detect_ms_mean"], 1), _fmt(p["track_ms_mean"], 2), _fmt(p["tri_3d_ms_mean"], 2),
                _fmt(p["cpu_percent_mean"], 1), _fmt(p["rss_mb_max"], 0)]) + " |")
        lines.append("")
    if "recorded" in results:
        lines += ["## Recorded real clip (monocular, no labels, 387 frames)", "",
                  "| Combination | Detection rate | Det/frame | Top score | Continuity | Tracked coverage | Distinct IDs | ID switches | Mean conf | Accel p95 px/s2 | FPS | frame ms | CPU % | RSS MB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in results["recorded"]:
            if not e.get("available"):
                lines.append(f"| {e['combo']} | UNAVAILABLE | {e.get('reason', '')[:80]} |" + " |" * 12)
                continue
            m = e["metrics"]
            d, t, p = m["detection"], m["tracking"], m["performance"]
            lines.append("| " + " | ".join([
                e["combo"], _fmt(d["detection_rate"], 2), _fmt(d["mean_detections_per_frame"], 2),
                _fmt(d["mean_top_score"], 2), _fmt(t["continuity"], 2), _fmt(t["tracked_coverage"], 2),
                str(t["distinct_primary_ids"]), str(t["id_switches"]), _fmt(t["mean_confidence"], 2),
                _fmt(t["smoothness_accel_px_s2_p95"], 0), _fmt(p["fps_mean"], 2), _fmt(p["frame_ms_mean"], 1),
                _fmt(p["cpu_percent_mean"], 1), _fmt(p["rss_mb_max"], 0)]) + " |")
        lines.append("")
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the model x tracker test matrix on the project fixtures")
    ap.add_argument("--suite", choices=["synthetic", "recorded", "all"], default="all")
    ap.add_argument("--combos", default="", help="comma-separated combo names (default: every combo in config/combos)")
    ap.add_argument("--out-dir", default=str(COMPARISON_DIR))
    args = ap.parse_args(argv)
    combos = [c.strip() for c in args.combos.split(",") if c.strip()] or sorted(
        p.stem for p in (ROOT / "config" / "combos").glob("*.yaml"))
    suites = ["synthetic", "recorded"] if args.suite == "all" else [args.suite]
    out_dir = Path(args.out_dir)
    results: dict[str, list[dict]] = {}
    for suite in suites:
        results[suite] = []
        for i, combo in enumerate(combos, start=1):
            print(f"[{suite} {i}/{len(combos)}] {combo} ...", flush=True)
            t0 = time.perf_counter()
            try:
                entry = run_suite_combo(suite, combo)
            except Exception as exc:  # noqa: BLE001 - keep the matrix running and report the failure
                entry = {"combo": combo, "available": True, "error": f"{type(exc).__name__}: {exc}"}
                print(f"   ERROR {entry['error']}", flush=True)
            else:
                if entry.get("available"):
                    m = entry["metrics"]
                    p = m["performance"]
                    extra = f" fps={p['fps_mean']:.1f}"
                    if suite == "synthetic":
                        w3 = m["world_3d"]
                        extra += (f" det_rec={m['detection']['camera1']['recall']:.2f}/{m['detection']['camera2']['recall']:.2f}"
                                  f" track_cov={m['tracking']['camera1']['tracked_coverage']:.2f}/{m['tracking']['camera2']['tracked_coverage']:.2f}"
                                  f" ukf_rmse={w3['ukf_state_error_m']['rmse']} raw_rmse={w3['raw_triangulation_error_m']['rmse']}"
                                  f" pred0.2={w3['prediction_error_at_0.2s_m']['mean']}")
                    else:
                        extra += (f" det_rate={m['detection']['detection_rate']:.2f} continuity={m['tracking']['continuity']:.2f}"
                                  f" ids={m['tracking']['distinct_primary_ids']} switches={m['tracking']['id_switches']}")
                    print(f"   done in {time.perf_counter() - t0:.1f}s{extra}", flush=True)
                else:
                    print(f"   UNAVAILABLE: {entry.get('reason', '')[:100]}", flush=True)
            results[suite].append(entry)
            write_reports({suite: results[suite]}, out_dir / "_partial")  # checkpoint each finished run
            gc.collect()
    write_reports(results, out_dir)
    partial = out_dir / "_partial"
    if partial.is_dir():
        for p in partial.iterdir():
            p.unlink()
        partial.rmdir()
    print(f"[done] reports in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

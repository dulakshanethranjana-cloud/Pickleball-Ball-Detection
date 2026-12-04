"""Build and serve a local human-review UI for court-line labels.

The reviewer sees the image with candidate polygons, can accept, reject, skip,
mark an image as a negative (no visible court lines), delete individual
instances, or change an instance's class.  Polygon vertex editing stays in
Labelme/CVAT; this UI is for fast acceptance/correction and is deliberately
local-only.

Examples
--------
    python tools/court_line_review_web.py build --root data/court_lines/raw
    python tools/court_line_review_web.py serve --root data/court_lines/raw --port 8765
    python tools/court_line_review_web.py report --root data/court_lines/raw
    python tools/court_line_review_web.py annotate --root data/court_lines/raw \
        --image foo.jpg --classes 0,0,1,2 --accept

Keys in the browser: A accept, R reject, S skip, N negative, left/right navigate.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import threading
import urllib.parse
from collections import Counter
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from court_line_dataset import COURT_LINE_CLASSES, IMAGE_SUFFIXES, parse_seg_line  # noqa: E402
from court_line_sources import read_json, write_json  # noqa: E402

COLOURS = {
    0: (0, 0, 255),
    1: (0, 200, 0),
    2: (255, 128, 0),
    3: (0, 255, 255),
    4: (255, 0, 255),
}
STATUS_PENDING = "pending"
STATUS_ACCEPTED = "accepted"
STATUS_REJECTED = "rejected"
STATUS_SKIPPED = "skipped"
STATUS_NEGATIVE = "negative"
FINISHED = {STATUS_ACCEPTED, STATUS_REJECTED, STATUS_NEGATIVE}
STATUS_FILE = "review_status_web.json"
EVENT_FILE = "review_events.jsonl"
QUEUE_FILE = "review_queue.json"
REPORT_JSON = "annotation_review_report.json"
REPORT_MD = "annotation_review_report.md"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_statuses(root: Path) -> dict[str, dict]:
    combined: dict[str, dict] = {}
    for filename in ("review_status.json", STATUS_FILE):
        payload = read_json(root / filename)
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, dict) and isinstance(value.get("status"), str):
                    combined.setdefault(key, {}).update(value)
                    combined[key].setdefault("sources", [])
                    combined[key]["sources"].append(filename)
    return combined


def save_statuses(root: Path, statuses: dict[str, dict]) -> None:
    write_json(
        root / STATUS_FILE,
        {
            "updated_at": now(),
            "items": statuses,
            "note": "Written by tools/court_line_review_web.py",
        },
    )
    # Also keep the flat structure the OpenCV reviewer understands.
    write_json(root / "review_status.json", statuses)


def read_label_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    instances: list[dict] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        class_id, polygon, issues = parse_seg_line(line, line_no)
        if class_id is None or polygon is None:
            instances.append(
                {
                    "index": len(instances),
                    "class_id": None,
                    "class_name": "invalid",
                    "points": [],
                    "issues": [issue.message for issue in issues],
                    "raw": line,
                }
            )
            continue
        instances.append(
            {
                "index": len(instances),
                "class_id": int(class_id),
                "class_name": COURT_LINE_CLASSES[int(class_id)],
                "points": [[round(float(x), 6), round(float(y), 6)] for x, y in polygon],
                "issues": [issue.message for issue in issues],
                "raw": line,
            }
        )
    return instances


def proposal_path(root: Path, image: Path) -> tuple[Path, str]:
    assisted = root / "labels_assisted" / f"{image.stem}.txt"
    labels = root / "labels" / f"{image.stem}.txt"
    if assisted.exists():
        return assisted, "labels_assisted"
    if labels.exists():
        return labels, "labels"
    return labels, "none"


def load_manifest(root: Path) -> dict[str, dict]:
    payload = read_json(root / "dataset_manifest.json") or {}
    entries = payload.get("images") if isinstance(payload, dict) else None
    mapping: dict[str, dict] = {}
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        raw_path = entry.get("raw_path")
        if raw_path:
            mapping[Path(raw_path).name] = entry
    return mapping


def build_queue(root: Path, include_finished: bool = False) -> list[dict]:
    images_dir = root / "images"
    statuses = load_statuses(root)
    manifest = load_manifest(root)
    queue: list[dict] = []
    if not images_dir.is_dir():
        return queue
    for index, image in enumerate(sorted(images_dir.iterdir())):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path, source = proposal_path(root, image)
        instances = read_label_lines(label_path)
        status = statuses.get(image.name, {}).get("status", STATUS_PENDING)
        has_labels = (root / "labels" / f"{image.stem}.txt").exists()
        meta = manifest.get(image.name, {})
        if status in FINISHED and not include_finished:
            continue
        queue.append(
            {
                "index": len(queue),
                "image": image.name,
                "image_path": str(image),
                "label_source": source,
                "label_instances": len(instances),
                "has_final_label": has_labels,
                "status": status,
                "classes": dict(
                    Counter(
                        instance["class_name"]
                        for instance in instances
                        if instance["class_id"] is not None
                    )
                ),
                "license": meta.get("license") or "unknown",
                "author": meta.get("author") or "",
                "source_url": meta.get("source_url") or "",
                "court_id": meta.get("court_id") or "",
                "court_detected": meta.get("court_detected"),
                "court_score": meta.get("court_score"),
            }
        )
    return queue


def write_queue(root: Path, queue: list[dict]) -> None:
    write_json(
        root / QUEUE_FILE,
        {
            "generated_at": now(),
            "root": str(root.resolve()),
            "items": queue,
            "counts": dict(Counter(item["status"] for item in queue)),
        },
    )


def draw_overlay(root: Path, image_name: str) -> Path:
    image_path = root / "images" / image_name
    label_path, _ = proposal_path(root, image_path)
    preview_dir = root / "previews_review"
    preview_dir.mkdir(parents=True, exist_ok=True)
    target = preview_dir / f"{Path(image_name).stem}.jpg"
    buffer = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode {image_name}")
    overlay = image.copy()
    for instance in read_label_lines(label_path):
        if instance["class_id"] is None:
            continue
        points = np.asarray(instance["points"], dtype=np.float64)
        if len(points) < 3:
            continue
        pixels = np.column_stack(
            [points[:, 0] * image.shape[1], points[:, 1] * image.shape[0]]
        ).astype(np.int32)
        colour = COLOURS.get(instance["class_id"], (255, 255, 255))
        cv2.fillPoly(overlay, [pixels], colour)
        cv2.polylines(image, [pixels], True, colour, 2, cv2.LINE_AA)
    image = cv2.addWeighted(overlay, 0.35, image, 0.65, 0)
    y = 24
    for class_id, name in enumerate(COURT_LINE_CLASSES):
        colour = COLOURS.get(class_id, (255, 255, 255))
        cv2.rectangle(image, (10, y - 14), (26, y + 2), colour, -1)
        cv2.putText(image, name, (32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        y += 22
    if not cv2.imwrite(str(target), image):
        raise RuntimeError(f"cannot write preview {target}")
    return target


def apply_action(
    root: Path,
    image_name: str,
    action: str,
    *,
    classes: Optional[dict[int, int]] = None,
    deleted: Optional[list[int]] = None,
    note: str = "",
) -> dict:
    image_path = root / "images" / image_name
    if not image_path.exists():
        raise FileNotFoundError(image_name)
    statuses = load_statuses(root)
    label_root = root / "labels"
    label_root.mkdir(parents=True, exist_ok=True)
    label_path, source = proposal_path(root, image_path)
    state = statuses.get(image_name, {})
    state.update({"updated_at": now(), "label_source": source})
    result: dict[str, Any] = {"image": image_name, "action": action, "status": state.get("status")}

    if action in {STATUS_REJECTED, STATUS_SKIPPED}:
        state["status"] = action
    elif action == STATUS_NEGATIVE:
        target = label_root / f"{image_path.stem}.txt"
        target.write_text("", encoding="utf-8")
        state.update({"status": STATUS_NEGATIVE, "class_counts": {}})
        result["label_written"] = str(target)
    elif action == STATUS_ACCEPTED:
        instances = read_label_lines(label_path)
        class_map = {int(key): int(value) for key, value in (classes or {}).items()}
        delete_set = {int(value) for value in (deleted or [])}
        lines: list[str] = []
        counts: Counter = Counter()
        for instance in instances:
            if instance["index"] in delete_set or instance["class_id"] is None:
                continue
            class_id = class_map.get(instance["index"], instance["class_id"])
            if class_id < 0 or class_id >= len(COURT_LINE_CLASSES):
                raise ValueError(f"invalid class id {class_id}")
            points = instance["points"]
            if len(points) < 3:
                continue
            values = []
            for x, y in points:
                values.extend([f"{min(1.0, max(0.0, float(x))):.6f}", f"{min(1.0, max(0.0, float(y))):.6f}"])
            lines.append(f"{class_id} " + " ".join(values))
            counts[class_id] += 1
        target = label_root / f"{image_path.stem}.txt"
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if not lines:
            state.update(
                {
                    "status": STATUS_NEGATIVE,
                    "class_counts": {},
                    "instances": 0,
                    "negative": True,
                    "note": "accepted with zero polygons -> treated as a negative",
                }
            )
            result["warning"] = "no polygons remained; recorded as a negative image"
        else:
            state.update(
                {
                    "status": STATUS_ACCEPTED,
                    "class_counts": {COURT_LINE_CLASSES[k]: int(v) for k, v in sorted(counts.items())},
                    "instances": int(sum(counts.values())),
                    "negative": False,
                }
            )
        result["label_written"] = str(target)
        result["instances"] = int(sum(counts.values()))
    else:
        raise ValueError(f"unsupported action {action}")

    if note:
        state["note"] = note
    state["reviewed_at"] = now()
    statuses[image_name] = state
    save_statuses(root, statuses)
    with (root / EVENT_FILE).open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "at": now(),
                    "image": image_name,
                    "action": action,
                    "classes": classes or {},
                    "deleted": deleted or [],
                    "note": note,
                }
            )
            + "\n"
        )
    result["state"] = state
    return result


def write_report(root: Path) -> dict:
    images = [
        path
        for path in (root / "images").iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ] if (root / "images").is_dir() else []
    statuses = load_statuses(root)
    status_counts: Counter = Counter()
    class_counts: Counter = Counter()
    per_source: dict[str, Counter] = {}
    for image in images:
        entry = statuses.get(image.name, {})
        status = entry.get("status", STATUS_PENDING)
        status_counts[status] += 1
        source = entry.get("label_source") or proposal_path(root, image)[1]
        per_source.setdefault(source, Counter())[status] += 1
        for name, count in (entry.get("class_counts") or {}).items():
            class_counts[name] += int(count)
    label_dir = root / "labels"
    labelled_files = list(label_dir.glob("*.txt")) if label_dir.is_dir() else []
    empty_labels = sum(1 for path in labelled_files if not path.read_text(encoding="utf-8").strip())
    report = {
        "generated_at": now(),
        "root": str(root.resolve()),
        "images": len(images),
        "status": dict(status_counts),
        "per_source": {key: dict(value) for key, value in per_source.items()},
        "label_files": len(labelled_files),
        "empty_label_files": empty_labels,
        "class_instances": dict(class_counts),
        "accepted_images": status_counts.get(STATUS_ACCEPTED, 0),
        "negative_images": status_counts.get(STATUS_NEGATIVE, 0),
        "remaining": status_counts.get(STATUS_PENDING, 0) + status_counts.get(STATUS_SKIPPED, 0),
        "note": (
            "Only images accepted here (or with an accepted status from the "
            "OpenCV reviewer) count as human-reviewed. Assisted proposals are "
            "never ground truth by themselves."
        ),
    }
    write_json(root / REPORT_JSON, report)
    lines = [
        "# Court-line annotation review report",
        "",
        f"Generated: {report['generated_at']}",
        "",
        f"* Images: {report['images']}",
        f"* Accepted: {report['accepted_images']}",
        f"* Negatives: {report['negative_images']}",
        f"* Remaining: {report['remaining']}",
        f"* Label files: {report['label_files']} (empty/negative: {report['empty_label_files']})",
        "",
        "## Status",
        "",
        "| status | images |",
        "|--------|--------|",
    ]
    for status, count in sorted(status_counts.items()):
        lines.append(f"| {status} | {count} |")
    lines.extend(["", "## Instances per class", "", "| class | polygons |", "|-------|----------|"])
    for name in COURT_LINE_CLASSES:
        lines.append(f"| {name} | {class_counts.get(name, 0)} |")
    lines.extend(["", report["note"], ""])
    (root / REPORT_MD).write_text("\n".join(lines), encoding="utf-8")
    return report


def _page(title: str, body: str) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee}"
        "header{padding:14px 20px;background:#1b1b1b;position:sticky;top:0;z-index:5}"
        "main{padding:20px;max-width:1500px;margin:auto}"
        "a{color:#7fd1ff}.badge{padding:2px 8px;border-radius:10px;background:#333;font-size:12px}"
        ".pending{background:#7a5b00}.accepted{background:#146c2e}.negative{background:#4b2a6f}"
        ".rejected{background:#7a1f1f}.skipped{background:#444}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}"
        ".card{background:#1c1c1c;border-radius:8px;padding:8px;text-decoration:none;color:#eee}"
        ".card img{width:100%;border-radius:5px;display:block}.small{color:#aaa;font-size:12px}"
        "button{cursor:pointer;padding:9px 14px;border-radius:6px;border:0;margin:3px;font-size:14px}"
        ".ok{background:#1f8a44;color:#fff}.no{background:#a33;color:#fff}.skip{background:#555;color:#fff}"
        ".neg{background:#6a3fa0;color:#fff}.nav{background:#2a5d8f;color:#fff}"
        "table{border-collapse:collapse}td,th{padding:4px 10px;border-bottom:1px solid #333}"
        "select{background:#222;color:#eee;padding:3px}"
        "</style></head><body>"
        f"<header><strong>{html.escape(title)}</strong> &nbsp; <span class='small'>local review UI</span></header>"
        f"<main>{body}</main></body></html>"
    )


def index_html(root: Path, filter_status: str = "") -> str:
    queue = build_queue(root, include_finished=filter_status == "all")
    if filter_status and filter_status != "all":
        queue = [item for item in queue if item["status"] == filter_status]
    statuses = load_statuses(root)
    counts = Counter(entry.get("status", STATUS_PENDING) for entry in statuses.values())
    cards = []
    for item in queue:
        badge = html.escape(item["status"])
        detected = item.get("court_detected")
        court_label = (
            "court: yes" if detected is True else ("court: no" if detected is False else "court: unchecked")
        )
        cards.append(
            "<a class='card' href='/item/{name}'>"
            "<img src='/preview/{name}?t={t}' loading='lazy'>"
            "<div>{name}</div>"
            f"<div class='small'><span class='badge {badge}'>{badge}</span> "
            f"{item['label_instances']} instances from {html.escape(item['label_source'])}</div>"
            f"<div class='small'>{html.escape(str(item.get('license') or 'unknown'))} · "
            f"{html.escape(court_label)}</div>"
            "</a>".format(
                name=urllib.parse.quote(item["image"]),
                t=now().replace(":", ""),
            )
        )
    if not cards:
        cards.append("<p>Nothing left in this filter. Great.</p>")
    nav = (
        "<p><a href='/'>pending</a> | <a href='/?filter=all'>all</a> | "
        "<a href='/?filter=accepted'>accepted</a> | "
        "<a href='/?filter=skipped'>skipped</a> | <a href='/report'>report</a></p>"
    )
    body = (
        f"<p>Pending {counts.get(STATUS_PENDING, 0)} · skipped {counts.get(STATUS_SKIPPED, 0)} · "
        f"accepted {counts.get(STATUS_ACCEPTED, 0)} · negatives {counts.get(STATUS_NEGATIVE, 0)} · "
        f"rejected {counts.get(STATUS_REJECTED, 0)}</p>"
        + nav
        + "<div class='grid'>"
        + "".join(cards)
        + "</div>"
    )
    return _page("Court-line review queue", body)


def item_html(root: Path, image_name: str) -> str:
    queue = build_queue(root, include_finished=True)
    names = [item["image"] for item in queue]
    if image_name not in names:
        raise FileNotFoundError(image_name)
    index = names.index(image_name)
    item = queue[index]
    previous = names[index - 1] if index > 0 else ""
    following = names[index + 1] if index + 1 < len(names) else ""
    instances = read_label_lines(
        root / "labels_assisted" / f"{Path(image_name).stem}.txt"
        if item["label_source"] == "labels_assisted"
        else root / "labels" / f"{Path(image_name).stem}.txt"
    )
    rows = []
    for instance in instances:
        if instance["class_id"] is None:
            rows.append(
                f"<tr><td>invalid</td><td colspan='2'>{html.escape('; '.join(instance['issues']))}</td></tr>"
            )
            continue
        options = "".join(
            f"<option value='{cid}'{' selected' if cid == instance['class_id'] else ''}>"
            f"{cid} {html.escape(name)}</option>"
            for cid, name in enumerate(COURT_LINE_CLASSES)
        )
        rows.append(
            f"<tr><td>#{instance['index']}</td><td><select class='cls' data-index='{instance['index']}'>"
            f"{options}</select></td>"
            f"<td><label><input type='checkbox' class='del' data-index='{instance['index']}'> delete</label></td></tr>"
        )
    if not rows:
        rows.append("<tr><td colspan='3'>No candidate polygons. You can mark this image as a negative.</td></tr>")
    data = {
        "image": image_name,
        "previous": previous,
        "next": following,
        "instances": instances,
    }
    body = (
        "<p><a href='/'>back to queue</a></p>"
        f"<h2>{html.escape(image_name)} <span class='badge {html.escape(item['status'])}'>"
        f"{html.escape(item['status'])}</span></h2>"
        f"<p class='small'>Candidate source: {html.escape(item['label_source'])} · "
        f"{len(instances)} polygons · image {index + 1}/{len(names)}</p>"
        f"<p class='small'>Licence: {html.escape(str(item.get('license') or 'unknown'))} · "
        f"author: {html.escape(str(item.get('author') or 'unknown'))} · "
        f"court check: "
        f"{'detected' if item.get('court_detected') is True else ('not detected' if item.get('court_detected') is False else 'unchecked')}"
        f"{'' if item.get('court_score') is None else ' (' + str(item.get('court_score')) + ')'} · "
        f"court id: {html.escape(str(item.get('court_id') or 'unknown'))}</p>"
        f"<img id='preview' src='/preview/{urllib.parse.quote(image_name)}?t={now().replace(':', '')}' "
        "style='max-width:100%;max-height:72vh;border-radius:8px'>"
        "<p><label><input type='checkbox' id='showraw'> show original image</label></p>"
        "<table><tr><th>#</th><th>class</th><th></th></tr>"
        + "".join(rows)
        + "</table>"
        "<p>"
        "<button class='ok' onclick=\"act('accepted')\">Accept (A)</button>"
        "<button class='neg' onclick=\"act('negative')\">Mark negative (N)</button>"
        "<button class='no' onclick=\"act('rejected')\">Reject (R)</button>"
        "<button class='skip' onclick=\"act('skipped')\">Skip (S)</button>"
        f"<a href='/item/{urllib.parse.quote(previous)}'><button class='nav'>&larr; prev</button></a>"
        f"<a href='/item/{urllib.parse.quote(following)}'><button class='nav'>next &rarr;</button></a>"
        "</p>"
        "<p id='msg' class='small'></p>"
        "<script>"
        f"const DATA={json.dumps(data)};"
        "const rawUrl='/raw/'+encodeURIComponent(DATA.image);"
        "document.getElementById('showraw').onchange=(e)=>{"
        "document.getElementById('preview').src=e.target.checked?rawUrl:"
        "'/preview/'+encodeURIComponent(DATA.image)+'?t='+Date.now();};"
        "async function act(action){"
        "const classes={};document.querySelectorAll('.cls').forEach(s=>classes[s.dataset.index]=parseInt(s.value));"
        "const deleted=[...document.querySelectorAll('.del:checked')].map(x=>parseInt(x.dataset.index));"
        "const r=await fetch('/api/action',{method:'POST',headers:{'Content-Type':'application/json'},"
        "body:JSON.stringify({image:DATA.image,action,classes,deleted})});"
        "const j=await r.json();document.getElementById('msg').textContent=j.ok?'saved':('error: '+j.error);"
        "if(j.ok&&action!=='skipped'){setTimeout(()=>{location.href=DATA.next?'/item/'+encodeURIComponent(DATA.next):'/';},250);}"
        "}"
        "document.onkeydown=(e)=>{if(e.target.tagName==='SELECT'||e.target.tagName==='INPUT')return;"
        "const k=e.key.toLowerCase();if(k==='a')act('accepted');if(k==='n')act('negative');"
        "if(k==='r')act('rejected');if(k==='s')act('skipped');"
        "if(e.key==='ArrowRight'&&DATA.next)location.href='/item/'+encodeURIComponent(DATA.next);"
        "if(e.key==='ArrowLeft'&&DATA.previous)location.href='/item/'+encodeURIComponent(DATA.previous);};"
        "</script>"
    )
    return _page(f"Review {image_name}", body)


class ReviewHandler(BaseHTTPRequestHandler):
    root: Path
    server_version = "CourtLineReview/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        print(f"[review] {format % args}")

    def _send(self, status: int, content: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/":
                self._send(
                    HTTPStatus.OK,
                    index_html(self.root, (query.get("filter") or [""])[0]).encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return
            if path == "/report":
                report = write_report(self.root)
                self._json(HTTPStatus.OK, report)
                return
            if path.startswith("/item/"):
                name = path.removeprefix("/item/")
                self._send(
                    HTTPStatus.OK,
                    item_html(self.root, name).encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return
            if path.startswith("/preview/"):
                name = path.removeprefix("/preview/")
                preview = draw_overlay(self.root, name)
                self._send(HTTPStatus.OK, preview.read_bytes(), "image/jpeg")
                return
            if path.startswith("/raw/"):
                name = path.removeprefix("/raw/")
                image = (self.root / "images" / name).resolve()
                if self.root.resolve() not in image.parents or not image.exists():
                    raise FileNotFoundError(name)
                self._send(HTTPStatus.OK, image.read_bytes(), "image/jpeg")
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except FileNotFoundError as exc:
            self._json(HTTPStatus.NOT_FOUND, {"error": f"not found: {exc}"})
        except Exception as exc:  # noqa: BLE001
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self) -> None:  # noqa: N802
        if urllib.parse.urlparse(self.path).path != "/api/action":
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            image = str(payload.get("image") or "")
            if not image or Path(image).name != image:
                raise ValueError("invalid image name")
            result = apply_action(
                self.root,
                image,
                str(payload.get("action") or ""),
                classes=payload.get("classes") or {},
                deleted=payload.get("deleted") or [],
                note=str(payload.get("note") or ""),
            )
            self._json(HTTPStatus.OK, {"ok": True, **result})
        except Exception as exc:  # noqa: BLE001
            self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def serve(root: Path, host: str, port: int) -> None:
    handler = type("BoundReviewHandler", (ReviewHandler,), {"root": root})
    server = ThreadingHTTPServer((host, port), handler)
    queue = build_queue(root)
    write_queue(root, queue)
    print(f"review UI: http://{host}:{port}/  ({len(queue)} pending items)")
    print("Ctrl+C to stop. Decisions are saved immediately.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "serve", "report", "annotate"))
    parser.add_argument("--root", default="data/court_lines/raw")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--include-finished", action="store_true")
    parser.add_argument("--image", default="", help="annotate: image file name")
    parser.add_argument(
        "--classes",
        default="",
        help="annotate: comma-separated class id per instance, in file order (e.g. 0,0,1,2)",
    )
    parser.add_argument("--delete", default="", help="annotate: comma-separated instance indices to delete")
    parser.add_argument("--accept", action="store_true", help="annotate: accept after edits")
    parser.add_argument("--negative", action="store_true", help="annotate: mark image negative")
    parser.add_argument("--reject", action="store_true", help="annotate: reject")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not (root / "images").is_dir():
        print(f"image folder missing: {root / 'images'}", file=sys.stderr)
        return 2
    if args.command == "build":
        queue = build_queue(root, include_finished=args.include_finished)
        write_queue(root, queue)
        print(f"queued {len(queue)} items -> {root / QUEUE_FILE}")
        return 0
    if args.command == "serve":
        serve(root, args.host, args.port)
        return 0
    if args.command == "report":
        report = write_report(root)
        print(json.dumps(report, indent=2))
        return 0

    if not args.image:
        parser.error("annotate needs --image")
    classes: dict[int, int] = {}
    for index, value in enumerate(item for item in args.classes.split(",") if item.strip()):
        classes[index] = int(value)
    deleted = [int(value) for value in args.delete.split(",") if value.strip()]
    action = "accepted" if args.accept else (
        "negative" if args.negative else ("rejected" if args.reject else "")
    )
    if not action:
        parser.error("annotate needs --accept, --negative or --reject")
    result = apply_action(
        root, args.image, action, classes=classes, deleted=deleted, note="cli annotate"
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

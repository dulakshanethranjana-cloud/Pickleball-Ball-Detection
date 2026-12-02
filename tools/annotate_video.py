"""Review a video frame by frame and record manual ball/phase annotations.

The tool never guesses: a frame is only written when the reviewer clicks the
ball or presses a phase key.  Pressing ``q`` saves and exits; every edit is
saved immediately by default so a crash cannot lose review work.

Examples::

    python tools/annotate_video.py \
        --video data/public/good_pickleball/videos/demo.mp4 \
        --video-id demo

    python tools/annotate_video.py \
        --video data/public/good_pickleball/videos/demo1.mp4 \
        --annotations data/annotations/demo1.json --start 40

    python tools/annotate_video.py --video ... --validate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.annotation.player import VideoAnnotation  # noqa: E402
from pickleball_ai.annotation.schema import PHASES, AnnotationError, load_annotations  # noqa: E402

PHASE_COLORS = {
    "flying": (80, 200, 80),
    "first_contact": (0, 220, 255),
    "bouncing": (0, 150, 255),
    "rolling": (255, 170, 60),
    "stopped": (170, 170, 170),
    "unknown": (220, 80, 220),
}
PHASE_KEYS = {
    ord("1"): "flying",
    ord("2"): "first_contact",
    ord("3"): "bouncing",
    ord("4"): "rolling",
    ord("5"): "stopped",
    ord("0"): "unknown",
}
HELP_LINES = [
    "space/k play/pause   j/l step 1 frame   ,/. step 10 frames   [/] prev/next annotation",
    "click = ball center   v toggle ball visible   d delete frame annotation",
    "1 flying   2 first contact   3 bouncing   4 rolling   5 stopped   0 unknown",
    "-/= speed down/up   g goto frame   n note   m mark reviewed   h help   q quit",
]


def default_annotations_path(video_id: str, annotations_dir: Path) -> Path:
    return annotations_dir / f"{video_id}.json"


def phase_badge(phase: str) -> tuple[int, int, int]:
    return PHASE_COLORS.get(phase, PHASE_COLORS["unknown"])


def draw_overlay(frame, controller: VideoAnnotation, show_help: bool) -> None:
    height, width = frame.shape[:2]
    annotation = controller.current()
    phase = "unknown" if annotation is None else annotation.phase
    status = (
        f"frame {controller.frame_number}/{controller.frame_count - 1}  "
        f"t={controller.timestamp:.3f}s  "
        f"{'PLAY' if controller.playing else 'PAUSE'}  {controller.speed:g}x  "
        f"phase={phase}"
    )
    if annotation is not None and annotation.ball_visible:
        status += f"  ball=({annotation.ball_center_x:.1f}, {annotation.ball_center_y:.1f})"
    elif annotation is not None:
        status += "  ball=hidden"
    status += f"  frames marked={len(controller.annotations.annotations)}"
    if controller.annotations.reviewed:
        status += "  REVIEWED"

    cv2.rectangle(frame, (0, 0), (width, 30), (20, 20, 20), -1)
    cv2.putText(
        frame, status, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA
    )

    if annotation is not None and annotation.ball_visible:
        cx = int(round(annotation.ball_center_x))
        cy = int(round(annotation.ball_center_y))
        cv2.drawMarker(frame, (cx, cy), phase_badge(phase), cv2.MARKER_CROSS, 26, 2)
        cv2.circle(frame, (cx, cy), 12, phase_badge(phase), 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            phase,
            (cx + 16, max(40, cy - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            phase_badge(phase),
            1,
            cv2.LINE_AA,
        )

    strip_y = height - 34
    cv2.rectangle(frame, (0, strip_y), (width, height), (20, 20, 20), -1)
    for number, item in controller.annotations.annotations.items():
        x = int((number + 0.5) * width / controller.frame_count)
        cv2.line(frame, (x, strip_y + 4), (x, height - 12), phase_badge(item.phase), 1)
    x_now = int((controller.frame_number + 0.5) * width / controller.frame_count)
    cv2.line(frame, (x_now, strip_y + 2), (x_now, height - 10), (255, 255, 255), 2)

    if show_help:
        for index, line in enumerate(reversed(HELP_LINES)):
            y = strip_y - 10 - index * 20
            cv2.putText(
                frame, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA
            )


def _prompt(text: str, default: str = "") -> str:
    try:
        return input(text)
    except EOFError:
        return default


def run_gui(controller: VideoAnnotation, show_help: bool = True) -> int:
    window = f"Annotate {controller.annotations.video_id}"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and not controller.playing:
            item = controller.mark_ball(x, y)
            print(f"[frame {controller.frame_number}] ball=({x}, {y}) phase={item.phase}")

    cv2.setMouseCallback(window, on_mouse)
    last = cv2.getTickCount() / cv2.getTickFrequency()
    try:
        while True:
            if controller.playing:
                interval = 1.0 / max(1e-6, controller.fps * controller.speed)
                now = cv2.getTickCount() / cv2.getTickFrequency()
                if now - last >= interval:
                    controller.advance()
                    last = now
            canvas = controller.frame.copy()
            draw_overlay(canvas, controller, show_help)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(10) & 0xFF

            if key in (ord("q"), 27):
                break
            if key in (ord(" "), ord("k")):
                last = cv2.getTickCount() / cv2.getTickFrequency()
                controller.toggle_play()
            elif key == ord("j"):
                controller.step(-1)
            elif key == ord("l"):
                controller.step(1)
            elif key == ord(","):
                controller.step(-10)
            elif key == ord("."):
                controller.step(10)
            elif key == ord("["):
                target = controller.previous_annotated()
                if target is not None:
                    controller.seek(target)
            elif key == ord("]"):
                target = controller.next_annotated()
                if target is not None:
                    controller.seek(target)
            elif key in (ord("-"), ord("_")):
                print(f"[speed] {controller.set_speed(-1):g}x")
            elif key in (ord("="), ord("+")):
                print(f"[speed] {controller.set_speed(1):g}x")
            elif key in PHASE_KEYS:
                phase = PHASE_KEYS[key]
                controller.set_phase(phase)
                print(f"[frame {controller.frame_number}] phase={phase}")
            elif key == ord("v"):
                item = controller.toggle_ball_visible()
                print(f"[frame {controller.frame_number}] ball_visible={item.ball_visible}")
            elif key == ord("d"):
                if controller.delete_current():
                    print(f"[frame {controller.frame_number}] annotation deleted")
            elif key == ord("g"):
                controller.playing = False
                raw = _prompt(f"goto frame [0-{controller.frame_count - 1}]: ").strip()
                if raw.isdigit():
                    controller.seek(int(raw))
            elif key == ord("n"):
                current = controller.current()
                text = _prompt(
                    f"note for frame {controller.frame_number} [{'' if current is None else current.notes}]: "
                )
                controller.set_note(text)
                print(f"[frame {controller.frame_number}] note saved")
            elif key == ord("m"):
                controller.playing = False
                if controller.annotations.reviewed:
                    print("[review] already marked reviewed")
                elif _prompt("Mark these annotations as reviewed? [y/N]: ").strip().lower() == "y":
                    controller.mark_reviewed()
                    print(f"[review] {controller.annotations_path} marked reviewed")
            elif key == ord("s"):
                controller.save()
                print(f"[save] {controller.annotations_path}")
            elif key == ord("h"):
                show_help = not show_help
    finally:
        if controller.annotations.annotations or controller.annotations_path.exists():
            controller.save()
        controller.close()
        cv2.destroyAllWindows()
    print(
        f"[done] {controller.annotations_path} "
        f"frames={len(controller.annotations.annotations)} "
        f"reviewed={controller.annotations.reviewed}"
    )
    return 0


def validate_file(path: Path) -> int:
    try:
        annotations = load_annotations(path)
    except (OSError, AnnotationError, ValueError) as exc:
        print(f"[error] {exc}")
        return 2
    counts = {phase: 0 for phase in PHASES}
    for item in annotations.sorted_annotations():
        counts[item.phase] += 1
    print(
        f"[ok] {path} video={annotations.video_id} frames={len(annotations.annotations)} "
        f"reviewed={annotations.reviewed} phases={counts}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="video file to annotate")
    parser.add_argument("--video-id", help="identifier stored in the JSON (default: file stem)")
    parser.add_argument("--annotations", help="annotation JSON path")
    parser.add_argument(
        "--annotations-dir",
        default="data/annotations",
        help="directory used when --annotations is omitted (default: data/annotations)",
    )
    parser.add_argument("--start", type=int, default=0, help="initial frame")
    parser.add_argument("--validate", action="store_true", help="only validate the annotation file")
    args = parser.parse_args(argv)

    video_path = Path(args.video)
    video_id = args.video_id or video_path.stem
    annotations_path = (
        Path(args.annotations)
        if args.annotations
        else default_annotations_path(video_id, Path(args.annotations_dir))
    )

    if args.validate:
        return validate_file(annotations_path)

    if not video_path.exists():
        print(f"[error] video not found: {video_path}")
        return 2
    try:
        controller = VideoAnnotation(
            video_path,
            annotations_path,
            video_id=video_id,
            start_frame=args.start,
        )
    except (OSError, ValueError, AnnotationError) as exc:
        print(f"[error] {exc}")
        return 2
    print(
        f"[open] {video_id} {controller.width}x{controller.height} "
        f"fps={controller.fps:.3f} frames={controller.frame_count} "
        f"annotations={annotations_path}"
    )
    print("Keys: click=ball, 1-5/0=phase, space=play, j/l=step, m=reviewed, q=quit (h=help)")
    return run_gui(controller)


if __name__ == "__main__":
    raise SystemExit(main())

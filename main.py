"""Distance Calculator - OpenCV window version (the desktop dashboard is dashboard.py).

Pipeline per frame (see distance_calculator/pipeline.py)
  1. YOLO detects objects, ByteTrack gives each one a persistent track id.
  2. Each object's distance to the camera is estimated with the pinhole model
     Z = f * H / h  (f: focal length in px, H: typical real height of the class, h: box height in px).
  3. The user selects two targets with the mouse; the pixel distance between their centres
     is shown, plus the physical distance (calibrated plane scale, or 3D estimate).
  4. ApproachMonitor follows the distance trend of every object, prints and logs when an
     object starts approaching the camera, and stores its closest distance and full path.

Run examples
  python main.py                              # webcam 0
  python main.py --source data/street.mp4 --save-video
  python main.py --source data/street.mp4 --classes person car --select 1 4
  python main.py --source data/street.mp4 --no-show   # headless, only logs
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import venv_bootstrap  # noqa: F401  (global Python ile başlatılırsa .venv ile yeniden başlatır)

import cv2

from distance_calculator.config import PROJECT_ROOT
from distance_calculator.drawing import draw_hud, imwrite
from distance_calculator.pipeline import FrameProcessor, open_source, source_fps

WINDOW = "Distance Calculator"


def parse_args():
    p = argparse.ArgumentParser(description="Object distance calculator (YOLO + OpenCV)")
    p.add_argument("--source", default="0", help="webcam index, video file or image path")
    p.add_argument("--model", default="auto", help="Ultralytics model, e.g. yolo11s.pt; auto = yolo11m on GPU, yolo11s on CPU")
    p.add_argument("--conf", type=float, default=0.30, help="detection confidence threshold")
    p.add_argument("--vocab", choices=["anything", "list"], default="anything",
                   help="anything: ~4600 object names (prompt-free YOLOE); list: only config/classes.txt")
    p.add_argument("--classes", nargs="*", help="only track these class names, e.g. person car")
    p.add_argument("--select", nargs=2, type=int, metavar=("ID1", "ID2"),
                   help="track ids to select at start (instead of clicking)")
    p.add_argument("--calibration", default=str(PROJECT_ROOT / "config" / "calibration.json"))
    p.add_argument("--logs", default=str(PROJECT_ROOT / "logs"), help="folder for session logs")
    p.add_argument("--save-video", action="store_true", help="write the annotated video to the log folder")
    p.add_argument("--no-show", action="store_true", help="do not open a window (headless run)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    p.add_argument("--device", default=None, help="cpu, 0 (GPU) ... default: auto")
    return p.parse_args()


def main():
    args = parse_args()
    proc = FrameProcessor(args.model, conf=args.conf, classes=args.classes, device=args.device,
                          calibration_file=Path(args.calibration), logs_dir=Path(args.logs),
                          select=args.select, vocabulary=args.vocab)
    cap, is_live = open_source(args.source)
    fps_src = source_fps(cap)

    if not args.no_show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, proc.selector.on_mouse)

    writer = None
    frame_idx = 0
    t_start = time.monotonic()
    fps_smooth = 0.0
    paused = False
    annotated = None
    print(f"Logging to {proc.logger.dir}")

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                tic = time.monotonic()
                # Canlı kamerada gerçek zaman, videoda kare numarasından zaman
                t_now = (tic - t_start) if is_live else frame_idx / fps_src
                result = proc.process(frame, frame_idx, t_now)
                annotated = result.annotated

                dt = time.monotonic() - tic
                fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / max(dt, 1e-6))
                draw_hud(annotated, fps_smooth, len(result.detections), len(proc.selector.selected))

                if args.save_video:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(str(proc.logger.dir / "annotated.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))
                    writer.write(annotated)
                frame_idx += 1
                if args.max_frames and frame_idx >= args.max_frames:
                    break

            if not args.no_show and annotated is not None:
                cv2.imshow(WINDOW, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    proc.selector.clear()
                if key == ord("p"):
                    paused = not paused
                if key == ord("s"):
                    shot = proc.logger.dir / f"screenshot_{frame_idx:06d}.png"
                    imwrite(shot, annotated)
                    print(f"Saved {shot}")
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if annotated is not None:
            imwrite(proc.logger.dir / "last_frame.png", annotated)
        out = proc.close()
        cv2.destroyAllWindows()
        records = proc.logger.records
        approached = [r for r in records if r["approached_camera"]]
        print(f"\nProcessed {frame_idx} frames. {len(records)} objects logged, "
              f"{len(approached)} approached the camera.")
        for r in approached:
            print(f"  {r['class_name']} #{r['track_id']}: closest {r['closest_distance_m']} m "
                  f"at {r['closest_at_s']} s, {r['seconds_in_view']} s in view")
        print(f"Logs: {out}")


if __name__ == "__main__":
    main()

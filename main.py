"""Distance Calculator - main application.

Pipeline per frame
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
import sys
import time
from pathlib import Path

import venv_bootstrap  # noqa: F401  (global Python ile başlatılırsa .venv ile yeniden başlatır)

import cv2

from distance_calculator.approach import ApproachMonitor, SessionLogger
from distance_calculator.config import PROJECT_ROOT, Calibration, load_object_sizes
from distance_calculator.detector import ObjectTracker
from distance_calculator.drawing import draw_detection, draw_hud, draw_pair, draw_trail, imwrite
from distance_calculator.geometry import (physical_distance_3d, physical_distance_plane,
                                          pixel_distance)
from distance_calculator.selection import TargetSelector

WINDOW = "Distance Calculator"


def parse_args():
    p = argparse.ArgumentParser(description="Object distance calculator (YOLO + OpenCV)")
    p.add_argument("--source", default="0", help="webcam index, video file or image path")
    p.add_argument("--model", default="yolo11n.pt", help="Ultralytics model (downloaded on first run)")
    p.add_argument("--conf", type=float, default=0.35, help="detection confidence threshold")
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


def open_source(source: str):
    # Sayı verilirse webcam, aksi halde dosya yolu
    if source.isdigit():
        print(f"Opening camera {source} ...")
        # Windows'ta MSMF ~1 sn'de açılıyor; DSHOW bu bilgisayarda ~14 sn sürüyor, yedek olarak kalsın
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(int(source), backend)
            # İlk kareler boş gelebilir, birkaç kez dene
            if cap.isOpened() and any(cap.read()[0] for _ in range(10)):
                print(f"Camera {source} opened ({cap.getBackendName()}).")
                return cap, True
            cap.release()
        raise RuntimeError(f"Camera {source} could not be opened. Is it used by another app "
                           f"(Teams, Zoom...) or blocked in Windows privacy settings?")
    path = Path(source)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Source not found: {path}")
    return cv2.VideoCapture(str(path)), False


def main():
    args = parse_args()
    calib = Calibration.load(Path(args.calibration))
    sizes = load_object_sizes()
    tracker = ObjectTracker(args.model, conf=args.conf, classes=args.classes, device=args.device)
    logger = SessionLogger(Path(args.logs))
    monitor = ApproachMonitor(logger)
    selector = TargetSelector(args.select)

    cap, is_live = open_source(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps_src <= 1 or fps_src > 240:
        fps_src = 30.0

    if not args.no_show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, selector.on_mouse)

    writer = None
    frame_idx = 0
    t_start = time.monotonic()
    fps_smooth = 0.0
    paused = False
    frame = annotated = None
    print(f"Logging to {logger.dir}")

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                tic = time.monotonic()
                h, w = frame.shape[:2]
                focal = calib.focal_for_width(w)
                # Canlı kamerada gerçek zaman, videoda kare numarasından zaman
                t_now = (tic - t_start) if is_live else frame_idx / fps_src

                detections = tracker.track(frame, focal, sizes)
                selector.set_detections(detections)
                monitor.update(frame_idx, t_now, detections)
                logger.last_frame = frame

                annotated = frame.copy()
                for det in detections:
                    rec = monitor.active.get(det["track_id"])
                    if rec is not None:
                        draw_trail(annotated, rec.path())
                        det["distance_m"] = rec.smoothed_distance()
                    state = rec.state if rec else "UNKNOWN"
                    draw_detection(annotated, det, state, det["track_id"] in selector.selected)

                pair = selector.pair(detections)
                if pair:
                    a, b = pair
                    d_px = pixel_distance(a["center"], b["center"])
                    if calib.pixels_per_meter:
                        # Referans düzlem kalibrasyonu varsa (ör. yere göre ölçek) onu kullan
                        d_m, method = physical_distance_plane(d_px, calib.pixels_per_meter), "plane"
                    elif a["distance_m"] and b["distance_m"]:
                        d_m = physical_distance_3d(a["center"], a["distance_m"], b["center"],
                                                   b["distance_m"], focal, (w / 2, h / 2))
                        method = "3D est."
                    else:
                        d_m, method = None, ""
                    draw_pair(annotated, a["center"], b["center"], d_px, d_m, method)

                dt = time.monotonic() - tic
                fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / max(dt, 1e-6))
                draw_hud(annotated, fps_smooth, len(detections), len(selector.selected))

                if args.save_video:
                    if writer is None:
                        writer = cv2.VideoWriter(str(logger.dir / "annotated.mp4"),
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
                    selector.clear()
                if key == ord("p"):
                    paused = not paused
                if key == ord("s"):
                    shot = logger.dir / f"screenshot_{frame_idx:06d}.png"
                    imwrite(shot, annotated)
                    print(f"Saved {shot}")
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if annotated is not None:
            imwrite(logger.dir / "last_frame.png", annotated)
        monitor.close_all()
        out = logger.close()
        cv2.destroyAllWindows()
        approached = [r for r in logger.records if r["approached_camera"]]
        print(f"\nProcessed {frame_idx} frames. {len(logger.records)} objects logged, "
              f"{len(approached)} approached the camera.")
        for r in approached:
            print(f"  {r['class_name']} #{r['track_id']}: closest {r['closest_distance_m']} m "
                  f"at {r['closest_at_s']} s, {r['frames']} frames on path")
        print(f"Logs: {out}")


if __name__ == "__main__":
    main()

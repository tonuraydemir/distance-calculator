"""Calibration tool: measure a known length in the image and save config/calibration.json.

Two calibrations, done separately (slide step 03: "calibrate physical distance separately"):

  focal   Put an object of known height at a known distance from the camera.
          Click its top and bottom.  f = pixel_length * distance / height
          -> used for distance-to-camera and the 3D distance between targets.

  plane   Click two points on a reference plane (e.g. two floor tiles) whose real
          distance you know.  pixels_per_meter = pixel_length / real_length
          -> used for pairwise distance between targets on that plane (top-down views).

Examples
  python calibrate.py focal --source 0 --height 1.75 --distance 3.0
  python calibrate.py plane --source data/street.mp4 --length 2.0
  python calibrate.py show
  python calibrate.py reset
"""

from __future__ import annotations

import argparse
from pathlib import Path

import venv_bootstrap  # noqa: F401  (global Python ile başlatılırsa .venv ile yeniden başlatır)

import cv2

from distance_calculator.config import CALIBRATION_FILE, PROJECT_ROOT, Calibration
from distance_calculator.drawing import MAGENTA, imread, put_label
from distance_calculator.geometry import focal_from_reference, pixel_distance

WINDOW = "Calibration - click two points, Enter = accept, r = redo, q = cancel"


def grab_frame(source: str):
    path = Path(source)
    if not source.isdigit() and not path.is_absolute():
        path = PROJECT_ROOT / path
    if not source.isdigit() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
        return imread(path)
    cap = cv2.VideoCapture(int(source) if source.isdigit() else str(path))
    frame = None
    # Webcam ilk karelerde karanlık olabilir, birkaç kare oku
    for _ in range(15 if source.isdigit() else 1):
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    return frame


def pick_two_points(frame):
    points = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        view = frame.copy()
        for p in points:
            cv2.circle(view, p, 5, MAGENTA, -1)
        if len(points) == 2:
            cv2.line(view, points[0], points[1], MAGENTA, 2)
            put_label(view, f"{pixel_distance(*points):.1f} px  (Enter to accept)", (10, 34), scale=0.7)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key in (13, 10) and len(points) == 2:
            break
        elif key in (ord("q"), 27):
            points = []
            break
    cv2.destroyAllWindows()
    return points


def main():
    p = argparse.ArgumentParser(description="Calibrate focal length or reference-plane scale")
    p.add_argument("mode", choices=["focal", "plane", "show", "reset"])
    p.add_argument("--source", default="0", help="webcam index, video or image")
    p.add_argument("--height", type=float, help="focal: real height of the reference object (m)")
    p.add_argument("--distance", type=float, help="focal: distance from camera to the object (m)")
    p.add_argument("--length", type=float, help="plane: real length between the two points (m)")
    p.add_argument("--file", default=str(CALIBRATION_FILE))
    args = p.parse_args()

    calib = Calibration.load(Path(args.file))
    if args.mode == "show":
        print(Path(args.file).read_text(encoding="utf-8") if Path(args.file).exists() else "No calibration yet.")
        return
    if args.mode == "reset":
        Calibration().save(Path(args.file))
        print("Calibration reset to defaults.")
        return

    if args.mode == "focal" and (args.height is None or args.distance is None):
        p.error("focal mode needs --height and --distance")
    if args.mode == "plane" and args.length is None:
        p.error("plane mode needs --length")

    frame = grab_frame(args.source)
    if frame is None:
        raise RuntimeError(f"Could not read a frame from {args.source}")
    points = pick_two_points(frame)
    if len(points) != 2:
        print("Cancelled, nothing saved.")
        return
    length_px = pixel_distance(*points)

    if args.mode == "focal":
        calib.focal_length_px = focal_from_reference(length_px, args.distance, args.height)
        calib.calibrated_width = frame.shape[1]
        calib.notes["focal"] = f"{length_px:.1f}px object of {args.height}m at {args.distance}m"
        print(f"Focal length: {calib.focal_length_px:.1f} px (frame width {frame.shape[1]})")
    else:
        calib.pixels_per_meter = length_px / args.length
        calib.notes["plane"] = f"{length_px:.1f}px = {args.length}m"
        print(f"Reference plane scale: {calib.pixels_per_meter:.2f} px/m")
    calib.save(Path(args.file))
    print(f"Saved {args.file}")


if __name__ == "__main__":
    main()

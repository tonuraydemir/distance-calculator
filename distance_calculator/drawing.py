"""Overlay drawing (boxes, labels, distance line, paths) and Unicode-safe image I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# BGR renkler
BLUE = (200, 60, 20)
MAGENTA = (255, 0, 255)
GREEN = (60, 200, 60)
RED = (40, 40, 230)
ORANGE = (0, 150, 255)
WHITE = (255, 255, 255)
DARK = (60, 30, 20)

STATE_COLORS = {"APPROACHING": RED, "RECEDING": GREEN, "STATIONARY": BLUE, "UNKNOWN": BLUE}


def imwrite(path, image) -> bool:
    """cv2.imwrite that also works with non-ASCII Windows paths."""
    ok, encoded = cv2.imencode(Path(path).suffix or ".png", image)
    if ok:
        encoded.tofile(str(path))
    return ok


def imread(path, flag=cv2.IMREAD_COLOR):
    """cv2.imread that also works with non-ASCII Windows paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flag) if data.size else None


def put_label(img, text: str, org: Tuple[int, int], bg=BLUE, fg=WHITE, scale: float = 0.55,
              thickness: int = 1) -> None:
    """Text on a filled box, anchored at its bottom-left corner (like the YOLO labels)."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(org[0]), int(max(org[1], h + base + 2))
    cv2.rectangle(img, (x, y - h - base - 4), (x + w + 6, y), bg, -1)
    cv2.putText(img, text, (x + 3, y - base - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thickness, cv2.LINE_AA)


def draw_detection(img, det: dict, state: str, selected: bool) -> None:
    x1, y1, x2, y2 = map(int, det["box"])
    color = MAGENTA if selected else STATE_COLORS.get(state, BLUE)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if selected else 2)
    label = f"{det['class_name']} #{det['track_id']}"
    if det["distance_m"] is not None:
        # Yakında 2 ondalık, uzakta 1 ondalık yeterli
        label += f" {det['distance_m']:.2f}m" if det["distance_m"] < 2 else f" {det['distance_m']:.1f}m"
    face = det.get("face")
    if face is not None:
        fx, fy, fw, fh = face
        cv2.rectangle(img, (fx, fy), (fx + fw, fy + fh), (0, 220, 255), 1)
    if state == "APPROACHING":
        label += " ^"
    put_label(img, label, (x1, y1), bg=color)


def draw_trail(img, points, color=ORANGE, max_len: int = 60) -> None:
    pts = points[-max_len:]
    for i in range(1, len(pts)):
        cv2.line(img, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)


def draw_pair(img, p1, p2, pixel_dist: float, physical_m: Optional[float], method: str) -> None:
    """Line between the two selected targets and the distance banner (top-left)."""
    a = tuple(map(int, p1))
    b = tuple(map(int, p2))
    cv2.line(img, a, b, MAGENTA, 2, cv2.LINE_AA)
    cv2.circle(img, a, 5, MAGENTA, -1)
    cv2.circle(img, b, 5, MAGENTA, -1)
    put_label(img, f"Pixel Distance: {pixel_dist:.2f}", (10, 34), bg=DARK, scale=0.75, thickness=2)
    if physical_m is not None:
        put_label(img, f"Physical Distance: {physical_m:.2f} m ({method})", (10, 68), bg=DARK,
                  scale=0.75, thickness=2)


def draw_hud(img, fps: float, n_objects: int, n_selected: int) -> None:
    text = f"FPS {fps:4.1f} | objects {n_objects} | selected {n_selected}/2 | click=select  c=clear  p=pause  q=quit"
    put_label(img, text, (10, img.shape[0] - 8), bg=(40, 40, 40), scale=0.5)


def draw_path_image(frame, rec) -> np.ndarray:
    """Copy of the frame with an object's full path, start/end markers and closest point."""
    img = frame.copy()
    path = rec.path()
    for i in range(1, len(path)):
        # Renk eski noktalardan yenilere doğru maviden kırmızıya geçer
        t = i / max(1, len(path) - 1)
        color = (int(255 * (1 - t)), 80, int(255 * t))
        cv2.line(img, path[i - 1], path[i], color, 2, cv2.LINE_AA)
    if path:
        cv2.circle(img, path[0], 7, GREEN, -1)
        cv2.circle(img, path[-1], 7, RED, -1)
    closest = rec.closest
    title = f"{rec.class_name} #{rec.track_id}"
    if closest is not None:
        c = tuple(map(int, closest.center))
        cv2.drawMarker(img, c, WHITE, cv2.MARKER_STAR, 18, 2)
        title += f" | closest {closest.distance_m:.2f} m at {closest.time_s:.1f}s"
    put_label(img, title, (10, 34), bg=DARK, scale=0.7, thickness=2)
    return img

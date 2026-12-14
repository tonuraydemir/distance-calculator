"""Frame processing shared by the OpenCV window (main.py) and the desktop dashboard.

One call of FrameProcessor.process() = detect + track, estimate distances, update the
approach monitor, measure the selected pair and draw the overlay.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import cv2

from .approach import ApproachMonitor, SessionLogger
from .config import PROJECT_ROOT, Calibration, load_object_sizes
from .detector import ObjectTracker
from .drawing import draw_detection, draw_pair, draw_trail
from .geometry import physical_distance_3d, physical_distance_plane, pixel_distance
from .selection import TargetSelector


def open_source(source: str):
    """Open a webcam index ("0") or a video file. Returns (capture, is_live)."""
    source = str(source)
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
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    return cap, False


def source_fps(cap) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return fps if 1 < fps <= 240 else 30.0


@dataclass
class PairMeasurement:
    id_a: int
    id_b: int
    pixel_distance: float
    physical_m: Optional[float]
    method: str


@dataclass
class FrameResult:
    annotated: "cv2.typing.MatLike"
    detections: List[dict]
    pair: Optional[PairMeasurement]


class FrameProcessor:
    def __init__(self, model: str = "auto", conf: float = 0.35,
                 classes: Optional[Sequence[str]] = None, device: Optional[str] = None,
                 calibration_file: Optional[Path] = None, logs_dir: Optional[Path] = None,
                 select: Optional[Sequence[int]] = None, vocabulary: str = "anything"):
        self.calib = Calibration.load(calibration_file) if calibration_file else Calibration.load()
        self.sizes = load_object_sizes()
        self.tracker = ObjectTracker(model, conf=conf, classes=classes, device=device, vocabulary=vocabulary)
        self.logger = SessionLogger(Path(logs_dir or PROJECT_ROOT / "logs"))
        self.monitor = ApproachMonitor(self.logger)
        self.selector = TargetSelector(list(select) if select else None)
        self.show_trails = True  # turuncu iz çizgileri (nesnenin son konumları)

    def process(self, frame, frame_idx: int, time_s: float) -> FrameResult:
        h, w = frame.shape[:2]
        focal = self.calib.focal_for_width(w)

        detections = self.tracker.track(frame, focal, self.sizes)
        self.selector.set_detections(detections)
        self.monitor.update(frame_idx, time_s, detections)
        self.logger.last_frame = frame

        annotated = frame.copy()
        for det in detections:
            rec = self.monitor.active.get(det["track_id"])
            if rec is not None:
                if self.show_trails:
                    draw_trail(annotated, rec.path())
                det["distance_m"] = rec.smoothed_distance()  # ekranda filtrelenmiş mesafe
            det["state"] = rec.state if rec else "UNKNOWN"
            draw_detection(annotated, det, det["state"], det["track_id"] in self.selector.selected)

        pair = None
        selected = self.selector.pair(detections)
        if selected:
            a, b = selected
            d_px = pixel_distance(a["center"], b["center"])
            if self.calib.pixels_per_meter:
                # Referans düzlem kalibrasyonu varsa (ör. yere göre ölçek) onu kullan
                d_m, method = physical_distance_plane(d_px, self.calib.pixels_per_meter), "plane"
            elif a["distance_m"] and b["distance_m"]:
                d_m = physical_distance_3d(a["center"], a["distance_m"], b["center"],
                                           b["distance_m"], focal, (w / 2, h / 2))
                method = "3D est."
            else:
                d_m, method = None, ""
            draw_pair(annotated, a["center"], b["center"], d_px, d_m, method)
            pair = PairMeasurement(a["track_id"], b["track_id"], d_px, d_m, method)

        return FrameResult(annotated, detections, pair)

    def close(self) -> Path:
        """Flush every open track to the logs and close the session files."""
        self.monitor.close_all()
        return self.logger.close()

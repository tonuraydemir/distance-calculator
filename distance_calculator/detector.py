"""Ultralytics YOLO detector + tracker wrapper."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from .geometry import box_center, distance_to_camera


class ObjectTracker:
    """Runs YOLO with persistent tracking (ByteTrack) and returns plain dict detections.

    Each detection: track_id, class_name, confidence, box (xyxy), center, distance_m.
    distance_m is the pinhole estimate from the class's typical height (None if unknown).
    """

    def __init__(self, model_path: str = "yolo11n.pt", conf: float = 0.35,
                 classes: Optional[Sequence[str]] = None, tracker: str = "bytetrack.yaml",
                 device: Optional[str] = None, imgsz: int = 640):
        from pathlib import Path

        from ultralytics import YOLO  # ağır import, sadece gerektiğinde

        from .config import PROJECT_ROOT

        # Ağırlık dosyası her zaman proje klasöründe aransın/indirilsin (çalışma dizininden bağımsız)
        if not Path(model_path).is_absolute():
            model_path = str(PROJECT_ROOT / model_path)
        self.model = YOLO(model_path)
        self.names: Dict[int, str] = self.model.names
        self.conf = conf
        self.tracker = tracker
        self.device = device
        self.imgsz = imgsz
        self.class_ids = None
        if classes:
            lookup = {v: k for k, v in self.names.items()}
            unknown = [c for c in classes if c not in lookup]
            if unknown:
                raise ValueError(f"Unknown class names: {unknown}")
            self.class_ids = [lookup[c] for c in classes]

    def track(self, frame, focal_px: float, object_sizes: Dict[str, float]) -> List[dict]:
        results = self.model.track(frame, persist=True, conf=self.conf, classes=self.class_ids,
                                   tracker=self.tracker, device=self.device, imgsz=self.imgsz,
                                   verbose=False)
        boxes = results[0].boxes
        # Takipçi henüz kimlik atamadıysa id None gelir; o kareyi atla
        if boxes is None or boxes.id is None:
            return []
        detections = []
        for xyxy, tid, cls, conf in zip(boxes.xyxy.tolist(), boxes.id.int().tolist(),
                                        boxes.cls.int().tolist(), boxes.conf.tolist()):
            name = self.names[cls]
            height_px = xyxy[3] - xyxy[1]
            real_h = object_sizes.get(name)
            dist = distance_to_camera(real_h, height_px, focal_px) if real_h else None
            detections.append({
                "track_id": tid,
                "class_name": name,
                "confidence": conf,
                "box": tuple(xyxy),
                "center": box_center(xyxy),
                "distance_m": dist,
            })
        return detections

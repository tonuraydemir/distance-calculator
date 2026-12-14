"""Ultralytics YOLO detector + tracker wrapper, with per-object distance estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2

from .config import CONFIG_DIR, PROJECT_ROOT
from .geometry import box_center, distance_to_camera

# Ortalama ölçüler (metre). Yüz genişliği YuNet yüz kutusunun yaklaşık genişliğidir.
FACE_WIDTH_M = 0.155
SHOULDER_WIDTH_M = 0.45
EDGE_MARGIN_PX = 4

# OpenCV'nin resmi YuNet yüz dedektörü (OpenCV 5'te Haar cascade yok). İlk çalıştırmada indirilir.
YUNET_FILE = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")


def load_face_detector():
    """cv2.FaceDetectorYN with the YuNet model, or None if it cannot be loaded."""
    try:
        if not YUNET_FILE.exists():
            import urllib.request

            YUNET_FILE.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading face model to {YUNET_FILE} ...")
            urllib.request.urlretrieve(YUNET_URL, YUNET_FILE)
        return cv2.FaceDetectorYN.create(str(YUNET_FILE), "", (320, 320), 0.6, 0.3, 50)
    except Exception as exc:  # yüz modeli yoksa kutu ölçüsüyle devam et
        print(f"Face detector not available ({exc}); using box size only.")
        return None


def is_truncated(box: Sequence[float], frame_w: int, frame_h: int) -> Tuple[bool, bool]:
    """(cut at top or bottom, cut at left or right): the object continues outside the frame."""
    x1, y1, x2, y2 = box
    vertical = y1 <= EDGE_MARGIN_PX or y2 >= frame_h - EDGE_MARGIN_PX
    horizontal = x1 <= EDGE_MARGIN_PX or x2 >= frame_w - EDGE_MARGIN_PX
    return vertical, horizontal


class ObjectTracker:
    """Runs YOLO with persistent tracking and returns plain dict detections.

    Each detection: track_id, class_name, confidence, box (xyxy), center, distance_m,
    distance_method ("face", "height", "width" or None) and face (xywh or None).

    Distance to camera, best source first:
      face    person with a visible face: Z = f * 0.155 m / face width in px
              (YuNet face detector; the face is fully in the frame even when the body is not)
      height  object fully visible: Z = f * typical height / box height
      width   box cut at top/bottom but not at the sides (person: shoulder width)
    """

    def __init__(self, model_path: str = "yolo11n.pt", conf: float = 0.35,
                 classes: Optional[Sequence[str]] = None,
                 tracker: str = str(CONFIG_DIR / "tracker.yaml"),
                 device: Optional[str] = None, imgsz: int = 640):
        from ultralytics import YOLO  # ağır import, sadece gerektiğinde

        # Ağırlık dosyası her zaman proje klasöründe aransın/indirilsin (çalışma dizininden bağımsız)
        if not Path(model_path).is_absolute():
            model_path = str(PROJECT_ROOT / model_path)
        self.model = YOLO(model_path)
        self.names: Dict[int, str] = self.model.names
        self.conf = conf
        self.tracker = tracker if Path(tracker).exists() else "bytetrack.yaml"
        self.device = device
        self.imgsz = imgsz
        self.class_ids = None
        if classes:
            lookup = {v: k for k, v in self.names.items()}
            unknown = [c for c in classes if c not in lookup]
            if unknown:
                raise ValueError(f"Unknown class names: {unknown}")
            self.class_ids = [lookup[c] for c in classes]
        self.face_detector = load_face_detector()

    def find_face(self, frame, box) -> Optional[Tuple[int, int, int, int]]:
        """Largest face in the upper part of a person box (frame coordinates, xywh)."""
        if self.face_detector is None:
            return None
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, y1, x2 = max(0, x1), max(0, y1), min(w_img, x2)
        # Yüz kişinin üst kısmında olur; sadece orayı ara (hem hızlı hem daha az yanlış tespit)
        y_end = min(h_img, y1 + max(1, int((y2 - y1) * 0.7)))
        roi = frame[y1:y_end, x1:x2]
        if roi.size == 0 or min(roi.shape[:2]) < 30:
            return None
        self.face_detector.setInputSize((roi.shape[1], roi.shape[0]))
        _, faces = self.face_detector.detect(roi)
        if faces is None or len(faces) == 0:
            return None
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])[:4]
        return int(fx) + x1, int(fy) + y1, int(fw), int(fh)

    def estimate_distance(self, name: str, box, frame_shape, focal_px: float,
                          object_sizes: Dict[str, float], frame=None):
        h_img, w_img = frame_shape[:2]
        x1, y1, x2, y2 = box
        cut_v, cut_h = is_truncated(box, w_img, h_img)

        if name == "person" and frame is not None:
            face = self.find_face(frame, box)
            if face is not None:
                return distance_to_camera(FACE_WIDTH_M, face[2], focal_px), "face", face

        real_h = object_sizes.get(name)
        if real_h and not cut_v:
            return distance_to_camera(real_h, y2 - y1, focal_px), "height", None
        if name == "person" and cut_v and not cut_h:
            # Gövde kadrajdan taşıyor ama omuzlar görünüyor: genişlikten hesapla
            return distance_to_camera(SHOULDER_WIDTH_M, x2 - x1, focal_px), "width", None
        # Nesne kesik ve güvenilir ölçü yok: yanlış mesafe yazmaktansa boş bırak
        return None, None, None

    def track(self, frame, focal_px: float, object_sizes: Dict[str, float]) -> List[dict]:
        # Modele düşük eşik veriyoruz ki ByteTrack zayıf kutularla da mevcut izi sürdürebilsin;
        # yeni iz açma eşiği tracker.yaml'da (new_track_thresh) yüksek tutuluyor
        results = self.model.track(frame, persist=True, conf=min(self.conf, 0.10), classes=self.class_ids,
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
            dist, method, face = self.estimate_distance(name, xyxy, frame.shape, focal_px,
                                                        object_sizes, frame)
            detections.append({
                "track_id": tid,
                "class_name": name,
                "confidence": conf,
                "box": tuple(xyxy),
                "center": box_center(xyxy),
                "distance_m": dist,
                "distance_method": method,
                "face": face,
            })
        return detections

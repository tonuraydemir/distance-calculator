"""Ultralytics YOLO detector + tracker wrapper, with per-object distance estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2

from .config import CONFIG_DIR, PROJECT_ROOT, load_length_classes
from .geometry import box_center, distance_to_camera

# Ortalama ölçüler (metre). Yüz genişliği YuNet yüz kutusunun yaklaşık genişliğidir.
FACE_WIDTH_M = 0.155
SHOULDER_WIDTH_M = 0.45
EDGE_MARGIN_PX = 4

# OpenCV'nin resmi YuNet yüz dedektörü (OpenCV 5'te Haar cascade yok). İlk çalıştırmada indirilir.
YUNET_FILE = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")


class LabelMap:
    """Synonyms and ignored names for the prompt-free model (config/label_map.json)."""

    def __init__(self, synonyms: Dict[str, str], ignore: Sequence[str]):
        import re

        self.synonyms = synonyms
        self.ignore = [re.compile(p) for p in ignore]

    @classmethod
    def load(cls) -> "LabelMap":
        import json

        path = CONFIG_DIR / "label_map.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return cls(data.get("synonyms", {}), data.get("ignore", []))

    def name(self, raw: str) -> str:
        return self.synonyms.get(raw, raw)

    def skip(self, name: str, box, frame_shape) -> bool:
        if any(p.search(name) for p in self.ignore):
            return True
        # Karenin yarısından büyük, kişi olmayan kutu genelde arka plan/sahne etiketidir
        h, w = frame_shape[:2]
        area = (box[2] - box[0]) * (box[3] - box[1])
        if name == "person":
            return False
        # Karenin yarısından büyük kutu genelde arka plan/sahne; çok küçük kutu genelde desen/gürültü
        return area > 0.5 * w * h or area < 0.002 * w * h


def load_vocabulary() -> List[str]:
    """Class names for the open-vocabulary model (config/classes.txt)."""
    path = CONFIG_DIR / "classes.txt"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    names = [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    return names or ["person"]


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

    def __init__(self, model_path: str = "auto", conf: float = 0.35,
                 classes: Optional[Sequence[str]] = None,
                 tracker: str = str(CONFIG_DIR / "tracker.yaml"),
                 device: Optional[str] = None, imgsz: Optional[int] = None, hands: bool = True,
                 vocabulary: str = "list"):
        import torch
        from ultralytics import YOLO  # ağır import, sadece gerektiğinde

        class_list = load_vocabulary()

        def load(name):
            # Ağırlık dosyası her zaman proje klasöründe aransın/indirilsin (çalışma dizininden bağımsız)
            model = YOLO(name if Path(name).is_absolute() else str(PROJECT_ROOT / name))
            if Path(name).name.startswith("yoloe") and "-pf" not in Path(name).name:
                # Açık sözlüklü model: config/classes.txt'deki isimleri metin olarak tanır (kalem dahil)
                model.set_classes(class_list, model.get_text_pe(class_list))
            return model

        gpu = torch.cuda.is_available()
        if model_path == "auto":
            model_path, device, imgsz = self._choose_setup(load, gpu, device, imgsz, vocabulary)
        else:
            device = device if device is not None else (0 if gpu else "cpu")
        self.imgsz = imgsz or 640
        self.model_name = Path(model_path).name
        self.on_gpu = gpu and device != "cpu"
        self.model = load(model_path)
        where = f"GPU {torch.cuda.get_device_name(0)}" if self.on_gpu else "CPU"
        print(f"Model {self.model_name} on {where}, input size {self.imgsz}")
        self.names: Dict[int, str] = self.model.names
        self.conf = conf
        self.tracker = tracker if Path(tracker).exists() else "bytetrack.yaml"
        self.device = device
        self.class_ids = None
        if classes:
            lookup = {v: k for k, v in self.names.items()}
            classes = [c for c in classes if c != "hand"]  # el YOLO sınıfı değil, ayrı dedektör
            unknown = [c for c in classes if c not in lookup]
            if unknown:
                raise ValueError(f"Unknown class names: {unknown}")
            self.class_ids = [lookup[c] for c in classes]
        self.face_detector = load_face_detector()
        self.length_classes = load_length_classes()
        self.label_map = LabelMap.load()
        self.hands = None
        if hands and (classes is None or "hand" in classes):
            from .hands import HandDetector

            self.hands = HandDetector()

    @staticmethod
    def _choose_setup(load, gpu: bool, device, imgsz, vocabulary: str = "list"):
        """Pick model, device and input size for this computer.

        YOLOE is an open-vocabulary YOLO: it detects the class names written in
        config/classes.txt (pen, glasses, keys ... which the 80 COCO classes do not have).
        The GPU is used with the larger yoloe-11m only if it is really fast: laptop GPUs
        (e.g. MX550) slow down a lot on battery and can then be slower than the CPU.
        """
        import time

        import numpy as np

        if gpu and device in (None, 0, "0", "cuda"):
            probe = load("yolo11m.pt")  # aynı boyutta, metin kodlayıcısız: hız testi için yeterli ve hızlı
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            for _ in range(2):
                probe.predict(dummy, device=0, verbose=False)
            start = time.perf_counter()
            for _ in range(3):
                probe.predict(dummy, device=0, verbose=False)
            per_frame = (time.perf_counter() - start) / 3
            print(f"GPU test: yoloe-11m {per_frame * 1000:.0f} ms per frame")
            if per_frame < 0.08:
                return ("yoloe-11m-seg-pf.pt" if vocabulary == "anything" else "yoloe-11m-seg.pt"), 0, imgsz or 640
            print("GPU is slow right now (on battery?), using the CPU. Plug in the charger for the bigger model.")
        # CPU: yoloe-11s, 544 giriş boyutuyla ~4-5 FPS
        return ("yoloe-11s-seg-pf.pt" if vocabulary == "anything" else "yoloe-11s-seg.pt"), "cpu", imgsz or 544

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

        # Oturan / sadece üst gövdesi görünen kişi: kutu boyu 1.70 m'lik bir insanı temsil etmez
        partial_person = name == "person" and (y2 - y1) < 1.6 * (x2 - x1)
        real_h = object_sizes.get(name)
        if real_h and name in self.length_classes:
            # Kalem, telefon gibi nesneler her açıda tutulabilir: en uzun kenarı kullan
            if not (cut_v or cut_h):
                return distance_to_camera(real_h, max(x2 - x1, y2 - y1), focal_px), "length", None
            return None, None, None
        if real_h and not cut_v and not partial_person:
            return distance_to_camera(real_h, y2 - y1, focal_px), "height", None
        if name == "person" and (cut_v or partial_person) and not cut_h:
            # Gövde kadrajdan taşıyor ama omuzlar görünüyor: genişlikten hesapla
            return distance_to_camera(SHOULDER_WIDTH_M, x2 - x1, focal_px), "width", None
        # Nesne kesik ve güvenilir ölçü yok: yanlış mesafe yazmaktansa boş bırak
        return None, None, None

    def track(self, frame, focal_px: float, object_sizes: Dict[str, float]) -> List[dict]:
        # Modele düşük eşik veriyoruz ki ByteTrack zayıf kutularla da mevcut izi sürdürebilsin;
        # yeni iz açma eşiği tracker.yaml'da (new_track_thresh) yüksek tutuluyor
        results = self.model.track(frame, persist=True, conf=min(self.conf, 0.10), classes=self.class_ids,
                                   agnostic_nms=True,  # aynı nesneye iki farklı sınıf verilmesin
                                   tracker=self.tracker, device=self.device, imgsz=self.imgsz,
                                   verbose=False)
        boxes = results[0].boxes
        detections = []

        # Elleri ayrı bul: COCO'da "hand" sınıfı yok, YOLO eli donut/top vb. sanabiliyor
        hand_boxes = []
        if self.hands is not None and self.hands.available:
            from .hands import hand_detection

            for hid, hbox, side in self.hands.track(self.hands.detect(frame)):
                hand_boxes.append(hbox)
                detections.append(hand_detection(hid, hbox, side, focal_px))

        # Takipçi henüz kimlik atamadıysa id None gelir
        if boxes is None or boxes.id is None:
            return detections
        for xyxy, tid, cls, conf in zip(boxes.xyxy.tolist(), boxes.id.int().tolist(),
                                        boxes.cls.int().tolist(), boxes.conf.tolist()):
            name = self.label_map.name(self.names[cls])
            if self.label_map.skip(name, xyxy, frame.shape):
                continue  # sahne / vücut parçası / tüm kareyi kaplayan arka plan
            if name != "person" and hand_boxes:
                from .hands import is_hand_confusion

                if is_hand_confusion(xyxy, hand_boxes):
                    continue  # bu kutu aslında el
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

"""Hand detection with MediaPipe Hand Landmarker.

The COCO classes YOLO knows have no "hand", so a hand in front of a webcam is often
reported as a small object (donut, sports ball, toothbrush ...). We detect hands
separately, remove YOLO boxes that are really a hand, and add the hands as their own
class with a simple box tracker.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2

from .config import PROJECT_ROOT
from .geometry import box_center

HAND_MODEL_FILE = PROJECT_ROOT / "models" / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
HAND_LENGTH_M = 0.19   # ortalama el uzunluğu (bilekten parmak ucuna)
HAND_ID_OFFSET = 1000  # el kimlikleri YOLO kimlikleriyle çakışmasın


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlap_of(a: Sequence[float], b: Sequence[float]) -> float:
    """Fraction of box a that lies inside box b."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0.0


def load_hand_landmarker():
    """MediaPipe HandLandmarker, or None when mediapipe / the model is not available."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not HAND_MODEL_FILE.exists():
            import urllib.request

            HAND_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading hand model to {HAND_MODEL_FILE} ...")
            urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_FILE)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_MODEL_FILE)),
            running_mode=vision.RunningMode.IMAGE, num_hands=4,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5)
        return mp, vision.HandLandmarker.create_from_options(options)
    except Exception as exc:  # el modeli yoksa sadece YOLO ile devam et
        print(f"Hand detector not available ({exc}); hands will not be separated.")
        return None, None


class HandDetector:
    """Finds hands and gives each one a stable id across frames."""

    def __init__(self, pad: float = 0.12, max_lost: int = 10):
        self.mp, self.landmarker = load_hand_landmarker()
        self.pad = pad
        self.max_lost = max_lost
        self._tracks: List[dict] = []   # {"id", "box", "lost"}
        self._next_id = HAND_ID_OFFSET + 1

    @property
    def available(self) -> bool:
        return self.landmarker is not None

    def detect(self, frame) -> List[Tuple[Tuple[float, float, float, float], str]]:
        """List of (xyxy box, "Left"/"Right") for every hand in the frame."""
        if not self.available:
            return []
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(image)
        hands = []
        for landmarks, handed in zip(result.hand_landmarks, result.handedness):
            xs = [p.x * w for p in landmarks]
            ys = [p.y * h for p in landmarks]
            # Landmark noktaları elin iskeleti; kutuyu biraz genişlet ki avucu tam kapsasın
            bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            pad = self.pad * max(bw, bh)
            box = (max(0.0, min(xs) - pad), max(0.0, min(ys) - pad),
                   min(float(w), max(xs) + pad), min(float(h), max(ys) + pad))
            hands.append((box, handed[0].category_name if handed else ""))
        return hands

    def track(self, hands) -> List[Tuple[int, Tuple[float, float, float, float], str]]:
        """Greedy IoU matching to the hands of the previous frames -> (id, box, side)."""
        out, used = [], set()
        for box, side in hands:
            best, best_iou = None, 0.2
            for t in self._tracks:
                if t["id"] in used:
                    continue
                score = iou(box, t["box"])
                if score > best_iou:
                    best, best_iou = t, score
            if best is None:
                best = {"id": self._next_id, "box": box, "lost": 0}
                self._next_id += 1
                self._tracks.append(best)
            best.update(box=box, lost=0)
            used.add(best["id"])
            out.append((best["id"], box, side))
        for t in self._tracks:
            if t["id"] not in used:
                t["lost"] += 1
        self._tracks = [t for t in self._tracks if t["lost"] <= self.max_lost]
        return out


def is_hand_confusion(det_box, hand_boxes, iou_thr: float = 0.45, inside_thr: float = 0.85) -> bool:
    """True when a YOLO box is (mostly) just a hand.

    A held phone or bottle overlaps the hand only partly and sticks out of it, so it
    is kept; a "donut" that is the hand itself sits inside the hand box.
    """
    det_area = (det_box[2] - det_box[0]) * (det_box[3] - det_box[1])
    for hb in hand_boxes:
        hand_area = (hb[2] - hb[0]) * (hb[3] - hb[1])
        # İnce/küçük bir nesne (kalem) elin içinde kalabilir: sadece el boyutundaki kutular silinir
        if iou(det_box, hb) >= iou_thr or (overlap_of(det_box, hb) >= inside_thr and det_area >= 0.4 * hand_area):
            return True
    return False


def hand_detection(track_id: int, box, side: str, focal_px: float) -> dict:
    from .geometry import distance_to_camera

    length_px = max(box[2] - box[0], box[3] - box[1])
    return {
        "track_id": track_id,
        "class_name": "hand",
        "confidence": 1.0,
        "box": tuple(box),
        "center": box_center(box),
        "distance_m": distance_to_camera(HAND_LENGTH_M, length_px, focal_px),
        "distance_method": "hand size",
        "face": None,
        "side": side,
    }


def hand_box_or_none(hands) -> Optional[list]:
    return [b for b, _ in hands] if hands else None

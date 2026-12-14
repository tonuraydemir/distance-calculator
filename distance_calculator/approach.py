"""Track history, approach detection and session logging.

For every tracked object we keep its path (image centre per frame) and its estimated
distance to the camera. From the trend of that distance we decide whether the object is
APPROACHING, RECEDING or STATIONARY. Each object is written to the session log with its
class name, how close it came to the camera and the path it followed.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from .geometry import linear_slope

APPROACHING = "APPROACHING"
RECEDING = "RECEDING"
STATIONARY = "STATIONARY"
UNKNOWN = "UNKNOWN"


@dataclass
class Sample:
    frame: int
    time_s: float
    center: Tuple[float, float]
    box: Tuple[float, float, float, float]
    distance_m: Optional[float]


@dataclass
class TrackRecord:
    track_id: int
    class_name: str
    samples: List[Sample] = field(default_factory=list)
    state: str = UNKNOWN
    approach_events: int = 0
    last_seen_frame: int = 0
    last_event_time: float = -1e9
    _recent: Deque[float] = field(default_factory=lambda: deque(maxlen=5))
    _class_votes: Counter = field(default_factory=Counter)

    # ---------------------------------------------------------------- derived values
    @property
    def first_seen(self) -> float:
        return self.samples[0].time_s

    @property
    def last_seen(self) -> float:
        return self.samples[-1].time_s

    @property
    def closest(self) -> Optional[Sample]:
        with_dist = [s for s in self.samples if s.distance_m is not None]
        return min(with_dist, key=lambda s: s.distance_m) if with_dist else None

    @property
    def farthest(self) -> Optional[Sample]:
        with_dist = [s for s in self.samples if s.distance_m is not None]
        return max(with_dist, key=lambda s: s.distance_m) if with_dist else None

    @property
    def duration(self) -> float:
        """Seconds between the first and the last time the object was seen."""
        return self.last_seen - self.first_seen

    @property
    def max_box_area(self) -> float:
        return max((s.box[2] - s.box[0]) * (s.box[3] - s.box[1]) for s in self.samples)

    def smoothed_distance(self) -> Optional[float]:
        # Tek karedeki kutu gürültülü olabilir, son 5 ölçümün medyanını kullan
        return statistics.median(self._recent) if self._recent else None

    def path(self) -> List[Tuple[int, int]]:
        return [(int(s.center[0]), int(s.center[1])) for s in self.samples]

    def to_dict(self) -> dict:
        closest = self.closest
        start = self.samples[0]
        end = self.samples[-1]
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "first_seen_s": round(self.first_seen, 3),
            "last_seen_s": round(self.last_seen, 3),
            "frames": len(self.samples),
            "approached_camera": self.approach_events > 0,
            "final_state": self.state,
            "closest_distance_m": round(closest.distance_m, 3) if closest else None,
            "closest_at_s": round(closest.time_s, 3) if closest else None,
            "farthest_distance_m": round(self.farthest.distance_m, 3) if self.farthest else None,
            "seconds_in_view": round(self.duration, 3),
            "start_distance_m": _round(start.distance_m),
            "end_distance_m": _round(end.distance_m),
            "max_box_area_px": round(self.max_box_area, 1),
            "path": [
                {"frame": s.frame, "t": round(s.time_s, 3), "x": round(s.center[0], 1),
                 "y": round(s.center[1], 1), "distance_m": _round(s.distance_m)}
                for s in self.samples
            ],
        }


def _round(value: Optional[float], digits: int = 3) -> Optional[float]:
    return None if value is None else round(value, digits)


class ApproachMonitor:
    """Keeps one TrackRecord per track id and classifies its motion relative to the camera.

    speed_threshold  m/s change of distance that counts as moving towards / away
    area_threshold   relative box-area growth per second used when the class size is unknown
    window           number of recent samples used for the trend
    max_missing      frames a track may be invisible before it is closed and logged
    relink_seconds   a new tracker id that appears within this time near a lost object of the
                     same class is treated as the same object (one row instead of duplicates)
    """

    def __init__(self, logger: "SessionLogger", speed_threshold: float = 0.15,
                 area_threshold: float = 0.10, window: int = 15, max_missing: int = 90,
                 relink_seconds: float = 6.0, relink_radius: float = 1.0):
        self.logger = logger
        self.speed_threshold = speed_threshold
        self.area_threshold = area_threshold
        self.window = window
        self.max_missing = max_missing
        self.relink_seconds = relink_seconds
        self.relink_radius = relink_radius
        self.current_frame = 0
        self.alias: Dict[int, int] = {}  # takipçinin yeni id'si -> nesnenin ilk (kalıcı) id'si
        self.split: Dict[tuple, int] = {}  # (takipçi id, sınıf) -> ayrı nesne id'si
        self._next_split_id = 5000
        self.active: Dict[int, TrackRecord] = {}
        self.finished: List[TrackRecord] = []  # kameradan çıkmış nesneler (dashboard listesi için)

    def update(self, frame_idx: int, time_s: float, detections: List[dict]) -> None:
        """detections: dicts with track_id, class_name, box, center, distance_m.

        det["track_id"] is replaced by the object's stable id, so drawing and selection
        keep working with one id per object even when the tracker switched ids.
        """
        self.current_frame = frame_idx
        claimed = set()
        for det in detections:
            # Takipçi bazen bir izi başka bir nesneye taşır (yüzün önüne tutulan kart, kişinin id'sini alır).
            # Sınıf belirgin şekilde değiştiyse bunu yeni bir nesne say.
            key = (det["track_id"], det["class_name"])
            if key in self.split:
                det["track_id"] = self.split[key]
            tid = self.alias.get(det["track_id"], det["track_id"])
            rec = self.active.get(tid)
            if rec is not None and self._is_other_object(rec, det["class_name"]):
                self._next_split_id += 1
                self.split[key] = self._next_split_id
                det["track_id"] = self._next_split_id
                rec = None
            if rec is None:
                rec = self._relink(det, frame_idx, time_s, claimed)
                if rec is not None:
                    self.alias[det["track_id"]] = rec.track_id
                else:
                    rec = TrackRecord(det["track_id"], det["class_name"])
                    self.active[det["track_id"]] = rec
            det["track_id"] = rec.track_id
            claimed.add(rec.track_id)
            # YOLO bazen aynı nesneye farklı sınıf verir (bus/truck); en sık görüleni kullan
            rec._class_votes[det["class_name"]] += 1
            rec.class_name = rec._class_votes.most_common(1)[0][0]
            if det["distance_m"] is not None:
                rec._recent.append(det["distance_m"])
            rec.samples.append(Sample(frame_idx, time_s, det["center"], det["box"], rec.smoothed_distance()))
            rec.last_seen_frame = frame_idx
            self._classify(rec)

        # Uzun süre görünmeyen izleri kapat ve kaydet
        for tid in [t for t, r in self.active.items() if frame_idx - r.last_seen_frame > self.max_missing]:
            self._finish(self.active.pop(tid))
            self.alias = {k: v for k, v in self.alias.items() if v != tid}
            self.split = {k: v for k, v in self.split.items() if v != tid}

    @staticmethod
    def _is_other_object(rec: "TrackRecord", class_name: str, min_votes: int = 5) -> bool:
        """True if a well-established track suddenly gets a class it has (almost) never had."""
        if class_name == rec.class_name:
            return False
        majority = rec._class_votes[rec.class_name]
        return majority >= min_votes and rec._class_votes[class_name] < 0.3 * majority

    def _relink(self, det: dict, frame_idx: int, time_s: float, claimed: set) -> Optional[TrackRecord]:
        """Find the lost object a new tracker id most likely belongs to.

        Candidate: same class, not visible in this frame, lost for at most relink_seconds,
        last centre closer than relink_radius x (size of the new box).
        """
        x1, y1, x2, y2 = det["box"]
        radius = self.relink_radius * max(x2 - x1, y2 - y1)
        best, best_dist = None, float("inf")
        for rec in self.active.values():
            if rec.track_id in claimed or rec.last_seen_frame >= frame_idx:
                continue
            if rec.class_name != det["class_name"] or time_s - rec.last_seen > self.relink_seconds:
                continue
            # Kimlik değişimi genelde nesne aynı yerdeyken olur: son konuma yakınlığa bak
            last = rec.samples[-1].center
            dist = ((last[0] - det["center"][0]) ** 2 + (last[1] - det["center"][1]) ** 2) ** 0.5
            if dist <= radius and dist < best_dist:
                best, best_dist = rec, dist
        return best

    def _classify(self, rec: TrackRecord) -> None:
        recent = rec.samples[-self.window:]
        if len(recent) < max(5, self.window // 2):
            return
        times = [s.time_s for s in recent]
        if all(s.distance_m is not None for s in recent):
            # Mesafe zamanla azalıyorsa (negatif eğim) nesne kameraya yaklaşıyor
            dists = [s.distance_m for s in recent]
            slope = linear_slope(times, dists)
            limit = self.speed_threshold
            # Yerinde otururken ölçüm gürültüsü "yaklaşıyor" sanılmasın: pencerede gerçekten
            # en az 15 cm (ya da mesafenin %8'i) yaklaşmış olmalı
            if dists[0] - dists[-1] < max(0.15, 0.08 * dists[0]) and slope < 0:
                slope = max(slope, -0.29 * limit) if rec.state != APPROACHING else slope
        else:
            # Gerçek boyutu bilinmeyen sınıflarda kutu alanının büyüme oranına bak
            areas = [(s.box[2] - s.box[0]) * (s.box[3] - s.box[1]) for s in recent]
            mean_area = sum(areas) / len(areas)
            slope = -linear_slope(times, areas) / mean_area if mean_area > 0 else 0.0
            limit = self.area_threshold

        # Histerezis: yaklaşan nesne kısa bir yavaşlamada hemen "durağan" sayılmasın,
        # yoksa aynı yaklaşma birden fazla olay olarak loglanır
        if slope < -limit or (rec.state == APPROACHING and slope < -0.3 * limit):
            new_state = APPROACHING
        elif slope > limit:
            new_state = RECEDING
        else:
            new_state = STATIONARY

        if new_state == APPROACHING and rec.state != APPROACHING:
            # Aynı nesne için 5 sn içinde ikinci olay yazma (tek yaklaşma = tek satır)
            if recent[-1].time_s - rec.last_event_time >= 5.0:
                rec.approach_events += 1
                rec.last_event_time = recent[-1].time_s
                self.logger.write_event(rec, recent[-1])
        rec.state = new_state

    def _finish(self, rec: TrackRecord) -> None:
        self.logger.write_track(rec)
        if len(rec.samples) >= self.logger.min_frames:
            self.finished.append(rec)

    def is_visible(self, rec: TrackRecord) -> bool:
        """Seen in the last few frames (a lost track stays in `active` for a while)."""
        return rec.track_id in self.active and self.current_frame - rec.last_seen_frame <= 3

    def all_records(self) -> List[TrackRecord]:
        """Finished and active tracks (short false detections left out), oldest first."""
        active = [r for r in self.active.values() if len(r.samples) >= self.logger.min_frames]
        return sorted(self.finished + active, key=lambda r: r.first_seen)

    def close_all(self) -> None:
        for rec in list(self.active.values()):
            self._finish(rec)
        self.active.clear()


class SessionLogger:
    """Writes everything about one run into logs/<timestamp>/.

    events.csv   one line each time an object starts approaching the camera
    tracks.csv   one summary line per object (class, closest distance, approached or not)
    tracks.json  the full record of every object, including its whole path
    paths/       an image per object with its path drawn on the frame
    """

    def __init__(self, root: Path, min_frames: int = 5):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = Path(root) / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "paths").mkdir(exist_ok=True)
        self.min_frames = min_frames
        self.records: List[dict] = []
        self.last_frame = None  # path görselleri için son kare
        self.on_event = None    # isteğe bağlı geri çağırma: on_event(message) (dashboard olay listesi)

        self._events = open(self.dir / "events.csv", "w", newline="", encoding="utf-8")
        self._events_csv = csv.writer(self._events)
        self._events_csv.writerow(["time_s", "frame", "track_id", "class_name", "event", "distance_m", "x", "y"])

    def write_event(self, rec: TrackRecord, sample: Sample) -> None:
        self._events_csv.writerow([round(sample.time_s, 3), sample.frame, rec.track_id, rec.class_name,
                                   "approach_started", _round(sample.distance_m),
                                   round(sample.center[0], 1), round(sample.center[1], 1)])
        self._events.flush()
        dist = f"{sample.distance_m:.2f} m" if sample.distance_m is not None else "n/a"
        message = f"[{sample.time_s:7.2f}s] {rec.class_name} #{rec.track_id} is approaching the camera ({dist})"
        print(message)
        if self.on_event:
            self.on_event(message)

    def write_track(self, rec: TrackRecord) -> None:
        # Çok kısa izler genelde yanlış tespittir, kaydetme
        if len(rec.samples) < self.min_frames:
            return
        self.records.append(rec.to_dict())
        if self.last_frame is not None:
            from .drawing import draw_path_image, imwrite

            image = draw_path_image(self.last_frame, rec)
            imwrite(self.dir / "paths" / f"{rec.class_name.replace(' ', '_')}_{rec.track_id}.png", image)

    def close(self) -> Path:
        self._events.close()
        (self.dir / "tracks.json").write_text(json.dumps(self.records, indent=2), encoding="utf-8")
        with open(self.dir / "tracks.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["track_id", "class_name", "first_seen_s", "last_seen_s", "frames",
                             "seconds_in_view", "approached_camera", "closest_distance_m", "farthest_distance_m", "closest_at_s",
                             "start_distance_m", "end_distance_m", "final_state"])
            for r in sorted(self.records, key=lambda r: r["first_seen_s"]):
                writer.writerow([r["track_id"], r["class_name"], r["first_seen_s"], r["last_seen_s"],
                                 r["frames"], r["seconds_in_view"], r["approached_camera"],
                                 r["closest_distance_m"], r["farthest_distance_m"], r["closest_at_s"], r["start_distance_m"], r["end_distance_m"],
                                 r["final_state"]])
        return self.dir

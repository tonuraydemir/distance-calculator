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
    """

    def __init__(self, logger: "SessionLogger", speed_threshold: float = 0.15,
                 area_threshold: float = 0.10, window: int = 15, max_missing: int = 30):
        self.logger = logger
        self.speed_threshold = speed_threshold
        self.area_threshold = area_threshold
        self.window = window
        self.max_missing = max_missing
        self.active: Dict[int, TrackRecord] = {}
        self.finished: List[TrackRecord] = []  # kameradan çıkmış nesneler (dashboard listesi için)

    def update(self, frame_idx: int, time_s: float, detections: List[dict]) -> None:
        """detections: dicts with track_id, class_name, box, center, distance_m."""
        for det in detections:
            rec = self.active.get(det["track_id"])
            if rec is None:
                rec = TrackRecord(det["track_id"], det["class_name"])
                self.active[det["track_id"]] = rec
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

    def _classify(self, rec: TrackRecord) -> None:
        recent = rec.samples[-self.window:]
        if len(recent) < max(5, self.window // 2):
            return
        times = [s.time_s for s in recent]
        if all(s.distance_m is not None for s in recent):
            # Mesafe zamanla azalıyorsa (negatif eğim) nesne kameraya yaklaşıyor
            slope = linear_slope(times, [s.distance_m for s in recent])
            limit = self.speed_threshold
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
            rec.approach_events += 1
            self.logger.write_event(rec, recent[-1])
        rec.state = new_state

    def _finish(self, rec: TrackRecord) -> None:
        self.logger.write_track(rec)
        if len(rec.samples) >= self.logger.min_frames:
            self.finished.append(rec)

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

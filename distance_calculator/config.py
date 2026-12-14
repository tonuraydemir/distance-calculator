"""Calibration file and reference object sizes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
CALIBRATION_FILE = CONFIG_DIR / "calibration.json"
OBJECT_SIZES_FILE = CONFIG_DIR / "object_sizes.json"


@dataclass
class Calibration:
    """Camera and scene calibration.

    focal_length_px    pinhole focal length in pixels (None -> estimated from horizontal_fov_deg)
    horizontal_fov_deg fallback field of view used when no focal length is calibrated
    pixels_per_meter   scale of a reference plane (None -> 3D estimate from object sizes is used)
    calibrated_width   frame width the focal length was measured at (focal scales with resolution)
    """

    focal_length_px: Optional[float] = None
    horizontal_fov_deg: float = 65.0
    pixels_per_meter: Optional[float] = None
    calibrated_width: Optional[int] = None
    notes: Dict[str, str] = field(default_factory=dict)

    def focal_for_width(self, frame_width: int) -> float:
        """Focal length in pixels for the current frame width."""
        from .geometry import focal_from_fov

        if self.focal_length_px is None:
            return focal_from_fov(frame_width, self.horizontal_fov_deg)
        # Kalibrasyon farklı çözünürlükte yapıldıysa odak uzaklığını ölçekle
        if self.calibrated_width and self.calibrated_width != frame_width:
            return self.focal_length_px * frame_width / self.calibrated_width
        return self.focal_length_px

    @classmethod
    def load(cls, path: Path = CALIBRATION_FILE) -> "Calibration":
        if not Path(path).exists():
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save(self, path: Path = CALIBRATION_FILE) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def load_object_sizes(path: Path = OBJECT_SIZES_FILE) -> Dict[str, float]:
    """Typical real-world heights (metres) per COCO class name."""
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: float(v) for k, v in data.items() if not k.startswith("_")}


def load_length_classes(path: Path = OBJECT_SIZES_FILE) -> set:
    """Classes whose size in object_sizes.json is a LENGTH (longest side), e.g. a pen."""
    if not Path(path).exists():
        return set()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return set(data.get("_length_classes", []))

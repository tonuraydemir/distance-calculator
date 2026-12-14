"""Mouse selection of the two targets whose distance is measured."""

from __future__ import annotations

from typing import List, Optional

import cv2


class TargetSelector:
    """Keeps up to two selected track ids.

    Selection is stored by track id (not by box), so the same objects stay selected
    while they move, as long as the tracker keeps their ids.
    Left click on a box: select / unselect.  Right click: clear.
    """

    def __init__(self, initial: Optional[List[int]] = None):
        self.selected: List[int] = list(initial or [])[:2]
        self._detections: List[dict] = []

    def set_detections(self, detections: List[dict]) -> None:
        self._detections = detections

    def clear(self) -> None:
        self.selected.clear()

    def on_mouse(self, event, x, y, flags, param) -> None:
        if event == cv2.EVENT_RBUTTONDOWN:
            self.clear()
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # Tıklanan noktayı içeren en küçük kutuyu seç (iç içe kutularda daha doğru)
        hits = [d for d in self._detections
                if d["box"][0] <= x <= d["box"][2] and d["box"][1] <= y <= d["box"][3]]
        if not hits:
            return
        hit = min(hits, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
        tid = hit["track_id"]
        if tid in self.selected:
            self.selected.remove(tid)
        else:
            if len(self.selected) == 2:
                self.selected.pop(0)  # en eski seçimi bırak
            self.selected.append(tid)

    def pair(self, detections: List[dict]):
        """The two selected detections in the current frame, or None."""
        by_id = {d["track_id"]: d for d in detections}
        if len(self.selected) == 2 and all(t in by_id for t in self.selected):
            return by_id[self.selected[0]], by_id[self.selected[1]]
        return None

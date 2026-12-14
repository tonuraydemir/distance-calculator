"""Pure geometry helpers: pixel distance, pinhole depth and pairwise physical distance.

Everything here is plain NumPy/math so it can be unit-tested without a camera or a model.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

Point = Tuple[float, float]


def box_center(box: Sequence[float]) -> Point:
    """Centre (x, y) of an xyxy box."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def pixel_distance(p1: Point, p2: Point) -> float:
    """Euclidean distance between two image points, in pixels."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def focal_from_fov(frame_width: int, horizontal_fov_deg: float) -> float:
    """Focal length in pixels from the horizontal field of view.

    f = (W / 2) / tan(FOV / 2)
    """
    # Kalibrasyon yoksa kaba bir odak uzaklığı tahmini (çoğu webcam için ~60-70 derece)
    return (frame_width / 2.0) / math.tan(math.radians(horizontal_fov_deg) / 2.0)


def focal_from_reference(pixel_length: float, known_distance_m: float, known_size_m: float) -> float:
    """Calibrate the focal length from one reference object.

    An object of real size H (m) seen at distance D (m) covers h pixels:  f = h * D / H
    """
    if known_size_m <= 0 or known_distance_m <= 0:
        raise ValueError("known size and distance must be positive")
    return pixel_length * known_distance_m / known_size_m


def distance_to_camera(real_height_m: float, pixel_height: float, focal_px: float) -> Optional[float]:
    """Pinhole-camera range estimate:  Z = f * H / h   (metres).

    Returns None when the box is degenerate.
    """
    # Benzer üçgenler: nesne kameraya yaklaştıkça kutu yüksekliği (h) büyür, Z küçülür
    if pixel_height <= 1 or real_height_m <= 0:
        return None
    return focal_px * real_height_m / pixel_height


def back_project(point: Point, depth_m: float, focal_px: float, principal: Point) -> Tuple[float, float, float]:
    """Image point + depth -> camera coordinates (X, Y, Z) in metres."""
    u, v = point
    cx, cy = principal
    return (u - cx) * depth_m / focal_px, (v - cy) * depth_m / focal_px, depth_m


def physical_distance_plane(pixel_dist: float, pixels_per_meter: float) -> float:
    """Distance on a calibrated reference plane (e.g. the floor in a top-down view)."""
    if pixels_per_meter <= 0:
        raise ValueError("pixels_per_meter must be positive")
    return pixel_dist / pixels_per_meter


def physical_distance_3d(p1: Point, z1: float, p2: Point, z2: float,
                         focal_px: float, principal: Point) -> float:
    """Distance between two objects in 3D, using each object's own depth estimate."""
    a = back_project(p1, z1, focal_px, principal)
    b = back_project(p2, z2, focal_px, principal)
    return math.dist(a, b)


def linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares slope dy/dx (0 when there is not enough spread in x)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx < 1e-9:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx

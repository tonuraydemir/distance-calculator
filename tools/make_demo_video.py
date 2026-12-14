"""Create a short synthetic test video (data/demo_approach.mp4) without a camera.

It takes the sample street image that ships with Ultralytics and slowly zooms towards
one point, so the people in it grow in the frame - as if they were walking towards the
camera. Useful to test approach detection and logging on any computer.

Run:  python tools/make_demo_video.py
"""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main(seconds: float = 6.0, fps: int = 25, size=(960, 540), zoom_end: float = 2.2):
    import ultralytics

    src = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    image = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    out_dir = ROOT / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "demo_approach.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    # Yakınlaşma merkezi: görüntüdeki soldaki yayaların civarı
    cx, cy = w * 0.30, h * 0.62
    aspect = size[0] / size[1]
    n = int(seconds * fps)
    for i in range(n):
        zoom = 1.0 + (zoom_end - 1.0) * i / (n - 1)
        crop_w = w / zoom
        crop_h = min(h / zoom, crop_w / aspect)
        crop_w = crop_h * aspect
        x0 = int(np.clip(cx - crop_w / 2, 0, w - crop_w))
        y0 = int(np.clip(cy - crop_h / 2, 0, h - crop_h))
        crop = image[y0:y0 + int(crop_h), x0:x0 + int(crop_w)]
        writer.write(cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR))
    writer.release()
    print(f"Wrote {out_path} ({n} frames)")


if __name__ == "__main__":
    main()

# Distance Calculator

CS414 Computer Vision – Project 13: Distance calculation.

The program detects and tracks objects in a video or webcam stream with **OpenCV** and
**Ultralytics YOLO**, measures the distance between two selected targets, and records
which objects approach the camera, how close they get and the path they follow.

| Slide step | Where it is done |
|---|---|
| 01 Clearly labelled pixel distance | `main.py` draws the line between the two selected targets and a `Pixel Distance` banner |
| 02 Preserve the selected targets | `TargetSelector` stores **track ids**, so the selection follows the objects while they move |
| 03 Calibrate physical distance separately | `calibrate.py` (focal length or reference-plane scale) → `config/calibration.json` |
| 04 From pairwise distance to reference mapping | pixel distance → metres with the plane scale, or with a 3D pinhole estimate |
| Extra: approaching objects | `ApproachMonitor` logs class name, closest distance and full path of each object |

## How it works

1. **Detection + tracking** – YOLO (`yolo11n.pt`) finds objects, ByteTrack keeps a stable id per object.
2. **Distance to camera** – pinhole model, `Z = f · H / h`
   (`f` focal length in px, `H` typical real height of the class from `config/object_sizes.json`, `h` box height in px).
   The last 5 values are median-filtered.
3. **Distance between two targets**
   * *plane*: `d = pixel_distance / pixels_per_meter` when a reference plane is calibrated (top-down scenes),
   * *3D est.*: both centres are back-projected with their own depth, `X = (u − cx)·Z / f`, then the Euclidean distance.
4. **Approach detection** – the slope of distance over time (last 15 samples). Faster than −0.15 m/s means
   `APPROACHING`. For classes without a known size, the growth rate of the box area is used instead.
5. **Logging** – every run writes `logs/<date_time>/`:
   * `events.csv` – a line each time an object *starts* approaching (time, class, id, distance),
   * `tracks.csv` – one summary line per object (class, approached or not, closest distance, when),
   * `tracks.json` – the full path of every object (frame, time, x, y, distance),
   * `paths/<class>_<id>.png` – the path drawn on the frame (green = start, red = end, star = closest point),
   * `annotated.mp4` (with `--save-video`) and `last_frame.png`.

## Setup (PyCharm, Windows)

```powershell
git clone https://github.com/tonuraydemir/distance-calculator.git
cd distance-calculator
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

In PyCharm: **File → Open** the folder, then **Settings → Project → Python Interpreter → Add → Existing**
and choose `.venv\Scripts\python.exe`. Ready-made run configurations are in `.run/`
(they show up in the run menu at the top right):

* **Make demo video** – builds `data/demo_approach.mp4` from the Ultralytics sample image (no camera needed),
* **Distance Calculator (demo video)** – runs on that video and saves the annotated result,
* **Distance Calculator (webcam)** – live from webcam 0,
* **Calibrate focal (webcam)** – focal length calibration.

The YOLO weights (`yolo11n.pt`, ~5 MB) are downloaded automatically on the first run.

## Usage

```powershell
python main.py                                   # webcam
python main.py --source data/my_video.mp4 --save-video
python main.py --source data/my_video.mp4 --classes person car
python main.py --source data/my_video.mp4 --select 3 7 --no-show
```

Controls: **left click** a box to select it (two targets), **right click** or **c** to clear,
**p** pause, **s** screenshot, **q / Esc** quit.

### Calibration

Without calibration, the focal length is estimated from a 65° horizontal field of view (typical webcam).
For real measurements, calibrate:

```powershell
# focal length: an object of known height at a known distance, click its top and bottom
python calibrate.py focal --source 0 --height 1.70 --distance 3.0

# reference plane: two points on the floor whose real distance is known
python calibrate.py plane --source data/my_video.mp4 --length 2.0

python calibrate.py show
python calibrate.py reset
```

## Tests

```powershell
python -m unittest discover tests
```

## Project structure

```
distance-calculator/
├── main.py                    # main application
├── calibrate.py               # calibration tool
├── distance_calculator/
│   ├── geometry.py            # pixel / pinhole / 3D distance maths
│   ├── detector.py            # YOLO + ByteTrack wrapper
│   ├── selection.py           # mouse selection of two targets
│   ├── approach.py            # track history, approach detection, session logs
│   ├── drawing.py             # overlays and path images
│   └── config.py              # calibration.json / object_sizes.json
├── config/                    # calibration.json, object_sizes.json
├── tools/make_demo_video.py   # synthetic test video
├── tests/                     # unit tests
├── data/                      # your videos (not committed)
└── logs/                      # run outputs (not committed)
```

## Limitations

* Distance to camera uses an *average* height per class; a child or a sitting person gives a larger distance.
  Partly hidden objects (cut by the frame edge) look smaller, so they seem further away.
* The plane scale is only valid on that plane and for a camera that looks roughly straight down at it.
* Track ids can switch when objects cross each other; the selection then has to be redone.

## Team

* Taha Onur Aydemir
* Oğuz Yavuz Birsen
* Taylan Taşkın

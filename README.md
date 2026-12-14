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

1. **Detection + tracking** – YOLO finds objects, ByteTrack (`config/tracker.yaml`) keeps a stable id per object.
   The model is **YOLOE**, an open-vocabulary YOLO, in one of two modes (toolbar "Objects", or `--vocab`):
   * **Object list** (default): about 135 whole everyday objects in `config/classes.txt` (pen, receipt, credit card,
     keys, glasses, phone ...). Add a line there to teach it a new object, no training needed. Body parts and
     clothes are deliberately left out. Objects are shown under a general name (receipt, envelope → paper;
     credit card, ticket → card; pencil, marker → pen), set in `config/label_map.json`.
   * **Any object**: the prompt-free model with about 4,600 names. It also names parts (mouth, hairstyle, neckline),
     so room / body-part / clothing tags are dropped and synonyms merged, see `config/label_map.json`. `yoloe-11m` is used on an NVIDIA GPU when it is fast (laptop GPUs slow down on
   battery), otherwise `yoloe-11s` on the CPU. Class-agnostic NMS gives one class per object. If the tracker loses an object
   and gives it a new id, it is linked back to its old row (same class, same place, within a few seconds).
   **Hands** are found with MediaPipe Hand Landmarker (COCO has no hand class); YOLO boxes that are only a hand
   (often reported as "donut", "sports ball" ...) are removed and the hand is listed as `hand`.
2. **Distance to camera** – pinhole model, `Z = f · S / s` (`f` focal length in px, `S` a known real size, `s` its size in px):
   * person with a visible face: face width (≈ 0.155 m, OpenCV YuNet face detector),
   * person cut by the frame or only upper body visible: shoulder width (≈ 0.45 m),
   * hand: hand length (≈ 0.19 m),
   * pen, phone, remote ... (`_length_classes`): their length, i.e. the longest side of the box,
   * other objects fully in the frame: typical height from `config/object_sizes.json`.
   Objects cut by the frame edge get no distance rather than a wrong one. The last 5 values are median-filtered.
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

## Dashboard

`dashboard.py` is a desktop dashboard (Qt / PySide6):

* **left** – the live camera view with boxes, trails and the distance between the two selected targets
  (click a box to select it, right click to clear), with cards for objects in view, objects passed,
  objects approaching now and the selected pair distance,
* **right** – a table of every object that passed the camera: id, class, status (approaching / in view / left),
  **seconds in view**, **minimum and maximum distance** to the camera and whether it approached,
* **below it** – the list of approach events.

Toolbar: choose the source (webcam 0/1 or a video file), Start / Stop, clear selection, snapshot, open the log folder.
The same logs as `main.py` are written when you press Stop or close the window.

```powershell
python dashboard.py               # then press Start
python dashboard.py --autostart   # opens the webcam immediately
python dashboard.py --source data/demo_approach.mp4
```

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

* **Dashboard (webcam)** – the desktop dashboard, starts the webcam at once,
* **Make demo video** – builds `data/demo_approach.mp4` from the Ultralytics sample image (no camera needed),
* **Distance Calculator (demo video)** – runs on that video and saves the annotated result,
* **Distance Calculator (webcam)** – live from webcam 0,
* **Calibrate focal (webcam)** – focal length calibration.

Every script restarts itself with `.venv` if PyCharm starts it with another Python, so the
run configurations work even when the project interpreter is not set. If the camera view stays grey
with a camera icon, the laptop's privacy shutter is closed or another app (Teams, Zoom) is using the camera.

The YOLO weights and the face / hand models (`models/`) are downloaded automatically on the first run.
For an NVIDIA GPU, install the CUDA build of PyTorch (see `requirements.txt`).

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
├── dashboard.py               # desktop dashboard (PySide6)
├── main.py                    # OpenCV window version
├── calibrate.py               # calibration tool
├── distance_calculator/
│   ├── pipeline.py            # per-frame processing shared by main.py and dashboard.py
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

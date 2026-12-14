<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=190&section=header&text=Distance%20Calculator&fontSize=46&fontColor=ffffff&fontAlignY=36&desc=Real-time%20object%20detection%2C%20tracking%20and%20distance%20measurement&descAlignY=58&descSize=16" width="100%" alt="Distance Calculator"/>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12"/>
  <img src="https://img.shields.io/badge/OpenCV-5.1-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/Ultralytics-YOLOE-111F68?style=for-the-badge&logo=ultralytics&logoColor=white" alt="Ultralytics YOLOE"/>
  <img src="https://img.shields.io/badge/MediaPipe-Hands-0097A7?style=for-the-badge&logo=google&logoColor=white" alt="MediaPipe"/>
  <img src="https://img.shields.io/badge/Qt-PySide6-41CD52?style=for-the-badge&logo=qt&logoColor=white" alt="PySide6"/>
</p>

<p><b>CS414 Computer Vision · Term Project 13 · Distance calculation</b></p>

<p>
  <a href="#-features">Features</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-getting-started">Getting started</a> ·
  <a href="#-usage">Usage</a> ·
  <a href="#-calibration">Calibration</a> ·
  <a href="#-output">Output</a> ·
  <a href="#-team">Team</a>
</p>

</div>

---

## 📌 Overview

**Distance Calculator** watches a webcam or a video, detects and tracks the objects in it, and measures

* the **distance of each object to the camera**,
* the **distance between two selected objects** (in pixels and in metres),
* **which objects approach the camera**, how close they get, how long they stay in view and the path they follow.

Everything is shown live in a desktop dashboard and saved to a log folder after each session.

| Project step | Implementation |
|---|---|
| **01** Clearly labelled pixel distance | Line between the two selected targets with a `Pixel Distance` label |
| **02** Preserve the selected targets | Selection is stored by **track id**, so it follows the objects while they move |
| **03** Calibrate physical distance separately | `calibrate.py` (focal length or reference plane) → `config/calibration.json` |
| **04** From pairwise distance to reference mapping | Pixels → metres with the plane scale, or a 3D pinhole estimate |
| **Extra** Approaching objects | Class, closest / farthest distance, time in view and full path of every object |

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

**🎯 Detection & tracking**
- Open-vocabulary **YOLOE**: objects are defined by name in `config/classes.txt`, no training needed
- About 135 everyday objects, shown under general names (receipt → *paper*, ticket → *card*)
- **MediaPipe** hand detection, **YuNet** face detection
- ByteTrack with re-linking: one row per object, even after short occlusions

</td>
<td width="50%" valign="top">

**📏 Measurement**
- Pinhole distance from face width, shoulder width, hand length or object size
- 3D distance between two selected objects
- Median-filtered values, no distance for objects cut by the frame edge
- Focal length and reference-plane calibration

</td>
</tr>
<tr>
<td valign="top">

**🖥️ Dashboard**
- Live camera view with boxes, trails and the selected pair
- Table of every object: status, seconds in view, min / max distance
- Approach events, snapshot, dark and light themes

</td>
<td valign="top">

**🗂️ Logging**
- `events.csv`, `tracks.csv`, `tracks.json` per session
- A path image for every object
- Optional annotated video

</td>
</tr>
</table>

## 🧠 How it works

```mermaid
flowchart LR
    A[Webcam / video] --> B[YOLOE detection]
    A --> C[MediaPipe hands]
    B --> D[ByteTrack + re-linking]
    C --> D
    D --> E[Distance estimation<br/>face · body · size]
    E --> F[Approach monitor]
    F --> G[Dashboard]
    F --> H[Session logs]
```

1. **Detection** – YOLOE detects the names in `config/classes.txt`. Synonyms are merged and non-objects
   (rooms, body parts, clothes, tiny pattern boxes) are dropped via `config/label_map.json`.
   Hands come from MediaPipe, so a hand is never reported as a random object.
2. **Tracking** – ByteTrack (`config/tracker.yaml`) keeps an id per object. A new id near a lost object of the same class
   is linked back to it, and a track that suddenly changes class is split into a new object.
3. **Distance to camera** – pinhole model `Z = f · S / s` (`f` focal length in px, `S` real size in m, `s` size in px):

   | Object | Reference size `S` |
   |---|---|
   | Person, face visible | face width ≈ 0.155 m (YuNet) |
   | Person, partly visible | shoulder width ≈ 0.45 m |
   | Hand | hand length ≈ 0.19 m |
   | Pen, phone, card … | longest side (`_length_classes`) |
   | Other objects | typical height from `config/object_sizes.json` |

4. **Distance between two targets** – on a calibrated plane `d = pixels / pixels_per_meter`; otherwise both centres are
   back-projected with their own depth (`X = (u − cx) · Z / f`) and the 3D Euclidean distance is used.
5. **Approach detection** – slope of the smoothed distance over the last 15 samples. An event needs a real drop
   (≥ 15 cm or 8 %), and the same object is not reported again within 5 s.

The model is picked automatically: `yoloe-11m` on an NVIDIA GPU when it is fast enough, otherwise `yoloe-11s` on the CPU
(laptop GPUs are often slower than the CPU on battery).

## 🚀 Getting started

```powershell
git clone https://github.com/tonuraydemir/distance-calculator.git
cd distance-calculator
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**PyCharm:** *File → Open* the folder, then *Settings → Project → Python Interpreter → Add → Existing* →
`.venv\Scripts\python.exe`. Ready-made run configurations are in `.run/`:

| Run configuration | What it does |
|---|---|
| **Dashboard (webcam)** | Desktop dashboard, starts the webcam at once |
| **Distance Calculator (webcam)** | OpenCV window version, live from webcam 0 |
| **Make demo video** | Builds `data/demo_approach.mp4`, no camera needed |
| **Distance Calculator (demo video)** | Runs on the demo video and saves the annotated result |
| **Calibrate focal (webcam)** | Focal length calibration |

> [!NOTE]
> Model weights and the face / hand models are downloaded into the project folder on the first run.
> Every script restarts itself with `.venv` if it is started with another Python.
> For an NVIDIA GPU, install the CUDA build of PyTorch (see `requirements.txt`).

## 🕹️ Usage

```powershell
python dashboard.py --autostart                    # dashboard with the webcam
python main.py                                     # OpenCV window, webcam
python main.py --source data/my_video.mp4 --save-video
python main.py --vocab anything                    # ~4,600 object names instead of the list
```

| Action | Dashboard | OpenCV window |
|---|---|---|
| Select a target (two at most) | left click a box | left click a box |
| Clear the selection | *Clear selection* / right click | right click or `c` |
| Snapshot | *Snapshot* | `s` |
| Pause / quit | *Stop* | `p` / `q`, `Esc` |

To teach it a new object, add its English name as a new line in `config/classes.txt`
(and, for distance, its typical size in `config/object_sizes.json`).

## 📐 Calibration

Without calibration the focal length is estimated from a 65° horizontal field of view. For real measurements:

```powershell
# focal length: an object of known height at a known distance, click its top and bottom
python calibrate.py focal --source 0 --height 1.70 --distance 3.0

# reference plane: two points on the floor whose real distance is known
python calibrate.py plane --source data/my_video.mp4 --length 2.0

python calibrate.py show
python calibrate.py reset
```

## 📂 Output

Every session writes `logs/<date_time>/` (never committed):

| File | Content |
|---|---|
| `events.csv` | a line each time an object starts approaching (time, class, id, distance) |
| `tracks.csv` | one line per object: seconds in view, closest / farthest distance, approached or not |
| `tracks.json` | the full path of every object (frame, time, x, y, distance) |
| `paths/<class>_<id>.png` | the path drawn on the frame (green start, red end, star at the closest point) |
| `annotated.mp4` | annotated video (with `--save-video`) |

## 🗺️ Project structure

```
distance-calculator/
├── dashboard.py              # desktop dashboard (PySide6)
├── main.py                   # OpenCV window version
├── calibrate.py              # calibration tool
├── distance_calculator/
│   ├── pipeline.py           # per-frame processing shared by main.py and dashboard.py
│   ├── detector.py           # YOLOE + ByteTrack, face detection, distance estimation
│   ├── hands.py              # MediaPipe hand detection
│   ├── approach.py           # track history, approach detection, session logs
│   ├── geometry.py           # pixel / pinhole / 3D distance maths
│   ├── selection.py          # mouse selection of two targets
│   ├── drawing.py            # overlays and path images
│   └── config.py             # configuration loading
├── config/                   # classes, label map, object sizes, tracker, calibration
├── tools/make_demo_video.py  # synthetic test video
└── tests/                    # unit tests: python -m unittest discover tests
```

## ⚠️ Limitations

- Distances use **average** sizes. Objects whose size varies a lot (paper, books, cards) give only a rough distance.
- Accuracy depends on calibration; without it the focal length is an estimate.
- The plane scale is valid only on that plane, for a camera looking roughly straight down.
- On a laptop CPU the dashboard runs at about 4 frames per second.

## 👥 Team

<table>
  <tr>
    <td align="center"><b>Taha Onur Aydemir</b></td>
    <td align="center"><b>Oğuz Yavuz Birsen</b></td>
    <td align="center"><b>Taylan Taşkın</b></td>
  </tr>
</table>

<div align="center">

<sub>CS414 Computer Vision · Term Project</sub>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,50:203a43,100:0f2027&height=90&section=footer" width="100%" alt=""/>

</div>

# Pickleball Analytics System

Real-time pickleball tracking system running on **NVIDIA Jetson** hardware. Combines TensorRT-accelerated ball detection, YOLO-based player pose and segmentation tracking, ArUco marker player identification, court homography calibration, and a unified live HUD — all in a single Python script.

---

## Features

- **Ball detection** via WASB detector (TensorRT) with heatmap overlay and per-frame confidence scoring
- **Player tracking** via YOLOv8 pose + segmentation models with precise foot and wrist edge-point extraction
- **ArUco marker anchoring** — players wear ArUco markers (IDs 0 and 1) for reliable identity assignment across occlusions, with a 3-second memory bank to bridge gaps
- **Court calibration** — click 4 court corners in the browser once per session; two homography matrices are computed from the same clicks (one for ball coordinates, one for player coordinates)
- **Ball zone classification** — every detection is tagged `in`, `net_zone` (within 60 cm beyond net), or `out`
- **Denoising pipeline** — optional pre-processing with four modes (fast Gaussian, bilateral, NLM, combined) for noisy camera feeds
- **Unified right-side HUD panel** — ball zone-map (top) and player minimap (bottom) rendered into ROI slices so nothing overflows the panel boundary
- **Deferred recording** — MP4 recording and CSV logging start only after calibration completes; no uncalibrated frames are ever written
- **MJPEG web stream** — live annotated feed served over Flask at port 5000, viewable in any browser on the same network

---

## Project Structure

```
project/
├── pickleball_merged.py        ← main unified script (this repo)
├── wasb_usb.py                 ← standalone ball-only detector for USB webcam
├── vision/
│   └── camera_capture.py       ← CSI/GStreamer camera abstraction (Jetson)
├── existing/
│   └── wasb_detector_v2.py     ← WASB TensorRT inference engine
├── yolov8n-pose.pt             ← YOLOv8 nano pose model weights
├── yolov8n-seg.pt              ← YOLOv8 nano segmentation model weights
├── recordings/                 ← MP4 output (auto-created)
└── coords/                     ← CSV and NPY coordinate output (auto-created)
```

---

## Requirements

### Hardware

- NVIDIA Jetson (Orin / AGX Xavier / NX) with JetPack 5.x or 6.x
- CSI camera (IMX219 / IMX477) **or** USB UVC webcam (use `wasb_usb.py`)
- ArUco markers printed and attached to each player (4×4 dictionary, IDs 0 and 1)

### Software

```
Python        ≥ 3.10
OpenCV        ≥ 4.8   (with GStreamer and ArUco support)
PyTorch       ≥ 2.0   (Jetson wheel from NVIDIA)
ultralytics   ≥ 8.0   (YOLOv8)
Flask         ≥ 3.0
NumPy         ≥ 1.24
```

Install Python dependencies:

```bash
pip install ultralytics flask numpy
# PyTorch: install the Jetson-specific wheel from https://developer.nvidia.com/embedded/pytorch
```

Download model weights:

```bash
# YOLOv8 nano models (auto-downloaded by ultralytics on first run, or manually):
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n-pose.pt
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n-seg.pt
```

---

## Quick Start

### 1. Run with live CSI camera

```bash
python pickleball_merged.py
```

### 2. Run with a video file (for testing)

```bash
python pickleball_merged.py path/to/match.mp4
```

### 3. Run with USB webcam instead of CSI

```bash
python wasb_usb.py --device 1
```

> Use `v4l2-ctl --list-devices` or `ls /dev/video*` to find your webcam's device index.

---

## Calibration Workflow

Calibration runs **automatically on every startup** — no saved state carries over between sessions.

1. Start the script
2. Open `http://<jetson-ip>:5000` in any browser on your network
3. Click the **4 court corners** on the live video in this exact order:

```
  4 ─────────── 3      ← net line
  │             │
  │   COURT     │
  │             │
  1 ─────────── 2      ← baseline  (origin)
```

| Click | Corner | Description |
|-------|--------|-------------|
| 1 | Bottom-Left | Baseline, left sideline |
| 2 | Bottom-Right | Baseline, right sideline |
| 3 | Top-Right | Net, right sideline |
| 4 | Top-Left | Net, left sideline |

Once all 4 points are clicked, the court overlay turns green, tracking activates, and **recording begins immediately**.

To redo calibration without restarting, click the **Reset** button in the browser.

### Skip the UI with `--calib`

If you already know your corner pixel coordinates (saved from a previous run in `calib_points.txt`):

```bash
python pickleball_merged.py --calib "320,540 960,540 920,310 360,310"
```

---

## CLI Reference

```
python pickleball_merged.py [video_path] [options]
```

| Argument | Default | Description |
|----------|---------|-------------|
| `video_path` | *(none)* | Path to an MP4 file; omit for live camera |
| `--source` | `0` | Camera sensor ID (CSI) or device index |
| `--width` | `1280` | Capture width in pixels |
| `--height` | `720` | Capture height in pixels |
| `--fps` | `30.0` | Target capture frame rate |
| `--port` | `5000` | Flask web server port |
| `--quality` | `80` | MJPEG stream JPEG quality (1–100) |
| `--pose-model` | `yolov8n-pose.pt` | Path to YOLOv8 pose model |
| `--seg-model` | `yolov8n-seg.pt` | Path to YOLOv8 segmentation model |
| `--calib` | *(none)* | Pre-set corner clicks, skips calibration UI |
| `--no-restart-argus` | off | Skip nvargus-daemon restart on startup |
| `--coord-dir` | `coords` | Directory for coordinate output files |
| `--coord-format` | `csv` | Output format: `csv` or `binary` (`.npy`) |
| `--save-video` | *(auto)* | Override MP4 output path |
| `--save-json` | *(none)* | Also export full frame log as JSON |
| `--denoise` | off | Enable denoising pipeline |
| `--denoise-mode` | `fast` | Denoising algorithm: `fast`, `bilateral`, `nlm`, `combined` |
| `--denoise-strength` | `7` | Kernel size / strength: `3`, `5`, `7`, `9`, `11` |
| `--no-calib-denoise` | off | Skip denoising during calibration phase only |

### Denoising mode guide

| Mode | Speed | Quality | Best for |
|------|-------|---------|----------|
| `fast` | ★★★★★ | ★★★ | Most cameras, default |
| `bilateral` | ★★★★ | ★★★★ | Edge-preserving smoothing |
| `nlm` | ★★ | ★★★★★ | Very noisy feeds, offline video |
| `combined` | ★ | ★★★★★ | Maximum quality, slow |

---

## Output Files

All output files share a single `YYYYMMDD_HHMMSS` timestamp, making it easy to match them to each other.

```
recordings/
└── session_20260618_145706.mp4        ← annotated video recording

coords/
├── ball_20260618_145706.csv           ← ball detections
├── player_0_20260618_145706.csv       ← P0 foot positions
└── player_1_20260618_145706.csv       ← P1 foot positions
    (+ .npy versions if --coord-format binary)
```

### Ball CSV schema (`ball_*.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `timestamp_s` | float | Seconds since recording started |
| `frame` | int | Frame index |
| `pixel_x` | int | Ball pixel X coordinate |
| `pixel_y` | int | Ball pixel Y coordinate |
| `court_x_m` | float | Ball court X in metres (0 = left sideline) |
| `court_y_m` | float | Ball court Y in metres (0 = baseline) |
| `score` | float | Detector confidence (heatmap peak) |
| `zone` | string | `in`, `net_zone`, or `out` |

### Player CSV schema (`player_<id>_*.csv`)

One row per frame per player. Each row combines both feet.

| Column | Type | Description |
|--------|------|-------------|
| `frame` | int | Frame index |
| `left_court_x_m` | float | Left foot court X in metres |
| `left_court_y_m` | float | Left foot court Y in metres |
| `right_court_x_m` | float | Right foot court X in metres |
| `right_court_y_m` | float | Right foot court Y in metres |

Empty cells mean that foot was not detected in that frame.

---

## Court Coordinate System

```
  (0, 6.71) ──────────── (6.10, 6.71)   ← net
      │                        │
      │       COURT             │
      │    (your half)          │
      │                        │
  (0, 0.00) ──────────── (6.10, 0.00)   ← baseline  ← origin (0,0)
      ↑                        ↑
   left sideline           right sideline
```

- **X axis** — across the baseline, left to right: 0 → 6.10 m
- **Y axis** — from baseline toward the net: 0 → 6.71 m
- **Net** is at Y = 6.71 m
- **Net zone** — 6.71 m < Y ≤ 7.31 m (60 cm buffer beyond the net)
- **Out** — Y > 7.31 m (ball fully on opponent's side)

> The player tracker uses a transposed convention internally (X = 6.71 m length axis, Y = 6.10 m width axis) inherited from the YOLO tracking module. Both homographies are computed from the same 4 corner clicks and stored separately.

---

## Web Interface

Once running, open a browser to:

| URL | Description |
|-----|-------------|
| `http://<ip>:5000/` | Calibration UI + live stream |
| `http://<ip>:5000/video_feed` | Raw MJPEG stream (embeddable) |
| `http://<ip>:5000/stats` | JSON status: FPS, frame count, active players |
| `http://<ip>:5000/reset` | POST — reset calibration |

---

## HUD Legend

The live video feed shows:

**Left side (top-left overlay)**
- `FPS` — smoothed inference frame rate
- `HeatMax` — peak value across all WASB heatmap channels
- `Detections` — cumulative ball detection count
- `BALL DETECTED / NO BALL` — per-frame detection status
- Ball position label — pixel coords + court metres + zone tag

**Bottom-left**
- Colour legend for foot and wrist dots

**Right-side panel**

```
┌─────────────────────┐
│   Ball Tracker      │  ← top-down court view
│   net_zone  (cyan)  │    baseline at bottom
│   in        (green) │    net line in blue
│   out       (orange)│    kitchen line shown
├─────────────────────┤
│   Players           │  ← normalised court view
│   NET at top        │    left foot  (blue dot)
│   baseline at bottom│    right foot (red dot)
└─────────────────────┘
```

**Bottom status bar** — frame count, FPS, active player IDs, timestamp, URL

---

## ArUco Marker Setup

Players must wear printed ArUco markers visible to the camera.

- Dictionary: **DICT_4X4_50**
- Player 0 (`P0·Right`): marker **ID 0**
- Player 1 (`P1·Left`): marker **ID 1**

Generate and print markers:

```python
import cv2.aruco as aruco
import cv2

dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
for marker_id in [0, 1]:
    img = aruco.generateImageMarker(dictionary, marker_id, 200)
    cv2.imwrite(f"aruco_marker_{marker_id}.png", img)
```

Recommended: print at ~10×10 cm, laminate, and attach to the back of a cap or vest. The system uses an IoU-based bridge tracker with 3-second memory to maintain identity during brief occlusions.

---

## Performance Notes

Tested on **Jetson Orin NX** (8 GB):

| Component | Typical latency |
|-----------|----------------|
| WASB ball inference (TensorRT) | ~8 ms |
| YOLOv8n pose (GPU, half precision) | ~12 ms |
| YOLOv8n segmentation (every 3rd frame) | ~18 ms |
| Full pipeline end-to-end | ~25–35 ms (~30 FPS) |

Tips for maintaining throughput:
- Use `yolov8n` (nano) models, not medium/large
- Keep segmentation cadence at `SEG_EVERY = 3` (runs every 3rd frame)
- Avoid `--denoise-mode nlm` or `combined` at full resolution live — use for offline video only
- Set `--quality 70` for the MJPEG stream if network bandwidth is limited

---

## Troubleshooting

**Camera shows green frames on startup**
The Jetson CSI camera occasionally produces green frames during warm-up. The script detects and skips these automatically. If it persists, try adding a longer sleep before the calibration loop or run without `--no-restart-argus`.

**`nvargus-daemon` restart fails with password prompt**
The script checks for passwordless sudo before attempting a daemon restart. Either configure `/etc/sudoers` to allow `systemctl restart nvargus-daemon` without a password, or pass `--no-restart-argus` to skip it entirely.

**Ball coordinates look wrong after calibration**
The most common cause is imprecise corner clicks — a few pixels off at the corner during calibration maps to centimetres of error further into the court. Re-run and zoom the browser window before clicking. After calibration, verify by checking that a known point (e.g. court centre) maps to approximately `(3.05 m, 3.36 m)`.

**`coords/` files are empty or have only a few rows**
Ball CSV rows are only written on positive detections. Player rows are written only when a player is both detected by YOLO and matched to an ArUco ID. Check that markers are visible and well-lit.

**YOLO models not found**
Place `yolov8n-pose.pt` and `yolov8n-seg.pt` in the same directory as the script, or pass explicit paths with `--pose-model` and `--seg-model`.

---

## Analysing Output Data

Quick example — load and filter ball detections by zone:

```python
import pandas as pd

df = pd.read_csv("coords/ball_20260618_145706.csv")

# Only in-court detections
in_court = df[df["zone"] == "in"]

# Net-crossing events
net_events = df[df["zone"] == "net_zone"]

# Plot ball trajectory
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
colors = {"in": "green", "net_zone": "cyan", "out": "orange"}
for zone, group in in_court.groupby("zone"):
    ax.scatter(group["court_x_m"], group["court_y_m"],
               c=colors[zone], label=zone, s=4)
ax.set_xlabel("Court X (m)")
ax.set_ylabel("Court Y (m)")
ax.set_title("Ball positions — in-court only")
ax.legend()
plt.show()
```

Load player foot positions:

```python
p0 = pd.read_csv("coords/player_0_20260618_145706.csv")

# Left foot trajectory
left_foot = p0[["frame", "left_court_x_m", "left_court_y_m"]].dropna()
```

---

## License

MIT License — see `LICENSE` for details.

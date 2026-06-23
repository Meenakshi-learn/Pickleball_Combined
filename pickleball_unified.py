"""
pickleball_unified.py
=====================
Single-script integration of:
  • WASB ball detector  (TensorRT inference, heatmap overlay, zone tagging)
  • YOLO pose + seg player tracker  (P0/P1, ArUco anchoring, foot/wrist dots)
  • Court calibration  (4-corner homography, fresh every run)
  • Unified HUD        (ball zone-map + player minimap, both inside one panel)
  • Deferred recording  (MP4 starts only after calibration overlay appears)

Output files (all timestamped, all share the same stamp)
---------------------------------------------------------
  recordings/session_YYYYMMDD_HHMMSS.mp4
  coords/ball_YYYYMMDD_HHMMSS.csv          timestamp_s, frame, px, py,
                                            court_x_m, court_y_m, score, zone
  coords/player_0_YYYYMMDD_HHMMSS.csv      frame, foot, pixel_x, pixel_y,
  coords/player_1_YYYYMMDD_HHMMSS.csv        court_x_m, court_y_m, norm_x, norm_y
  coords/player_0_YYYYMMDD_HHMMSS.npy      same data as binary structured array
  coords/player_1_YYYYMMDD_HHMMSS.npy

Routes
------
  /             live MJPEG stream (redirects to /calibrate until done)
  /calibrate    click 4 court corners; recording + tracking start on completion
  /video_feed   raw MJPEG endpoint

CLI
---
  python pickleball_unified.py [--source 0] [--width 1280] [--height 720]
                               [--fps 30] [--port 5000]
                               [--pose-model yolov8n-pose.pt]
                               [--seg-model  yolov8n-seg.pt]
                               [--calib "x1,y1 x2,y2 x3,y3 x4,y4"]
                               [--no-restart-argus]
                               [--coord-dir coords]
                               [--denoise]
                               [--denoise-mode fast|bilateral|nlm|combined]
                               [--denoise-strength 3|5|7|9|11]
                               [--no-calib-denoise]
                               [video_path]   (optional: process a .mp4 file instead of camera)

  Examples
  --------
    # Live camera with denoising
    python pickleball_unified.py --denoise --denoise-mode bilateral

    # Process an MP4 file (no live camera needed)
    python pickleball_unified.py match.mp4

    # MP4 + heavy denoising (good for noisy/purple camera output)
    python pickleball_unified.py match.mp4 --denoise --denoise-mode combined --denoise-strength 9

Court coordinate system
-----------------------
  Origin (0,0) = Bottom-Left corner (baseline, left sideline)
  X → right across the baseline  (0 … 6.10 m)
  Y ↑ toward the net             (0 … 6.71 m)

  Zone classification (ball Y):
    in        0.0 ≤ y ≤ 6.71
    net_zone  6.71 < y ≤ 7.31   (60 cm buffer beyond net)
    out       y  > 7.31
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import cv2.aruco as aruco
import numpy as np
import torch
from flask import Flask, Response, request
from ultralytics import YOLO

warnings.filterwarnings("ignore")

from vision.camera_capture import CameraCapture
from existing.wasb_detector_v2 import WASBDetector


# ============================================================================
# CLI
# ============================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pickleball Unified Tracker")
    p.add_argument("video_path",         nargs="?",  default=None)
    p.add_argument("--source",           default="0")
    p.add_argument("--port",             type=int,   default=5000)
    p.add_argument("--host",             default="0.0.0.0")
    p.add_argument("--width",            type=int,   default=1280)
    p.add_argument("--height",           type=int,   default=720)
    p.add_argument("--fps",              type=float, default=30.0)
    p.add_argument("--quality",          type=int,   default=75)
    p.add_argument("--pose-model",       default="yolov8n-pose.pt")
    p.add_argument("--seg-model",        default="yolov8n-seg.pt")
    p.add_argument("--calib",            default=None,
                   help='"x1,y1 x2,y2 x3,y3 x4,y4" BL BR TR TL')
    p.add_argument("--no-restart-argus", action="store_true")
    p.add_argument("--coord-dir",        default="coords")
    # ── Denoising / frame-quality options ─────────────────────────────────────
    p.add_argument("--denoise",          action="store_true",
                   help="Enable denoising pipeline for noisy camera input")
    p.add_argument("--denoise-strength", type=int, default=7,
                   choices=[3, 5, 7, 9, 11],
                   help="FastNlMeans filter strength h (odd kernel size, default 7)")
    p.add_argument("--denoise-mode",     default="fast",
                   choices=["fast", "nlm", "bilateral", "combined"],
                   help="fast=GaussianBlur+sharpen, nlm=FastNlMeans (slow), "
                        "bilateral=edge-preserving, combined=bilateral+sharpen")
    p.add_argument("--no-calib-denoise", action="store_true",
                   help="Skip denoising during calibration phase (faster)")
    return p.parse_args()

ARGS = _parse_args()

try:
    CAM_SOURCE = int(ARGS.source)
except ValueError:
    CAM_SOURCE = ARGS.source


# ============================================================================
# Court constants
# ============================================================================

COURT_W_M  = 6.10   # baseline width  (left → right)
COURT_H_M  = 6.71   # depth           (baseline → net)
NET_BUFFER = 0.60   # extra zone beyond net before "out"

# Destination corners for homography (BL BR TR TL, same order as UI)
COURT_PTS_M = np.array([
    [0.00,      0.00],   # BL  origin
    [COURT_W_M, 0.00],   # BR
    [COURT_W_M, COURT_H_M],  # TR (net right)
    [0.00,      COURT_H_M],  # TL (net left)
], dtype=np.float32)

HOMOGRAPHY_FILE = Path("court_homography.npy")

# Zone colours  BGR
ZONE_COLORS = {
    "in":       (0, 210,   0),
    "net_zone": (0, 210, 210),
    "out":      (0, 120, 255),
}
ZONE_DOT_COLORS = {
    "in":       (0,   0, 180),
    "net_zone": (0, 160, 180),
    "out":      (0,  60, 200),
}

# Player colours  BGR
P_COLORS = {0: (0, 220, 255), 1: (255, 180, 0)}
P_LABELS = {0: "P0·Right",    1: "P1·Left"}
P_SHORT  = {0: "P0",          1: "P1"}

# Foot / wrist dot colours
CF   = (60,  80, 255)   # left  foot
CR   = (255, 80,  60)   # right foot
CW_L = (0,  230, 120)   # left  wrist
CW_R = (0,  220, 255)   # right wrist


# ============================================================================
# Inference constants
# ============================================================================

INF_W, INF_H     = 640, 360
SEG_EVERY        = 3
CONF_POSE        = 0.35
CONF_SEG         = 0.25
CONF_KP          = 0.20
L_WRIST, R_WRIST = 9,  10
L_ANKLE, R_ANKLE = 15, 16
DOT_R            = 5
FOOT_ROI         = (0.06, 0.08, 0.01)
WRIST_ROI        = 0.03
PLAYER_MARGIN_M  = 0.5
EMA_ALPHA        = 0.4
TRAIL_SEC        = 2.0
ARUCO_MEM_SEC    = 3.0
ARUCO_MATCH_DIST = 150
MY_IDS           = {0, 1}


# ============================================================================
# HUD layout  (all in pixels, relative to frame)
# ============================================================================

# Right-side panel: sits top-right, contains both maps stacked vertically
PANEL_W   = 240   # total panel width
PANEL_PAD = 12    # margin from right / top edge of frame

# Ball zone-map occupies the top half of the panel
BMAP_H    = 200   # height of ball map section

# Player minimap occupies the bottom portion
PMAP_H    = 130   # height of player minimap

PANEL_H   = BMAP_H + PMAP_H + 6   # 6 px divider gap


# ============================================================================
# Shared state
# ============================================================================

_jpeg_cv  = threading.Condition()
_jpeg_seq = 0
_latest_jpeg: bytes | None = None

_display_lock    = threading.Lock()
_latest_display: np.ndarray | None = None

_infer_lock = threading.Lock()

# Recording (initialised after calibration)
_writer:     cv2.VideoWriter | None = None
_csv_ball_f  = None
_csv_ball_w: csv.DictWriter | None  = None
_rec_stop:   threading.Event | None = None
_session_stamp: str = ""

# Ball trail
_ball_trail: deque[tuple[float, float, str]] = deque(maxlen=50)
_detect_count = 0

# Calibration
_calib_lock    = threading.Lock()
_clicked_pts:  list[list[int]] = []
_H:    np.ndarray | None = None
_H_inv: np.ndarray | None = None
_calib_done = threading.Event()

# Player trajectories  {player_id: {"left": [(fi, nx, ny)], "right": [...]}}
_traj_lock   = threading.Lock()
_trajectories: dict[int, dict[str, list]] = {}


# ============================================================================
# Homography helpers
# ============================================================================

def _reset_calibration() -> None:
    global _H, _H_inv
    if HOMOGRAPHY_FILE.exists():
        HOMOGRAPHY_FILE.unlink()
        print(f"🗑️  Deleted {HOMOGRAPHY_FILE}")
    with _calib_lock:
        _H = _H_inv = None
        _clicked_pts.clear()
    _calib_done.clear()


def _save_homography(image_pts: list[list[int]]) -> None:
    global _H, _H_inv
    src = np.array(image_pts, dtype=np.float32)
    H, _ = cv2.findHomography(src, COURT_PTS_M)
    np.save(str(HOMOGRAPHY_FILE), H)
    with _calib_lock:
        _H     = H
        _H_inv = np.linalg.inv(H)
    print(f"✅  Homography saved → {HOMOGRAPHY_FILE}")


def _px_to_court(px: float, py: float) -> tuple[float, float] | None:
    with _calib_lock:
        H = _H
    if H is None:
        return None
    out = cv2.perspectiveTransform(
        np.array([[[px, py]]], dtype=np.float32), H)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def _classify_zone(cy: float) -> str:
    if cy > COURT_H_M + NET_BUFFER:
        return "out"
    if cy > COURT_H_M:
        return "net_zone"
    return "in"


def _px_to_norm(px: float, py: float) -> tuple[float, float] | None:
    m = _px_to_court(px, py)
    if m is None:
        return None
    return m[0] / COURT_W_M, m[1] / COURT_H_M


def _on_court(px: float, py: float, court_poly, margin: float) -> bool:
    if court_poly is None:
        return True
    return cv2.pointPolygonTest(court_poly, (float(px), float(py)), True) >= -margin


# ============================================================================
# Recording helpers  (deferred — starts after calibration)
# ============================================================================

def _start_recording(W: int, H: int, fps: float) -> None:
    global _writer, _csv_ball_f, _csv_ball_w, _rec_stop, _session_stamp

    _session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("recordings", exist_ok=True)
    os.makedirs(ARGS.coord_dir, exist_ok=True)

    mp4_path = f"recordings/session_{_session_stamp}.mp4"
    _writer  = cv2.VideoWriter(
        mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    print(f"🎥  Recording → {mp4_path}")

    ball_csv = os.path.join(ARGS.coord_dir, f"ball_{_session_stamp}.csv")
    _csv_ball_f = open(ball_csv, "w", newline="")
    _csv_ball_w = csv.DictWriter(
        _csv_ball_f,
        fieldnames=["timestamp_s", "frame", "pixel_x", "pixel_y",
                    "court_x_m", "court_y_m", "score", "zone"])
    _csv_ball_w.writeheader()
    print(f"📄  Ball coords → {ball_csv}")

    _rec_stop = threading.Event()


def _recorder_worker(fps: float) -> None:
    interval = 1.0 / fps
    next_t   = time.monotonic()
    while _rec_stop and not _rec_stop.is_set():
        with _display_lock:
            frame = _latest_display
        if frame is not None and _writer is not None:
            _writer.write(frame)
        next_t += interval
        sleep = next_t - time.monotonic()
        if sleep > 0:
            time.sleep(sleep)
        else:
            next_t = time.monotonic()


def _log_ball(ts: float, fi: int,
              result: tuple[float, float, float] | None) -> None:
    if _csv_ball_w is None or result is None:
        return
    px, py, score = result
    cm   = _px_to_court(px, py)
    zone = _classify_zone(cm[1]) if cm else ""
    _csv_ball_w.writerow({
        "timestamp_s": f"{ts:.4f}",
        "frame":        fi,
        "pixel_x":      int(px),
        "pixel_y":      int(py),
        "court_x_m":    f"{cm[0]:.4f}" if cm else "",
        "court_y_m":    f"{cm[1]:.4f}" if cm else "",
        "score":        f"{score:.4f}",
        "zone":         zone,
    })
    _csv_ball_f.flush()


# ============================================================================
# Player coordinate logger
# ============================================================================

class _PlayerLogger:
    _FIELDS = ["frame", "foot", "pixel_x", "pixel_y",
               "court_x_m", "court_y_m", "norm_x", "norm_y"]

    def __init__(self, stamp: str):
        self._d      = ARGS.coord_dir
        self._stamp  = stamp
        self._csv:   dict[int, tuple] = {}   # pid → (fh, writer)
        self._buf:   dict[int, list]  = {}   # pid → rows  (for npy)

    def log(self, pid: int, fi: int, foot: str,
            px: int, py: int, cx: float, cy: float,
            nx: float, ny: float) -> None:
        row = (fi, foot, px, py, round(cx, 4), round(cy, 4),
               round(nx, 4), round(ny, 4))
        if pid not in self._csv:
            path = os.path.join(self._d, f"player_{pid}_{self._stamp}.csv")
            fh = open(path, "w", newline="")
            w  = csv.writer(fh)
            w.writerow(self._FIELDS)
            self._csv[pid] = (fh, w)
            self._buf[pid] = []
            print(f"📄  Player {pid} coords → {path}")
        self._csv[pid][1].writerow(row)
        self._buf[pid].append(row)

    def close(self) -> None:
        for pid, (fh, _) in self._csv.items():
            fh.close()
        for pid, rows in self._buf.items():
            if not rows:
                continue
            path = os.path.join(self._d, f"player_{pid}_{self._stamp}.npy")
            arr  = np.array(rows, dtype=[
                ("frame",     np.int32),  ("foot",      object),
                ("pixel_x",   np.int32),  ("pixel_y",   np.int32),
                ("court_x_m", np.float32), ("court_y_m", np.float32),
                ("norm_x",    np.float32), ("norm_y",    np.float32),
            ])
            np.save(path, arr)
            print(f"💾  Player {pid} binary  → {path}  ({len(rows)} rows)")


# ============================================================================
# MJPEG helpers
# ============================================================================

def _publish(frame: np.ndarray) -> None:
    global _latest_jpeg, _jpeg_seq
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, ARGS.quality])
    if not ok:
        return
    with _jpeg_cv:
        _latest_jpeg = buf.tobytes()
        _jpeg_seq   += 1
        _jpeg_cv.notify_all()


def _generate():
    last = -1
    while True:
        with _jpeg_cv:
            _jpeg_cv.wait_for(lambda: _jpeg_seq != last, timeout=1.0)
            if _latest_jpeg is None:
                continue
            last = _jpeg_seq
            data = _latest_jpeg
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"


# ============================================================================
# Flask
# ============================================================================

app = Flask(__name__)

_CALIB_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Calibrate Court</title>
<style>
  body{background:#1a1a2e;color:#eee;font-family:Arial,sans-serif;padding:20px}
  h2{color:#4af}
  #video{cursor:crosshair;border:2px solid #4af;border-radius:8px;display:block}
  .info{background:#0d1a2e;padding:14px;border-radius:8px;margin-bottom:14px;
        border:1px solid #1e3a5f}
  .pts{color:#4f4} ol{margin:6px 0 10px 18px;padding:0}
  button{background:#c33;color:#fff;border:none;padding:9px 18px;
         border-radius:5px;cursor:pointer;margin:4px}
  button:hover{background:#e44}
  #status{margin-top:10px;padding:9px;border-radius:5px}
  .pending{background:#333} .success{background:#0a3} .live{background:#046}
</style></head><body>
<h2>⬡ Court Calibration</h2>
<div class="info">
  <p><b>Click the 4 court corners in order:</b></p>
  <ol class="pts">
    <li>Bottom-Left  (baseline · left sideline)</li>
    <li>Bottom-Right (baseline · right sideline)</li>
    <li>Top-Right    (net · right sideline)</li>
    <li>Top-Left     (net · left sideline)</li>
  </ol>
  Points clicked: <span id="cnt">0</span>/4<br><br>
  <button onclick="reset()">Reset points</button>
</div>
<img id="video" src="/video_feed" width="1280">
<div id="status" class="pending">Waiting for calibration points…</div>
<script>
  const img=document.getElementById("video"),
        cnt=document.getElementById("cnt"),
        st =document.getElementById("status");
  let n=0, done=false;
  img.onclick=e=>{
    if(n>=4||done) return;
    const r=img.getBoundingClientRect();
    fetch("/calib_click",{method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        x:Math.round((e.clientX-r.left)*(1280/r.width)),
        y:Math.round((e.clientY-r.top) *(720 /r.height))
      })
    }).then(r=>r.json()).then(d=>{
      cnt.textContent=n=d.count;
      if(d.calibrated){
        done=true;
        st.textContent="✓ Calibrated — tracking + recording started!";
        st.className="success";
        setTimeout(()=>{
          st.textContent="⬡ Live — stream continues below.";
          st.className="live";
        },2000);
      }
    });
  };
  function reset(){
    fetch("/calib_reset",{method:"POST"}).then(()=>{
      n=0; done=false;
      cnt.textContent="0";
      st.textContent="Waiting for calibration points…";
      st.className="pending";
    });
  }
</script></body></html>"""


@app.route("/")
def index():
    if not _calib_done.is_set():
        return """<html><head><title>WASB</title>
<meta http-equiv="refresh" content="2;url=/calibrate">
<style>body{background:#111;color:#eee;font-family:sans-serif;display:flex;
  align-items:center;justify-content:center;height:100vh;margin:0}
  .b{text-align:center;padding:40px;border:1px solid #333;border-radius:12px}
  h2{color:#f90} a{display:inline-block;padding:10px 24px;background:#1a5a9a;
  color:#fff;border-radius:6px;text-decoration:none}
</style></head><body><div class="b">
<h2>⚠️ Calibration required</h2><p style="color:#aaa">Redirecting…</p>
<a href="/calibrate">Calibrate now →</a></div></body></html>"""
    return """<html><head><title>Pickleball Live</title>
<style>body{background:#111;color:#eee;font-family:sans-serif;padding:16px}
h2{color:#4af} .s{padding:6px 12px;border-radius:4px;background:#1a4a1a;
  display:inline-block;margin-bottom:12px}
.leg{display:flex;gap:14px;font-size:13px;margin:8px 0 14px}
.d{width:11px;height:11px;border-radius:50%;display:inline-block;margin-right:4px}
</style></head><body>
<h2>Pickleball · Unified Live</h2>
<p class="s">✅ Calibrated · Recording · Tracking</p>
<div class="leg">
  <span><span class="d" style="background:#00d200"></span>Ball in</span>
  <span><span class="d" style="background:#00d2d2"></span>Net zone</span>
  <span><span class="d" style="background:#0078ff"></span>Out</span>
  <span style="color:#888">|</span>
  <span><span class="d" style="background:#3c50ff"></span>L foot</span>
  <span><span class="d" style="background:#ff503c"></span>R foot</span>
</div>
<img src="/video_feed" width="1280" style="border:1px solid #333;border-radius:4px">
</body></html>"""


@app.route("/calibrate")
def calibrate():
    return _CALIB_HTML


@app.route("/calib_click", methods=["POST"])
def calib_click():
    d = request.get_json()
    x, y = int(d["x"]), int(d["y"])
    with _calib_lock:
        _clicked_pts.append([x, y])
        count = len(_clicked_pts)
        pts   = list(_clicked_pts)
    print(f"  Click {count}: ({x}, {y})")
    calibrated = False
    if count == 4:
        _save_homography(pts)
        _calib_done.set()
        calibrated = True
    return {"ok": True, "count": count, "calibrated": calibrated}


@app.route("/calib_reset", methods=["POST"])
def calib_reset():
    with _calib_lock:
        _clicked_pts.clear()
    _calib_done.clear()
    global _H, _H_inv
    with _calib_lock:
        _H = _H_inv = None
    print("  Calibration reset")
    return {"ok": True}


@app.route("/video_feed")
def video_feed():
    return Response(_generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ============================================================================
# ArUco
# ============================================================================

_ARUCO_DICT   = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
_ARUCO_PARAMS = (aruco.DetectorParameters()
                 if hasattr(aruco, "DetectorParameters")
                 else aruco.DetectorParameters_create())
_ARUCO_PARAMS.adaptiveThreshConstant = 10
_ARUCO_PARAMS.minMarkerPerimeterRate = 0.03
_ARUCO_PARAMS.errorCorrectionRate    = 0.6
_aruco_detector = (aruco.ArucoDetector(_ARUCO_DICT, _ARUCO_PARAMS)
                   if hasattr(aruco, "ArucoDetector") else None)


def _detect_aruco(frame: np.ndarray) -> dict[int, tuple[int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if _aruco_detector:
        corners, ids, _ = _aruco_detector.detectMarkers(gray)
    else:
        corners, ids, _ = aruco.detectMarkers(
            gray, _ARUCO_DICT, parameters=_ARUCO_PARAMS)
    result: dict[int, tuple[int, int]] = {}
    if ids is None:
        return result
    for corner, mid in zip(corners, ids.flatten()):
        mid = int(mid)
        if mid not in MY_IDS:
            continue
        result[mid] = (int(corner[0][:, 0].mean()),
                       int(corner[0][:, 1].mean()))
    return result


class _ArucoBank:
    def __init__(self, mem_sec: float, fps: float):
        self._frames = int(mem_sec * fps)
        self._bank:  dict[int, dict] = {}

    def update(self, hits: dict, fi: int) -> None:
        for m in self._bank:
            self._bank[m]["live"] = False
        for mid, (cx, cy) in hits.items():
            self._bank[mid] = {"cx": cx, "cy": cy, "frame": fi, "live": True}

    def active(self, fi: int) -> dict:
        return {m: r for m, r in self._bank.items()
                if fi - r["frame"] <= self._frames}

    def is_live(self, mid: int) -> bool:
        return self._bank.get(mid, {}).get("live", False)


class _AnchoredTracker:
    def __init__(self, iou_t: float = 0.35, max_gap_s: float = 2.0,
                 fps: float = 30.0):
        self._iou_t   = iou_t
        self._max_gap = int(max_gap_s * fps)
        self._tracks: dict[int, dict] = {}

    def anchor(self, aid: int, bbox, fi: int) -> None:
        self._tracks[aid] = {"bbox": bbox, "last": fi}

    def query(self, bbox, fi: int, exclude: set) -> int:
        self._tracks = {a: t for a, t in self._tracks.items()
                        if fi - t["last"] <= self._max_gap}
        best_sc, best_id = -1, -1
        for aid, t in self._tracks.items():
            if aid in exclude:
                continue
            iou = _bbox_iou(bbox, t["bbox"])
            cdn = _bbox_cdn(bbox, t["bbox"])
            sc  = iou if iou >= self._iou_t else (0.4 - cdn if cdn < 0.30 else -1)
            if sc > best_sc:
                best_sc, best_id = sc, aid
        return best_id


class _EMA:
    def __init__(self, a: float = EMA_ALPHA):
        self._a = a
        self._s: dict = {}

    def __call__(self, k, x: float, y: float) -> tuple[float, float]:
        if k not in self._s:
            self._s[k] = (x, y)
        else:
            px, py     = self._s[k]
            self._s[k] = (self._a * x + (1 - self._a) * px,
                          self._a * y + (1 - self._a) * py)
        return self._s[k]


def _bbox_iou(b1, b2) -> float:
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if not inter:
        return 0.0
    return inter / (max(1, (b1[2]-b1[0])*(b1[3]-b1[1])) +
                    max(1, (b2[2]-b2[0])*(b2[3]-b2[1])) - inter)


def _bbox_cdn(b1, b2) -> float:
    c1 = ((b1[0]+b1[2])/2, (b1[1]+b1[3])/2)
    c2 = ((b2[0]+b2[2])/2, (b2[1]+b2[3])/2)
    diag = max(1.0, ((b1[2]-b1[0])**2 + (b1[3]-b1[1])**2)**0.5)
    return ((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)**0.5 / diag


# ============================================================================
# Camera helpers  (Jetson / fallback)
# ============================================================================

def _restart_argus() -> bool:
    """Attempt a passwordless nvargus-daemon restart. Returns True if it worked."""
    # Check first if we can sudo without a password (NOPASSWD configured)
    probe = subprocess.run(
        ["sudo", "-n", "systemctl", "is-active", "nvargus-daemon"],
        capture_output=True, timeout=4)
    if probe.returncode != 0 and b"password" in probe.stderr.lower():
        print("  [argus] sudo requires a password — skipping daemon restart.")
        print("  [argus] To enable auto-restart add to /etc/sudoers (visudo):")
        print("  [argus]   univision1 ALL=(ALL) NOPASSWD: /bin/systemctl restart nvargus-daemon")
        return False

    print("  Restarting nvargus-daemon…", end="", flush=True)
    try:
        subprocess.run(
            ["sudo", "-n", "systemctl", "restart", "nvargus-daemon"],
            check=True, timeout=15,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        print(" done.")
        return True
    except Exception as e:
        print(f" failed ({e})")
        return False


def _try_gst_argus(sensor_id: int, w: int, h: int, fps: float,
                   timeout: float = 5.0) -> cv2.VideoCapture | None:
    """Try opening the Argus GStreamer pipeline. Returns cap on success, None on failure."""
    gst = (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM),width=(int){w},height=(int){h},"
        f"format=(string)NV12,framerate=(fraction){int(fps)}/1 ! "
        f"nvvidconv flip-method=0 ! "
        f"video/x-raw,width=(int){w},height=(int){h},format=(string)BGRx ! "
        f"videoconvert ! video/x-raw,format=(string)BGR ! "
        f"appsink max-buffers=1 drop=True sync=False"
    )
    cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        cap.release()
        return None
    t0 = time.time()
    while time.time() - t0 < timeout:
        ret, frame = cap.read()
        if ret and frame is not None:
            return cap
        time.sleep(0.05)
    cap.release()
    return None


def _open_jetson(sensor_id: int, w: int, h: int, fps: float,
                 allow_restart: bool) -> cv2.VideoCapture | None:
    """
    Open a Jetson CSI camera via GStreamer Argus.
    Order:
      1. Try Argus directly (no sudo needed, no delay).
      2. If it fails AND allow_restart=True, try restarting the daemon
         (only works if sudo NOPASSWD is configured — skips silently if not).
      3. Fall back to None so caller can try raw VideoCapture.
    """
    print("  Trying nvarguscamerasrc…", end="", flush=True)
    cap = _try_gst_argus(sensor_id, w, h, fps)
    if cap is not None:
        print(" live.")
        return cap
    print(" no frames.")

    if allow_restart:
        restarted = _restart_argus()
        if restarted:
            print("  Retrying nvarguscamerasrc after restart…", end="", flush=True)
            cap = _try_gst_argus(sensor_id, w, h, fps)
            if cap is not None:
                print(" live.")
                return cap
            print(" still no frames.")

    return None


def _open_camera() -> cv2.VideoCapture | None:
    if isinstance(CAM_SOURCE, int):
        cap = _open_jetson(CAM_SOURCE, ARGS.width, ARGS.height, ARGS.fps,
                           allow_restart=not ARGS.no_restart_argus)
        if cap is None:
            print("  Falling back to raw cv2.VideoCapture…")
            cap = cv2.VideoCapture(CAM_SOURCE)
    else:
        cap = cv2.VideoCapture(CAM_SOURCE)
    if cap and cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    return None


def _is_green_frame(frame: np.ndarray) -> bool:
    b, g, r = cv2.split(frame)
    gm = int(g.mean())
    return gm > 150 and gm > int(r.mean()) * 2 and gm > int(b.mean()) * 2


def _is_noisy_frame(frame: np.ndarray, noise_thresh: float = 18.0) -> bool:
    """Heuristic: high local stddev => noisy frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0).astype(np.float32)
    diff = gray.astype(np.float32) - blur
    return float(diff.std()) > noise_thresh


def _sharpen(img: np.ndarray, amount: float = 0.6) -> np.ndarray:
    """Unsharp-mask sharpening applied after smoothing."""
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def _denoise_frame(frame: np.ndarray,
                   mode: str = "fast",
                   strength: int = 7) -> np.ndarray:
    """
    Denoise a single frame.

    Modes
    -----
    fast       – GaussianBlur + unsharp sharpen.  ~0.2 ms/frame.
    bilateral  – Edge-preserving bilateral filter + sharpen.  ~4 ms/frame.
    nlm        – FastNlMeansDenoisingColored.  Best quality, ~40 ms/frame.
    combined   – bilateral + nlm (maximum quality, ~45 ms/frame).
    """
    if mode == "fast":
        ks  = max(3, strength | 1)          # ensure odd kernel
        out = cv2.GaussianBlur(frame, (ks, ks), 0)
        return _sharpen(out, 0.5)
    elif mode == "bilateral":
        sc  = 10 + strength * 5
        out = cv2.bilateralFilter(frame, d=9, sigmaColor=sc, sigmaSpace=sc)
        return _sharpen(out, 0.45)
    elif mode == "nlm":
        h   = max(3, strength)
        out = cv2.fastNlMeansDenoisingColored(frame, None, h, h, 7, 21)
        return _sharpen(out, 0.35)
    elif mode == "combined":
        sc  = 10 + strength * 4
        bil = cv2.bilateralFilter(frame, d=7, sigmaColor=sc, sigmaSpace=sc)
        h   = max(3, strength - 2)
        out = cv2.fastNlMeansDenoisingColored(bil, None, h, h, 7, 21)
        return _sharpen(out, 0.3)
    return frame


def _maybe_denoise(frame: np.ndarray, force: bool = False) -> np.ndarray:
    """Apply denoising if --denoise flag is set (or force=True)."""
    if not (ARGS.denoise or force):
        return frame
    return _denoise_frame(frame,
                          mode=ARGS.denoise_mode,
                          strength=ARGS.denoise_strength)


# ============================================================================
# WASB helpers
# ============================================================================

def _best_heatmap(detector: WASBDetector) -> np.ndarray | None:
    out = detector.last_output
    if out is None:
        return None
    best = out[0, 0]; bm = best.max()
    for ch in range(1, out.shape[1]):
        m = out[0, ch].max()
        if m > bm:
            best, bm = out[0, ch], m
    return best


def _make_heatmap_overlay(frame: np.ndarray,
                           hm: np.ndarray | None) -> np.ndarray:
    if hm is None:
        return frame
    small = np.clip(hm * 255.0, 0, 255).astype(np.uint8)
    small = cv2.GaussianBlur(small, (9, 9), 0)
    color = cv2.applyColorMap(small, cv2.COLORMAP_TURBO)
    color = cv2.resize(color, (frame.shape[1], frame.shape[0]))
    return cv2.addWeighted(frame, 0.85, color, 0.15, 0)


# ============================================================================
# Pose helpers
# ============================================================================

def _pose_bboxes(kpts) -> list:
    out = []
    for kp in kpts:
        v = kp[:, 2] > 0.1
        out.append([kp[v,0].min(), kp[v,1].min(),
                    kp[v,0].max(), kp[v,1].max()] if v.any() else None)
    return out


def _match_masks(pbboxes, sbboxes, masks, kpts, sw, sh) -> list[int]:
    assign, used = [-1]*len(pbboxes), set()
    mh, mw = masks[0].shape
    for i, (pb, kp) in enumerate(zip(pbboxes, kpts)):
        if pb is None:
            continue
        v = kp[:, 2] > 0.1
        if not v.any():
            continue
        xs = np.clip((kp[v,0]*sw).astype(np.int32), 0, mw-1)
        ys = np.clip((kp[v,1]*sh).astype(np.int32), 0, mh-1)
        best, bj = -1, -1
        for j, m in enumerate(masks):
            if j in used:
                continue
            h = int(np.sum(m[ys, xs]))
            s = h if h > 0 else (_bbox_iou(pb, sbboxes[j]) * 0.5
                                  if sbboxes[j] else 0)
            if s > best:
                best, bj = s, j
        if bj >= 0 and best > 0:
            assign[i] = bj
            used.add(bj)
    return assign


def _edge_point(mask, xy, side, W, H, fracs):
    fw, fh, ft = fracs
    ax, ay = int(xy[0]), int(xy[1])
    rw = max(20, int(W*fw)); rh = max(15, int(H*fh)); rt = max(2, int(H*ft))
    x1 = max(0, ax-rw); x2 = min(W, ax+rw)
    y1 = max(0, ay-rt); y2 = min(H, ay+rh)
    roi = mask[y1:y2, x1:x2]
    if not roi.size:
        return None
    ys, xs = np.where(roi > 0)
    if not len(xs):
        return None
    ex = xs.max() if side == "right" else xs.min()
    ci = np.abs(xs - ex) <= 2
    if not ci.any():
        return None
    b = np.argmin(np.abs(ys[ci] - roi.shape[0]*0.5))
    return (x1 + int(xs[ci][b]), y1 + int(ys[ci][b]))


def _match_pose_aruco(kpts, active_markers, sw, sh,
                      max_d: float = ARUCO_MATCH_DIST
                      ) -> tuple[list[int], set]:
    aruco_ids = [-1] * len(kpts)
    centres   = []
    for kp in kpts:
        lh, rh = kp[11], kp[12]
        if lh[2] > 0.15 and rh[2] > 0.15:
            cx = ((lh[0]+rh[0])/2)*sw
            cy = ((lh[1]+rh[1])/2)*sh
        else:
            v  = kp[:, 2] > 0.1
            cx = float(kp[v,0].mean()*sw) if v.any() else -9999
            cy = float(kp[v,1].mean()*sh) if v.any() else -9999
        centres.append((cx, cy))
    pairs = []
    for i, (pcx, pcy) in enumerate(centres):
        if pcx < 0:
            continue
        for mid, rec in active_markers.items():
            d = ((pcx-rec["cx"])**2 + (pcy-rec["cy"])**2)**0.5
            pairs.append((d, i, mid))
    pairs.sort()
    ap, am = set(), set()
    for dist, pi, mid in pairs:
        if dist > max_d:
            break
        if pi in ap or mid in am:
            continue
        aruco_ids[pi] = mid
        ap.add(pi); am.add(mid)
    return aruco_ids, set(active_markers.keys()) - am


def _draw_dot(frame: np.ndarray, pt: tuple[int, int], c: tuple) -> None:
    cv2.circle(frame, pt, DOT_R,   c, -1)
    cv2.circle(frame, pt, DOT_R+1, (255, 255, 255), 1)


# ============================================================================
# Unified HUD panel  (right side of frame)
# ============================================================================

def _draw_panel(display: np.ndarray, frame_w: int, frame_h: int,
                fi: int, trail_len: int) -> None:
    """
    Draws a single right-aligned panel containing:
      ┌─────────────────────────┐
      │  Ball Zone Map  (top)   │  BMAP_H px
      ├─────────────────────────┤
      │  Player Minimap (bottom)│  PMAP_H px
      └─────────────────────────┘

    All drawing is done on ROI slices so nothing escapes the panel boundary.
    """
    px0 = frame_w - PANEL_W - PANEL_PAD   # panel left edge
    py0 = PANEL_PAD                        # panel top edge

    # ── Panel background ────────────────────────────────────────────────────
    panel_roi = display[py0 : py0 + PANEL_H, px0 : px0 + PANEL_W]
    panel_roi[:] = (panel_roi.astype(np.int32) * 0.25).astype(np.uint8)  # dim bg

    # Outer border
    cv2.rectangle(display,
                  (px0 - 1, py0 - 1),
                  (px0 + PANEL_W, py0 + PANEL_H),
                  (160, 160, 160), 1)

    # ── Section 1: Ball zone map ─────────────────────────────────────────────
    _draw_ball_map(display, px0, py0, PANEL_W, BMAP_H, fi)

    # Divider line
    div_y = py0 + BMAP_H + 3
    cv2.line(display, (px0, div_y), (px0 + PANEL_W, div_y), (80, 80, 80), 1)

    # ── Section 2: Player minimap ────────────────────────────────────────────
    _draw_player_map(display, px0, py0 + BMAP_H + 6, PANEL_W, PMAP_H,
                     fi, trail_len)


def _draw_ball_map(display: np.ndarray,
                   x0: int, y0: int, W: int, H: int, fi: int) -> None:
    """Top-down ball zone map inside its allocated rectangle."""

    # Work on a sub-ROI so drawing can't escape
    roi = display[y0 : y0 + H, x0 : x0 + W]
    rh, rw = roi.shape[:2]

    IPAD   = 14
    LABEL_H = 18

    court_x0 = IPAD
    court_y0 = LABEL_H
    court_w  = rw - 2 * IPAD
    court_h  = rh - LABEL_H - IPAD

    total_y = COURT_H_M + NET_BUFFER

    def c2r(cx: float, cy: float) -> tuple[int, int]:
        """Court metres → ROI pixels (Y inverted: baseline at bottom)."""
        cx = max(0.0, min(COURT_W_M,  cx))
        cy = max(0.0, min(total_y,    cy))
        rx = int(court_x0 + (cx / COURT_W_M) * court_w)
        ry = int(court_y0 + court_h - (cy / total_y) * court_h)
        return rx, ry

    # Title
    cv2.putText(roi, "Ball Tracker", (IPAD, 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    with _calib_lock:
        has_H = _H is not None

    if has_H:
        # Net-zone tint strip (above net line)
        net_ry = c2r(0, COURT_H_M)[1]
        oob_ry = c2r(0, total_y)[1]
        strip  = roi[oob_ry : net_ry, court_x0 : court_x0 + court_w]
        if strip.size > 0:
            strip[:] = np.clip(
                strip.astype(np.int32) + [0, 16, 16], 0, 255).astype(np.uint8)

        # Court boundary
        bl = c2r(0,          0);           br = c2r(COURT_W_M, 0)
        tr = c2r(COURT_W_M, COURT_H_M);   tl = c2r(0,         COURT_H_M)
        cv2.polylines(roi, [np.array([bl, br, tr, tl], np.int32)],
                      True, (140, 140, 140), 1, cv2.LINE_AA)

        # Net line
        cv2.line(roi, c2r(0, COURT_H_M), c2r(COURT_W_M, COURT_H_M),
                 (100, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(roi, "net",
                    (court_x0, net_ry - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (100, 200, 255), 1, cv2.LINE_AA)

        # Out boundary
        cv2.line(roi, c2r(0, total_y), c2r(COURT_W_M, total_y),
                 (0, 80, 160), 1, cv2.LINE_AA)

        # Centre + kitchen lines
        cv2.line(roi, c2r(COURT_W_M/2, 0), c2r(COURT_W_M/2, COURT_H_M),
                 (60, 60, 60), 1, cv2.LINE_AA)
        cv2.line(roi, c2r(0, 2.13), c2r(COURT_W_M, 2.13),
                 (60, 60, 60), 1, cv2.LINE_AA)

        # Trail
        pts_r: list[tuple[int, int]] = []
        pts_z: list[str]             = []
        for cx, cy, zone in _ball_trail:
            if zone == "uncalib":
                continue
            pts_r.append(c2r(cx, cy))
            pts_z.append(zone)

        z_pri = {"out": 2, "net_zone": 1, "in": 0}
        for i in range(1, len(pts_r)):
            dom   = pts_z[i] if z_pri.get(pts_z[i], 0) >= z_pri.get(pts_z[i-1], 0) \
                    else pts_z[i-1]
            cv2.line(roi, pts_r[i-1], pts_r[i],
                     ZONE_COLORS.get(dom, (200, 200, 200)), 2, cv2.LINE_AA)
        if pts_r:
            cv2.circle(roi, pts_r[-1], 5,
                       ZONE_DOT_COLORS.get(pts_z[-1], (180, 180, 180)),
                       -1, cv2.LINE_AA)

        # Zone legend
        leg_y = rh - 20
        for i, (lbl, bgr) in enumerate([
                ("in",  ZONE_COLORS["in"]),
                ("net", ZONE_COLORS["net_zone"]),
                ("out", ZONE_COLORS["out"])]):
            lx = court_x0 + i * 60
            cv2.circle(roi, (lx + 4, leg_y + 4), 3, bgr, -1, cv2.LINE_AA)
            cv2.putText(roi, lbl, (lx + 10, leg_y + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.27, bgr, 1, cv2.LINE_AA)
    else:
        # Pre-calibration: raw pixel scatter
        pts = []
        for cx, cy, _ in _ball_trail:
            pts.append((int(np.clip(cx * rw, 0, rw-1)),
                        int(np.clip(cy * rh, 0, rh-1))))
        for i in range(1, len(pts)):
            cv2.line(roi, pts[i-1], pts[i], (0, 200, 0), 2, cv2.LINE_AA)
        if pts:
            cv2.circle(roi, pts[-1], 5, (0, 0, 200), -1, cv2.LINE_AA)


def _draw_player_map(display: np.ndarray,
                     x0: int, y0: int, W: int, H: int,
                     fi: int, trail_len: int) -> None:
    """Player positions minimap inside its allocated rectangle."""
    roi = display[y0 : y0 + H, x0 : x0 + W]
    rh, rw = roi.shape[:2]

    # Court-green background
    roi[:] = np.array([30, 55, 32], dtype=np.uint8)
    cv2.rectangle(roi, (0, 0), (rw-1, rh-1), (140, 140, 140), 1)

    IPAD    = 10
    LABEL_H = 16
    net_y   = IPAD + 10      # net sits near the top of the minimap

    cv2.putText(roi, "Players", (IPAD, 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)

    # Net line
    cv2.line(roi, (IPAD, net_y), (rw - IPAD, net_y),
             (220, 220, 220), 2, cv2.LINE_AA)
    cv2.putText(roi, "NET", (rw//2 - 12, net_y - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (220, 220, 220), 1, cv2.LINE_AA)

    # Centre line
    cv2.line(roi, (rw//2, net_y), (rw//2, rh - IPAD),
             (70, 70, 70), 1, cv2.LINE_AA)

    court_top    = net_y
    court_bottom = rh - IPAD
    court_left   = IPAD
    court_right  = rw - IPAD

    def norm_to_roi(nx: float, ny: float) -> tuple[int, int]:
        """Normalised court coords [0,1]×[0,1] → ROI pixels.
        nx=0 is left sideline, ny=0 is baseline (bottom of minimap)."""
        rx = int(court_left  + np.clip(nx, 0, 1) * (court_right - court_left))
        ry = int(court_bottom - np.clip(ny, 0, 1) * (court_bottom - court_top))
        return rx, ry

    cut = fi - trail_len
    with _traj_lock:
        traj_copy = {pid: {side: list(pts)
                           for side, pts in feet.items()}
                     for pid, feet in _trajectories.items()}

    any_pt = False
    for pid, feet in traj_copy.items():
        p_col = P_COLORS.get(pid, (255, 255, 255))
        for side, pts_list in feet.items():
            if not pts_list:
                continue
            arr = np.asarray(pts_list, dtype=np.float32)
            rec = arr[arr[:, 0] >= cut]   # within trail window
            if not len(rec):
                continue
            any_pt = True
            dot_col = CF if side == "left" else CR
            mapped  = [norm_to_roi(float(r[1]), float(r[2])) for r in rec]
            if len(mapped) >= 2:
                cv2.polylines(roi,
                              [np.array(mapped, np.int32).reshape(-1, 1, 2)],
                              False, dot_col, 2, cv2.LINE_AA)
            cv2.circle(roi, mapped[-1], 4, dot_col, -1, cv2.LINE_AA)
            cv2.putText(roi, P_SHORT.get(pid, "?"),
                        (mapped[-1][0] + 4, mapped[-1][1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, p_col, 1, cv2.LINE_AA)

    if not any_pt:
        cv2.putText(roi, "no player data", (IPAD + 8, rh//2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (100, 100, 180), 1, cv2.LINE_AA)

    # Player colour legend
    cv2.circle(roi, (IPAD + 4, rh - 8), 3, P_COLORS[0], -1, cv2.LINE_AA)
    cv2.putText(roi, "P0", (IPAD + 10, rh - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, P_COLORS[0], 1, cv2.LINE_AA)
    cv2.circle(roi, (IPAD + 32, rh - 8), 3, P_COLORS[1], -1, cv2.LINE_AA)
    cv2.putText(roi, "P1", (IPAD + 38, rh - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, P_COLORS[1], 1, cv2.LINE_AA)


# ============================================================================
# Court overlay on main video
# ============================================================================

def _draw_court_overlay(display: np.ndarray) -> None:
    """Draw clicked calibration dots + green court boundary after calibration."""
    with _calib_lock:
        pts   = list(_clicked_pts)
        H_inv = _H_inv

    for i, p in enumerate(pts):
        cv2.circle(display, tuple(p), 10, (0, 0, 255), -1)
        cv2.circle(display, tuple(p), 12, (255, 255, 255), 2)
        cv2.putText(display, str(i + 1), (p[0]+15, p[1]+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if len(pts) >= 2:
        for i in range(len(pts) - 1):
            cv2.line(display, tuple(pts[i]), tuple(pts[i+1]),
                     (0, 255, 255), 2)

    if H_inv is not None:
        outline = np.array([
            [0., 0.], [COURT_W_M, 0.],
            [COURT_W_M, COURT_H_M], [0., COURT_H_M],
        ], dtype=np.float32).reshape(-1, 1, 2)
        img_pts = cv2.perspectiveTransform(outline, H_inv).astype(np.int32)
        cv2.polylines(display, [img_pts], True, (0, 255, 0), 2)
        cv2.putText(display, "CALIBRATED", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)


# ============================================================================
# Main HUD text (FPS, detection counters, ball annotation)
# ============================================================================

def _annotate_ball(display: np.ndarray,
                   result: tuple[float, float, float] | None,
                   fps: float, fi: int,
                   heat_max: float) -> None:
    global _detect_count
    h, w = display.shape[:2]

    # FPS / counters  (top-left, below any existing UI)
    cv2.putText(display, f"FPS {fps:.1f}", (18, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2)
    cv2.putText(display, f"HeatMax {heat_max:.3f}", (18, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 1)
    cv2.putText(display, f"Ball detections {_detect_count}", (18, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 1)

    if result is not None:
        _detect_count += 1
        px, py, score = result
        cm   = _px_to_court(px, py)
        zone = _classify_zone(cm[1]) if cm else "uncalib"

        # Trail update
        if cm:
            _ball_trail.append((cm[0], cm[1], zone))
        else:
            _ball_trail.append((px / w, py / h, "uncalib"))

        # Ball circle
        z_col = ZONE_COLORS.get(zone, (200, 200, 200))
        cv2.circle(display, (int(px), int(py)), 15, z_col, 3)
        cv2.circle(display, (int(px), int(py)),  5, (0, 0, 200), -1)

        lbl = f"Peak {score:.2f}"
        if cm:
            lbl += f"  ({cm[0]:.2f}m, {cm[1]:.2f}m)  [{zone}]"
        cv2.putText(display, lbl, (int(px)+15, int(py)-14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    ZONE_COLORS.get(zone, (200, 200, 200)), 2)
        cv2.putText(display, "BALL DETECTED", (18, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
    else:
        cv2.putText(display, "NO BALL", (18, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 200), 2)

    if not _calib_done.is_set():
        cv2.putText(display, "Waiting for calibration → /calibrate",
                    (18, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2)


def _draw_status_bar(display: np.ndarray, fi: int,
                     active_ids: set, fps: float) -> None:
    h, w = display.shape[:2]
    cv2.rectangle(display, (0, h - 28), (w, h), (0, 0, 0), -1)
    ids_str = " ".join(P_SHORT.get(i, "") for i in sorted(active_ids)) or "--"
    ts      = datetime.now().strftime("%H:%M:%S")
    txt = (f"F:{fi}  FPS:{fps:.1f}  Players:{ids_str}  "
           f"{ts}  http://localhost:{ARGS.port}")
    cv2.putText(display, txt, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 180, 220), 1)

    # REC indicator (only when recording is active)
    if _writer is not None:
        cv2.circle(display, (w - 24, h - 14), 6, (0, 0, 220), -1)
        cv2.putText(display, "REC", (w - 60, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 220), 1)


# ============================================================================
# Calibration camera loop  (Phase 1 — runs until _calib_done is set)
# ============================================================================

def _calibration_loop(cap) -> None:
    print(f"  Phase 1: open http://localhost:{ARGS.port}/calibrate")
    while not _calib_done.is_set():
        ret, frame = cap.read()
        if not ret or _is_green_frame(frame):
            time.sleep(0.03)
            continue
        if not ARGS.no_calib_denoise:
            frame = _maybe_denoise(frame)
        _draw_court_overlay(frame)
        with _calib_lock:
            n = len(_clicked_pts)
        cv2.putText(frame,
                    f"Click corners BL→BR→TR→TL  ({n}/4)",
                    (10, frame.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        _publish(frame)
        time.sleep(0.03)
    print("  Calibration done — starting tracking + recording.\n")


# ============================================================================
# Main tracking loop  (Phase 2)
# ============================================================================

def _tracking_loop(cap, detector: WASBDetector,
                   pose_model, seg_model,
                   device: str, half: bool,
                   W: int, H: int, fps: float) -> None:
    global _latest_display

    sw, sh     = W / INF_W, H / INF_H
    trail_len  = int(TRAIL_SEC * fps)

    aruco_bank   = _ArucoBank(ARUCO_MEM_SEC, fps)
    anch_tracker = _AnchoredTracker(fps=fps)
    ema          = _EMA()
    plogger      = _PlayerLogger(_session_stamp)

    # Court polygon for player on-court filtering
    with _calib_lock:
        src = np.array(_clicked_pts, dtype=np.float32)
    court_poly = src.reshape(-1, 1, 2)
    bl_px = float(np.linalg.norm(src[1] - src[0]))
    net_px = float(np.linalg.norm(src[2] - src[3]))
    court_margin = PLAYER_MARGIN_M * ((bl_px + net_px) / 2.0) / COURT_H_M

    c_masks:  list = []
    c_bboxes: list = []
    last_seg = -SEG_EVERY
    fps_hist  = deque(maxlen=60)
    fi        = 0
    t0        = time.time()
    prev_time = time.time()
    fps_disp  = 0.0

    LEGEND_ITEMS = [(CF, "L foot"), (CR, "R foot"),
                    (CW_L, "L wrist"), (CW_R, "R wrist")]

    def _record_foot(sid: int, fside: str, px: int, py: int, fi: int) -> None:
        cm = _px_to_court(px, py)
        if cm is None:
            return
        cx_m, cy_m = cm
        nx, ny = ema((sid, fside),
                     cx_m / COURT_W_M,
                     cy_m / COURT_H_M)
        with _traj_lock:
            if sid not in _trajectories:
                _trajectories[sid] = {"left": [], "right": []}
            _trajectories[sid][fside].append((fi, nx, ny))
        plogger.log(sid, fi, fside, px, py, cx_m, cy_m, nx, ny)

    print("  Phase 2: Tracking. Ctrl+C to stop.\n")

    try:
        with torch.no_grad():
            while True:
                ret, raw = cap.read()
                if not ret or _is_green_frame(raw):
                    time.sleep(0.03)
                    continue

                # ── Denoise raw frame (if enabled) ────────────────────────
                raw = _maybe_denoise(raw)

                fi += 1
                buf    = cv2.resize(raw, (INF_W, INF_H))
                display = raw.copy()

                # ── WASB ball inference ───────────────────────────────────
                with _infer_lock:
                    ball_result = detector.infer(raw)
                    hm          = _best_heatmap(detector)

                heat_max = (float(np.max(detector.last_output))
                            if detector.last_output is not None else 0.0)
                display = _make_heatmap_overlay(display, hm)

                # ── ArUco ─────────────────────────────────────────────────
                aruco_hits     = _detect_aruco(display)
                aruco_bank.update(aruco_hits, fi)
                active_markers = aruco_bank.active(fi)

                # ── Pose inference ────────────────────────────────────────
                try:
                    pr = pose_model(buf, conf=CONF_POSE, device=device,
                                    half=half, verbose=False)[0]
                except Exception as e:
                    pr = None

                active_ids: set[int] = set()

                if (pr is not None and pr.keypoints is not None
                        and len(pr.keypoints.data)):
                    kpts = pr.keypoints.data.cpu().numpy()

                    # Segmentation (every SEG_EVERY frames)
                    if fi - last_seg >= SEG_EVERY:
                        try:
                            sr = seg_model(buf, conf=CONF_SEG, device=device,
                                           half=half, verbose=False)[0]
                            if sr.masks is not None and len(sr.masks.data):
                                rm       = sr.masks.data.cpu().numpy()
                                c_bboxes = (sr.boxes.xyxy.cpu().numpy().tolist()
                                            if sr.boxes else [None]*len(rm))
                                c_masks  = [
                                    (cv2.resize(m, (W, H),
                                                cv2.INTER_NEAREST) > 0.5
                                     ).astype(np.uint8) for m in rm]
                            else:
                                c_masks, c_bboxes = [], []
                            last_seg = fi
                        except Exception:
                            pass

                    pb        = _pose_bboxes(kpts)
                    arc_ids, _= _match_pose_aruco(kpts, active_markers, sw, sh)

                    claimed = set()
                    for i, aid in enumerate(arc_ids):
                        if aid >= 0 and pb[i] is not None:
                            anch_tracker.anchor(aid, pb[i], fi)
                            claimed.add(aid)

                    final_ids = list(arc_ids)
                    for i, aid in enumerate(final_ids):
                        if aid >= 0 or pb[i] is None:
                            continue
                        bridged = anch_tracker.query(pb[i], fi, exclude=claimed)
                        if bridged >= 0:
                            final_ids[i] = bridged
                            claimed.add(bridged)

                    has_a  = any(kp[L_ANKLE][2] >= CONF_KP or
                                 kp[R_ANKLE][2] >= CONF_KP for kp in kpts)
                    assign = (_match_masks(pb, c_bboxes, c_masks, kpts, sw, sh)
                              if (c_masks and has_a) else [-1]*len(kpts))

                    seen = set()
                    for i, kp in enumerate(kpts):
                        sid = final_ids[i]
                        if sid < 0 or sid not in MY_IDS:
                            continue
                        if len(seen) >= 2 and sid not in seen:
                            continue
                        seen.add(sid)
                        active_ids.add(sid)

                        si    = assign[i]
                        col_p = P_COLORS.get(sid, (200, 200, 200))

                        ankles = [(L_ANKLE, "left", CF),
                                  (R_ANKLE, "right", CR)]

                        def _player_on_court(bbox_inf) -> bool:
                            bx = ((bbox_inf[0]+bbox_inf[2])/2.0) * sw
                            by = bbox_inf[3] * sh
                            return _on_court(bx, by, court_poly, court_margin)

                        if si < 0:
                            for ai, fs, col in ankles:
                                if kp[ai][2] < CONF_KP:
                                    continue
                                px2, py2 = int(kp[ai][0]*sw), int(kp[ai][1]*sh)
                                if not _on_court(px2, py2, court_poly, court_margin):
                                    continue
                                _draw_dot(display, (px2, py2), col)
                                _record_foot(sid, fs, px2, py2, fi)
                            lh = kp[11]
                            if lh[2] > 0.1:
                                cv2.putText(display, P_SHORT.get(sid, ""),
                                            (int(lh[0]*sw)+8, int(lh[1]*sh)-8),
                                            cv2.FONT_HERSHEY_SIMPLEX,
                                            0.55, col_p, 2)
                            continue

                        mask = c_masks[si]
                        for ai, fs, col in ankles:
                            if kp[ai][2] < CONF_KP:
                                continue
                            if not _on_court(kp[ai][0]*sw, kp[ai][1]*sh,
                                             court_poly, court_margin):
                                continue
                            pt = _edge_point(mask,
                                             (kp[ai][0]*sw, kp[ai][1]*sh),
                                             fs, W, H, FOOT_ROI)
                            if pt is None:
                                continue
                            _draw_dot(display, pt, col)
                            _record_foot(sid, fs, pt[0], pt[1], fi)

                        for wi, ws, wc in [(L_WRIST, "left",  CW_L),
                                           (R_WRIST, "right", CW_R)]:
                            if kp[wi][2] < CONF_KP:
                                continue
                            wx = int(np.clip(kp[wi][0]*sw, 0, W-1))
                            wy = int(np.clip(kp[wi][1]*sh, 0, H-1))
                            if not mask[wy, wx]:
                                continue
                            pt = _edge_point(mask,
                                             (kp[wi][0]*sw, kp[wi][1]*sh),
                                             ws, W, H, (WRIST_ROI, WRIST_ROI, 0))
                            if pt:
                                _draw_dot(display, pt, wc)

                        lh = kp[11]
                        if lh[2] > 0.1:
                            cv2.putText(display, P_SHORT.get(sid, ""),
                                        (int(lh[0]*sw)+8, int(lh[1]*sh)-8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_p, 2)

                # ── ArUco overlay ─────────────────────────────────────────
                for mid, rec in active_markers.items():
                    col  = P_COLORS.get(mid, (255, 255, 255))
                    live = aruco_bank.is_live(mid)
                    cx_, cy_ = rec["cx"], rec["cy"]
                    cv2.circle(display, (cx_, cy_), 16, col, 2 if live else 1)
                    cv2.circle(display, (cx_, cy_),  5, col, -1)
                    lbl = P_LABELS.get(mid, f"P{mid}")
                    if not live:
                        lbl += "[M]"
                    cv2.putText(display, lbl, (cx_+18, cy_-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2)

                # ── Court overlay ──────────────────────────────────────────
                _draw_court_overlay(display)

                # ── FPS ────────────────────────────────────────────────────
                curr      = time.time()
                inst      = 1.0 / max(curr - prev_time, 0.001)
                prev_time = curr
                fps_disp  = 0.9 * fps_disp + 0.1 * inst

                # ── Ball annotation ────────────────────────────────────────
                _annotate_ball(display, ball_result, fps_disp, fi, heat_max)

                # ── Foot/wrist legend  (bottom-left) ──────────────────────
                leg_y0 = H - 34 - len(LEGEND_ITEMS) * 18
                cv2.rectangle(display,
                              (8, leg_y0 - 4), (130, H - 34), (0, 0, 0), -1)
                for k, (col, lbl) in enumerate(LEGEND_ITEMS):
                    y = leg_y0 + k * 18
                    cv2.circle(display, (16, y + 5), 4, col, -1)
                    cv2.putText(display, lbl, (24, y + 9),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)

                # ── Unified right-side panel ───────────────────────────────
                _draw_panel(display, W, H, fi, trail_len)

                # ── Status bar ────────────────────────────────────────────
                _draw_status_bar(display, fi, active_ids, fps_disp)

                # ── Publish ────────────────────────────────────────────────
                with _display_lock:
                    _latest_display = display.copy()
                _publish(display)

                # ── Log ball coords ────────────────────────────────────────
                _log_ball(curr - t0, fi, ball_result)

    except KeyboardInterrupt:
        print("\n  Ctrl+C — shutting down…")
    finally:
        if _rec_stop:
            _rec_stop.set()
        plogger.close()
        if _writer:
            _writer.release()
            print("  MP4 saved.")
        if _csv_ball_f:
            _csv_ball_f.close()
        cap.release()


# ============================================================================
# Entry point
# ============================================================================

def main() -> None:
    _reset_calibration()

    # ── YOLO models ──────────────────────────────────────────────────────────
    cuda   = torch.cuda.is_available()
    device = "cuda:0" if cuda else "cpu"
    half   = cuda
    print(f"\n  Pickleball Unified  |  device: {device}\n")

    pose_model = YOLO(ARGS.pose_model)
    seg_model  = YOLO(ARGS.seg_model)
    if cuda:
        pose_model.to(device); seg_model.to(device)
    _dummy = np.zeros((INF_H, INF_W, 3), dtype=np.uint8)
    with torch.no_grad():
        for _ in range(2):
            pose_model(_dummy, device=device, half=half, verbose=False)
            seg_model (_dummy, device=device, half=half, verbose=False)
    print("  YOLO models ready.\n")

    # ── WASB detector ────────────────────────────────────────────────────────
    detector = WASBDetector()

    # ── Camera / video ───────────────────────────────────────────────────────
    video_path = ARGS.video_path
    if video_path:
        if not os.path.isfile(video_path):
            sys.exit(f"  ERROR: video file not found: {video_path}")
        print(f"  Source: video file → {video_path}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            sys.exit(f"  ERROR: cannot open video file: {video_path}")
        camera = None
    else:
        print("  Source: live camera  (pass a .mp4 path as first arg to use file)")
        cap = _open_camera()
        if cap is None or not cap.isOpened():
            sys.exit("  ERROR: Could not open camera.")
        camera = None

    if cap is not None:
        W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or ARGS.fps
        if isinstance(CAM_SOURCE, int) and not video_path:
            print("  AWB/AE settling…", end="", flush=True)
            t0 = time.time()
            while time.time() - t0 < 1.0:
                cap.read()
            print(" done.")
    else:
        W, H, fps = ARGS.width, ARGS.height, ARGS.fps

    print(f"  Stream : {W}×{H} @ {fps:.1f} fps")

    # ── Pre-set calibration from CLI ─────────────────────────────────────────
    if ARGS.calib:
        try:
            pts = [list(map(int, p.split(",")))
                   for p in ARGS.calib.strip().split()]
            assert len(pts) == 4
            with _calib_lock:
                _clicked_pts.extend(pts)
            _save_homography(pts)
            _calib_done.set()
            print("  --calib provided: skipping calibration UI.\n")
        except Exception as e:
            print(f"  WARNING: --calib failed ({e}). Opening calibration UI.")

    # ── Flask ────────────────────────────────────────────────────────────────
    threading.Thread(
        target=lambda: app.run(
            host=ARGS.host, port=ARGS.port,
            threaded=True, debug=False, use_reloader=False),
        daemon=True,
    ).start()
    print(f"  Open http://localhost:{ARGS.port}/calibrate  to set court corners.\n")

    # ── Phase 1: calibration ─────────────────────────────────────────────────
    if not _calib_done.is_set():
        if video_path:
            # For video files, rewind to start for calibration preview
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            cap_calib = cap
        else:
            cap_calib = cap
        _calibration_loop(cap_calib)
        if video_path:
            # Rewind again so tracking starts from frame 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # ── Phase 2: start recording now that calibration is done ────────────────
    _start_recording(W, H, fps)
    rec_thread = threading.Thread(
        target=_recorder_worker, args=(fps,), daemon=True)
    rec_thread.start()

    # ── Phase 2: tracking ────────────────────────────────────────────────────
    # cap is already positioned at frame 0 (video) or live (camera)
    _tracking_loop(cap, detector, pose_model, seg_model,
                   device, half, W, H, fps)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n  Stopped.")
    except Exception as e:
        import traceback
        traceback.print_exc()

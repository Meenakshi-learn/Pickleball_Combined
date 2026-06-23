"""
pickleball_merged.py
====================
Unified integration of:
  • WASB ball detector   (TensorRT inference, heatmap overlay, zone tagging)
  • Player tracker       (YOLO pose + seg, ArUco anchoring, foot/wrist dots)
                         — full PlayerCoordLogger from playerfinal_fixed.py
  • Court calibration    (4-corner homography, fresh every run)
  • Unified HUD          (ball zone-map + player minimap, both inside one panel)
  • Deferred recording   (MP4 starts only after calibration overlay appears)

Output files (all timestamped, all share the same stamp)
---------------------------------------------------------
  recordings/session_YYYYMMDD_HHMMSS.mp4
  coords/ball_YYYYMMDD_HHMMSS.csv          timestamp_s, frame, px, py,
                                            court_x_m, court_y_m, score, zone
  coords/player_<id>_YYYYMMDD_HHMMSS.csv  frame,
                                            left_court_x_m,  left_court_y_m,
                                            right_court_x_m, right_court_y_m
  coords/player_<id>_YYYYMMDD_HHMMSS.npy  (with --coord-format binary)

Routes
------
  /             calibration UI (click 4 corners); tracking starts on completion
  /video_feed   raw MJPEG endpoint
  /stats        JSON stats
  /reset        POST – reset calibration
  /click        POST – register a calibration click

CLI
---
  python pickleball_merged.py [--source 0] [--width 1280] [--height 720]
                              [--fps 30] [--port 5000]
                              [--pose-model yolov8n-pose.pt]
                              [--seg-model  yolov8n-seg.pt]
                              [--calib "x1,y1 x2,y2 x3,y3 x4,y4"]
                              [--no-restart-argus]
                              [--coord-dir coords]
                              [--coord-format csv|binary]
                              [--save-video out.mp4] [--save-json out.json]
                              [--denoise]
                              [--denoise-mode fast|bilateral|nlm|combined]
                              [--denoise-strength 3|5|7|9|11]
                              [--no-calib-denoise]
                              [video_path]   (optional: process a .mp4 instead of camera)

Court coordinate system
-----------------------
  X-axis: BL → BR baseline  (0 … 6.71 m)
  Y-axis: baseline → net    (0 … 6.10 m)

  Ball zone classification (ball Y in the 6.71-m axis system):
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
    p = argparse.ArgumentParser(description="Pickleball Merged Tracker")
    p.add_argument("video_path",         nargs="?",  default=None)
    p.add_argument("--source",           default="0")
    p.add_argument("--port",             type=int,   default=5000)
    p.add_argument("--host",             default="0.0.0.0")
    p.add_argument("--width",            type=int,   default=1280)
    p.add_argument("--height",           type=int,   default=720)
    p.add_argument("--fps",              type=float, default=30.0)
    p.add_argument("--quality",          type=int,   default=80)
    p.add_argument("--pose-model",       default="yolov8n-pose.pt")
    p.add_argument("--seg-model",        default="yolov8n-seg.pt")
    p.add_argument("--calib",            default=None,
                   help='"x1,y1 x2,y2 x3,y3 x4,y4" BL BR TR TL')
    p.add_argument("--no-restart-argus", action="store_true")
    p.add_argument("--coord-dir",        default="coords")
    p.add_argument("--coord-format",     default="csv",
                   choices=["csv", "binary"],
                   help="Output format for player coords: csv (default) or binary (.npy)")
    p.add_argument("--save-video",       default=None)
    p.add_argument("--save-json",        default=None)
    # ── Denoising ─────────────────────────────────────────────────────────────
    p.add_argument("--denoise",          action="store_true",
                   help="Enable denoising pipeline for noisy camera input")
    p.add_argument("--denoise-strength", type=int, default=7,
                   choices=[3, 5, 7, 9, 11])
    p.add_argument("--denoise-mode",     default="fast",
                   choices=["fast", "nlm", "bilateral", "combined"])
    p.add_argument("--no-calib-denoise", action="store_true",
                   help="Skip denoising during calibration phase")
    return p.parse_args()

ARGS = _parse_args()

try:
    CAM_SOURCE = int(ARGS.source)
except ValueError:
    CAM_SOURCE = ARGS.source


# ============================================================================
# Court constants
# ============================================================================

# Ball zone map uses the original system (W=6.10, H=6.71)
COURT_W_M  = 6.10   # baseline width  (left → right)
COURT_H_M  = 6.71   # depth           (baseline → net)
NET_BUFFER = 0.60   # extra zone beyond net

# Player coord system (playerfinal_fixed convention)
COURT_REAL_LENGTH_M = 6.71   # X-axis BL→BR
COURT_REAL_WIDTH_M  = 6.10   # Y-axis BL→TL (baseline→net)

# Homography destination corners (BL BR TR TL) for ball zone map
COURT_PTS_M = np.array([
    [0.00,      0.00],
    [COURT_W_M, 0.00],
    [COURT_W_M, COURT_H_M],
    [0.00,      COURT_H_M],
], dtype=np.float32)

# Player homography destination corners (BL BR TR TL)
COURT_REAL_PTS = np.array([
    [0.0,                 0.0               ],  # BL
    [COURT_REAL_LENGTH_M, 0.0               ],  # BR
    [COURT_REAL_LENGTH_M, COURT_REAL_WIDTH_M],  # TR
    [0.0,                 COURT_REAL_WIDTH_M],  # TL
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
PLAYER_COLORS = {0: (0, 220, 255), 1: (255, 180, 0)}
PLAYER_LABELS = {0: "P0·Right",    1: "P1·Left"}
PLAYER_SHORT  = {0: "P0",          1: "P1"}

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
ARUCO_MEMORY_SEC = 3.0
ARUCO_MATCH_DIST = 150
MY_IDS           = {0, 1}


# ============================================================================
# HUD layout  (all in pixels, relative to frame)
# ============================================================================

PANEL_W   = 240
PANEL_PAD = 12

BMAP_H    = 200   # height of ball map section
PMAP_H    = 130   # height of player minimap

PANEL_H   = BMAP_H + PMAP_H + 6   # 6 px divider gap

# Standalone minimap dims (used by draw_minimap from playerfinal_fixed)
MAP_W, MAP_H = 280, 140
MAP_X, MAP_Y = 15,  15


# ============================================================================
# Shared state
# ============================================================================

_jpeg_cv  = threading.Condition()
_jpeg_seq = 0
_latest_jpeg: bytes | None = None

_display_lock    = threading.Lock()
_latest_display: np.ndarray | None = None

_frame_lock = threading.Lock()   # alias used by playerfinal helpers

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

# Calibration  (unified — single homography used by both ball and player code)
_calib_lock     = threading.Lock()
_clicked_points: list[list[int]] = []   # raw click list (playerfinal name)
_H:    np.ndarray | None = None         # ball-zone homography
_H_inv: np.ndarray | None = None

# Player homography state (playerfinal_fixed globals)
calib_pts    = []
court_poly   = None
court_margin = None
H_mat        = None        # player homography (px → court metres)
H_inv_mat    = None
net_line_pts = None

_calib_done = threading.Event()

_stats = {
    "fps": 0.0, "frame": 0,
    "aruco_live": [], "players": [],
    "calibrated": False,
    "calib_count": 0,
}


# ============================================================================
# Player coordinate logger  (from playerfinal_fixed.py)
# ============================================================================

_COORD_FIELDS = [
    "frame",
    "left_court_x_m", "left_court_y_m",
    "right_court_x_m", "right_court_y_m",
]

_EMPTY_FOOT = ("", "")


class PlayerCoordLogger:
    """
    One CSV (or .npy) file per player ID, created lazily on first detection.

    Foot detections are buffered within each frame; flush_frame() writes
    the combined left+right row once all feet have been processed.

    CSV    -> coords/player_<id>_<timestamp>.csv
    Binary -> coords/player_<id>_<timestamp>.npy  (written on close)
    """

    def __init__(self, coord_dir: str, fmt: str):
        self.coord_dir = coord_dir
        self.fmt       = fmt
        os.makedirs(coord_dir, exist_ok=True)
        self._ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        self._csv_handles: dict = {}
        self._bin_buffers: dict = {}
        self._pending:     dict = {}

    def _open_csv(self, player_id: int):
        path = os.path.join(self.coord_dir, f"player_{player_id}_{self._ts}.csv")
        fh     = open(path, "w", newline="")
        writer = csv.writer(fh)
        writer.writerow(_COORD_FIELDS)
        self._csv_handles[player_id] = (fh, writer)
        print(f"  CoordLogger: opened {path}")

    def log_foot(self, player_id: int, frame: int, foot: str,
                 court_x_m: float, court_y_m: float):
        """Buffer one foot detection for this frame."""
        foot_data = (round(court_x_m, 4), round(court_y_m, 4))
        (self._pending
             .setdefault(player_id, {})
             .setdefault(frame, {"left": None, "right": None})
             )[foot] = foot_data

    def flush_frame(self, player_id: int, frame: int):
        """Write one combined left+right row for this player+frame."""
        feet = self._pending.get(player_id, {}).pop(frame, None)
        if feet is None:
            return
        left  = feet["left"]  or _EMPTY_FOOT
        right = feet["right"] or _EMPTY_FOOT
        row   = (frame,) + tuple(left) + tuple(right)

        if self.fmt == "csv":
            if player_id not in self._csv_handles:
                self._open_csv(player_id)
            _, writer = self._csv_handles[player_id]
            writer.writerow(row)
        else:
            if player_id not in self._bin_buffers:
                self._bin_buffers[player_id] = []
                print(f"  CoordLogger: will save binary -> "
                      f"coords/player_{player_id}_{self._ts}.npy")
            self._bin_buffers[player_id].append(row)

    def close(self):
        """Flush remaining frames and close all files."""
        for pid, frames in self._pending.items():
            for fi, feet in frames.items():
                left  = feet["left"]  or _EMPTY_FOOT
                right = feet["right"] or _EMPTY_FOOT
                row   = (fi,) + tuple(left) + tuple(right)
                if self.fmt == "csv" and pid in self._csv_handles:
                    self._csv_handles[pid][1].writerow(row)
                elif self.fmt == "binary":
                    self._bin_buffers.setdefault(pid, []).append(row)
        for pid, (fh, _) in self._csv_handles.items():
            fh.close()
            print(f"  CoordLogger: closed CSV for player {pid}")
        for pid, rows in self._bin_buffers.items():
            if not rows:
                continue
            path = os.path.join(self.coord_dir, f"player_{pid}_{self._ts}.npy")
            arr  = np.array(rows, dtype=object)
            np.save(path, arr)
            print(f"  CoordLogger: saved {len(rows)} rows -> {path}")


# ============================================================================
# Calibration helpers  (unified for both ball-zone and player homographies)
# ============================================================================

def _reset_calibration() -> None:
    global _H, _H_inv, calib_pts, court_poly, court_margin
    global H_mat, H_inv_mat, net_line_pts
    if HOMOGRAPHY_FILE.exists():
        HOMOGRAPHY_FILE.unlink()
        print(f"🗑️  Deleted {HOMOGRAPHY_FILE}")
    with _calib_lock:
        _H = _H_inv = None
        _clicked_points.clear()
    calib_pts = []
    court_poly = court_margin = H_mat = H_inv_mat = net_line_pts = None
    _calib_done.clear()


def finalise_calibration(pts) -> None:
    """
    Compute both homographies from the 4 clicked corners:
      • Ball-zone homography  (_H / _H_inv)  — maps to COURT_PTS_M (W=6.10, H=6.71)
      • Player homography     (H_mat / H_inv_mat) — maps to COURT_REAL_PTS (L=6.71, W=6.10)
    """
    global _H, _H_inv, calib_pts, court_poly, court_margin
    global H_mat, H_inv_mat, net_line_pts

    src = np.array(pts, dtype=np.float32)

    # ── Ball-zone homography ──────────────────────────────────────────────────
    H_ball, _ = cv2.findHomography(src, COURT_PTS_M)
    with _calib_lock:
        _H     = H_ball
        _H_inv = np.linalg.inv(H_ball) if H_ball is not None else None

    # ── Player homography ─────────────────────────────────────────────────────
    H_full, _ = cv2.findHomography(src, COURT_REAL_PTS)
    H_mat     = H_full
    H_inv_mat = np.linalg.inv(H_full) if H_full is not None else None

    calib_pts  = pts
    court_poly = src.reshape(-1, 1, 2)

    baseline_px  = float(np.linalg.norm(src[1] - src[0]))
    net_px       = float(np.linalg.norm(src[2] - src[3]))
    px_per_m     = ((baseline_px + net_px) / 2.0) / COURT_REAL_LENGTH_M
    court_margin = PLAYER_MARGIN_M * px_per_m

    net_line_pts = (tuple(pts[3]), tuple(pts[2]))

    np.save(str(HOMOGRAPHY_FILE), H_ball)
    calib_str = " ".join(f"{p[0]},{p[1]}" for p in pts)
    with open("calib_points.txt", "w") as f:
        f.write(f"--calib \"{calib_str}\"\n# Points: BL BR TR TL\n")
        for i, p in enumerate(pts):
            f.write(f"# Point {i+1}: ({p[0]}, {p[1]})\n")

    print(f"  Calibration OK: baseline={baseline_px:.0f}px  net={net_px:.0f}px")
    print(f"  --calib \"{calib_str}\"")
    _stats["calibrated"] = True
    _calib_done.set()


# ── Ball-zone coordinate helpers ──────────────────────────────────────────────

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


# ── Player coordinate helpers  (playerfinal_fixed.py) ────────────────────────

def px_to_court_m(px, py):
    if H_mat is None:
        return None
    r = cv2.perspectiveTransform(
        np.array([[[float(px), float(py)]]], dtype=np.float32), H_mat)
    return float(r[0, 0, 0]), float(r[0, 0, 1])


def px_to_norm(px, py):
    m = px_to_court_m(px, py)
    if m is None:
        return None
    cx_m, cy_m = m
    return cx_m / COURT_REAL_LENGTH_M, cy_m / COURT_REAL_WIDTH_M


def on_court(px, py):
    if court_poly is None:
        return True
    return cv2.pointPolygonTest(
        court_poly, (float(px), float(py)), True) >= -court_margin


def player_on_court(bbox_inf, sw, sh):
    if court_poly is None:
        return True
    bx = ((bbox_inf[0] + bbox_inf[2]) / 2.0) * sw
    by = bbox_inf[3] * sh
    return cv2.pointPolygonTest(
        court_poly, (float(bx), float(by)), True) >= -court_margin


# ============================================================================
# Recording helpers  (deferred — starts after calibration)
# ============================================================================

def _start_recording(W: int, H: int, fps: float) -> None:
    global _writer, _csv_ball_f, _csv_ball_w, _rec_stop, _session_stamp

    _session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("recordings", exist_ok=True)
    os.makedirs(ARGS.coord_dir, exist_ok=True)

    if ARGS.save_video:
        mp4_path = ARGS.save_video
    else:
        mp4_path = f"recordings/session_{_session_stamp}.mp4"
    os.makedirs(os.path.dirname(os.path.abspath(mp4_path)) or ".", exist_ok=True)
    _writer = cv2.VideoWriter(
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

    # Also update the frame used by playerfinal's get_latest_frame()
    set_latest_frame(buf.tobytes())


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


# ── playerfinal-style frame accessor ─────────────────────────────────────────

def set_latest_frame(jpeg_bytes):
    global _latest_jpeg
    with _frame_lock:
        _latest_jpeg = jpeg_bytes


def get_latest_frame():
    with _frame_lock:
        return _latest_jpeg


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
  .pending{background:#333} .success{background:#0a3} .tracking{background:#046}
</style></head><body>
<h2>⬡ Court Calibration + Player Tracker</h2>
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
    fetch("/click",{method:"POST",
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
          st.className="tracking";
        },2000);
      }
    });
  };
  function reset(){
    fetch("/reset",{method:"POST"}).then(()=>{
      n=0; done=false;
      cnt.textContent="0";
      st.textContent="Waiting for calibration points…";
      st.className="pending";
    });
  }
</script></body></html>"""


@app.route("/")
def index():
    return _CALIB_HTML


@app.route("/click", methods=["POST"])
def click():
    d = request.get_json()
    x, y = int(d["x"]), int(d["y"])
    with _calib_lock:
        _clicked_points.append([x, y])
        count    = len(_clicked_points)
        pts_copy = list(_clicked_points)
    print(f"  Click {count}: ({x}, {y})")
    _stats["calib_count"] = count
    calibrated = False
    if count == 4:
        finalise_calibration(pts_copy)
        calibrated = True
    return {"ok": True, "count": count, "calibrated": calibrated}


@app.route("/reset", methods=["POST"])
def reset_calib():
    _reset_calibration()
    _stats.update({"calibrated": False, "calib_count": 0})
    print("  Calibration reset")
    return {"ok": True}


@app.route("/video_feed")
def video_feed():
    return Response(_generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stats")
def stats():
    return json.dumps(_stats), 200, {"Content-Type": "application/json"}


# ============================================================================
# ArUco  (playerfinal_fixed style)
# ============================================================================

ARUCO_DICT   = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
if hasattr(aruco, "DetectorParameters"):
    ARUCO_PARAMS = aruco.DetectorParameters()
else:
    ARUCO_PARAMS = aruco.DetectorParameters_create()
ARUCO_PARAMS.adaptiveThreshConstant = 10
ARUCO_PARAMS.minMarkerPerimeterRate = 0.03
ARUCO_PARAMS.errorCorrectionRate    = 0.6
aruco_detector = (aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)
                  if hasattr(aruco, "ArucoDetector") else None)


def detect_aruco(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if aruco_detector is not None:
        corners, ids, _ = aruco_detector.detectMarkers(gray)
    else:
        corners, ids, _ = aruco.detectMarkers(gray, ARUCO_DICT,
                                               parameters=ARUCO_PARAMS)
    result = {}
    if ids is None:
        return result
    for corner, mid in zip(corners, ids.flatten()):
        mid = int(mid)
        if mid not in MY_IDS:
            continue
        result[mid] = (int(corner[0][:, 0].mean()),
                       int(corner[0][:, 1].mean()))
    return result


# ============================================================================
# ArUco memory bank  (playerfinal_fixed style)
# ============================================================================

class ArucoMemoryBank:
    def __init__(self, memory_sec, fps):
        self.memory_frames = int(memory_sec * fps)
        self.bank = {}

    def update(self, hits, fi):
        for mid in self.bank:
            self.bank[mid]["live"] = False
        for mid, (cx, cy) in hits.items():
            self.bank[mid] = {"cx": cx, "cy": cy, "frame": fi, "live": True}

    def active(self, fi):
        return {mid: rec for mid, rec in self.bank.items()
                if (fi - rec["frame"]) <= self.memory_frames}

    def is_live(self, mid):
        return self.bank.get(mid, {}).get("live", False)


# ============================================================================
# Anchored IoU bridge  (playerfinal_fixed style)
# ============================================================================

class AnchoredTracker:
    def __init__(self, iou_t=0.35, max_gap_sec=2.0, fps=30.0):
        self.iou_t   = iou_t
        self.max_gap = int(max_gap_sec * fps)
        self.tracks  = {}

    def anchor(self, aruco_id, bbox, fi):
        self.tracks[aruco_id] = {"bbox": bbox, "last": fi}

    def query(self, bbox, fi, exclude):
        self.tracks = {s: t for s, t in self.tracks.items()
                       if fi - t["last"] <= self.max_gap}
        best_sc, best_id = -1, -1
        for aid, t in self.tracks.items():
            if aid in exclude:
                continue
            iou = _bbox_iou(bbox, t["bbox"])
            cdn = _bbox_cdn(bbox, t["bbox"])
            sc  = iou if iou >= self.iou_t else (0.4 - cdn if cdn < 0.30 else -1)
            if sc > best_sc:
                best_sc, best_id = sc, aid
        return best_id


# ============================================================================
# Player geometry helpers  (playerfinal_fixed.py)
# ============================================================================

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


def draw_dot(f, pt, c):
    cv2.circle(f, pt, DOT_R,   c, -1)
    cv2.circle(f, pt, DOT_R+1, (255, 255, 255), 1)


def pose_bboxes(kpts):
    out = []
    for kp in kpts:
        v = kp[:, 2] > 0.1
        out.append([kp[v, 0].min(), kp[v, 1].min(),
                    kp[v, 0].max(), kp[v, 1].max()] if v.any() else None)
    return out


def match_masks(pbboxes, sbboxes, masks, kpts, sw, sh):
    assign, used = [-1]*len(pbboxes), set()
    mh, mw = masks[0].shape
    for i, (pb, kp) in enumerate(zip(pbboxes, kpts)):
        if pb is None:
            continue
        v = kp[:, 2] > 0.1
        if not v.any():
            continue
        xs = np.clip((kp[v, 0]*sw).astype(np.int32), 0, mw-1)
        ys = np.clip((kp[v, 1]*sh).astype(np.int32), 0, mh-1)
        best, bj = -1, -1
        for j, m in enumerate(masks):
            if j in used:
                continue
            h = int(np.sum(m[ys, xs]))
            s = h if h > 0 else (_bbox_iou(pb, sbboxes[j])*0.5
                                  if sbboxes[j] else 0)
            if s > best:
                best, bj = s, j
        if bj >= 0 and best > 0:
            assign[i] = bj
            used.add(bj)
    return assign


def edge_point(mask, xy, side, W, H, fracs):
    fw, fh, ft = fracs
    ax, ay = int(xy[0]), int(xy[1])
    rw = max(20, int(W*fw)); rh = max(15, int(H*fh)); rt = max(2, int(H*ft))
    x1, x2 = max(0, ax-rw), min(W, ax+rw)
    y1, y2 = max(0, ay-rt), min(H, ay+rh)
    roi = mask[y1:y2, x1:x2]
    if not roi.size:
        return None
    ys, xs = np.where(roi > 0)
    if not len(xs):
        return None
    ex  = xs.max() if side == "right" else xs.min()
    ci  = np.abs(xs - ex) <= 2
    if not ci.any():
        return None
    b = np.argmin(np.abs(ys[ci] - roi.shape[0]*0.5))
    return (x1 + int(xs[ci][b]), y1 + int(ys[ci][b]))


def match_pose_to_aruco(kpts, active_markers, sw, sh,
                         max_dist=ARUCO_MATCH_DIST):
    aruco_ids = [-1] * len(kpts)
    centres   = []
    for kp in kpts:
        lh, rh = kp[11], kp[12]
        if lh[2] > 0.15 and rh[2] > 0.15:
            cx = ((lh[0]+rh[0])/2)*sw
            cy = ((lh[1]+rh[1])/2)*sh
        else:
            v  = kp[:, 2] > 0.1
            cx = float(kp[v, 0].mean()*sw) if v.any() else -9999
            cy = float(kp[v, 1].mean()*sh) if v.any() else -9999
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
        if dist > max_dist:
            break
        if pi in ap or mid in am:
            continue
        aruco_ids[pi] = mid
        ap.add(pi); am.add(mid)
    return aruco_ids, set(active_markers.keys()) - am


# ============================================================================
# EMA
# ============================================================================

class EMA:
    def __init__(self, a=EMA_ALPHA):
        self.a, self.s = a, {}

    def __call__(self, k, x, y):
        if k not in self.s:
            self.s[k] = (x, y)
        else:
            px, py    = self.s[k]
            self.s[k] = (self.a*x + (1-self.a)*px,
                         self.a*y + (1-self.a)*py)
        return self.s[k]


# ============================================================================
# Camera helpers  (Jetson / fallback)  — from pickleball_unified_1.py
# ============================================================================

def _restart_argus() -> bool:
    probe = subprocess.run(
        ["sudo", "-n", "systemctl", "is-active", "nvargus-daemon"],
        capture_output=True, timeout=4)
    if probe.returncode != 0 and b"password" in probe.stderr.lower():
        print("  [argus] sudo requires a password — skipping daemon restart.")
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


def open_camera() -> cv2.VideoCapture | None:
    if isinstance(CAM_SOURCE, int):
        print("  Trying nvarguscamerasrc…", end="", flush=True)
        cap = _try_gst_argus(CAM_SOURCE, ARGS.width, ARGS.height, ARGS.fps)
        if cap is not None:
            print(" live.")
            return cap
        print(" no frames.")
        if not ARGS.no_restart_argus:
            if _restart_argus():
                print("  Retrying nvarguscamerasrc after restart…", end="", flush=True)
                cap = _try_gst_argus(CAM_SOURCE, ARGS.width, ARGS.height, ARGS.fps)
                if cap is not None:
                    print(" live.")
                    return cap
                print(" still no frames.")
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


# ============================================================================
# Denoising helpers  — from pickleball_unified_1.py
# ============================================================================

def _sharpen(img: np.ndarray, amount: float = 0.6) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def _denoise_frame(frame: np.ndarray,
                   mode: str = "fast",
                   strength: int = 7) -> np.ndarray:
    if mode == "fast":
        ks  = max(3, strength | 1)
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
    if not (ARGS.denoise or force):
        return frame
    return _denoise_frame(frame,
                          mode=ARGS.denoise_mode,
                          strength=ARGS.denoise_strength)


# ============================================================================
# WASB helpers  — from pickleball_unified_1.py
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
# Unified HUD panel  (right side of frame)  — from pickleball_unified_1.py
# ============================================================================

def _draw_panel(display: np.ndarray, frame_w: int, frame_h: int,
                fi: int, trail_len: int,
                trajectories: dict) -> None:
    px0 = frame_w - PANEL_W - PANEL_PAD
    py0 = PANEL_PAD

    panel_roi = display[py0 : py0 + PANEL_H, px0 : px0 + PANEL_W]
    panel_roi[:] = (panel_roi.astype(np.int32) * 0.25).astype(np.uint8)

    cv2.rectangle(display,
                  (px0 - 1, py0 - 1),
                  (px0 + PANEL_W, py0 + PANEL_H),
                  (160, 160, 160), 1)

    _draw_ball_map(display, px0, py0, PANEL_W, BMAP_H, fi)

    div_y = py0 + BMAP_H + 3
    cv2.line(display, (px0, div_y), (px0 + PANEL_W, div_y), (80, 80, 80), 1)

    _draw_player_map(display, px0, py0 + BMAP_H + 6, PANEL_W, PMAP_H,
                     fi, trail_len, trajectories)


def _draw_ball_map(display: np.ndarray,
                   x0: int, y0: int, W: int, H: int, fi: int) -> None:
    roi = display[y0 : y0 + H, x0 : x0 + W]
    rh, rw = roi.shape[:2]

    IPAD    = 14
    LABEL_H = 18

    court_x0 = IPAD
    court_y0 = LABEL_H
    court_w  = rw - 2 * IPAD
    court_h  = rh - LABEL_H - IPAD

    total_y = COURT_H_M + NET_BUFFER

    def c2r(cx: float, cy: float) -> tuple[int, int]:
        cx = max(0.0, min(COURT_W_M,  cx))
        cy = max(0.0, min(total_y,    cy))
        rx = int(court_x0 + (cx / COURT_W_M) * court_w)
        ry = int(court_y0 + court_h - (cy / total_y) * court_h)
        return rx, ry

    cv2.putText(roi, "Ball Tracker", (IPAD, 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    with _calib_lock:
        has_H = _H is not None

    if has_H:
        net_ry = c2r(0, COURT_H_M)[1]
        oob_ry = c2r(0, total_y)[1]
        strip  = roi[oob_ry : net_ry, court_x0 : court_x0 + court_w]
        if strip.size > 0:
            strip[:] = np.clip(
                strip.astype(np.int32) + [0, 16, 16], 0, 255).astype(np.uint8)

        bl = c2r(0,          0);           br = c2r(COURT_W_M, 0)
        tr = c2r(COURT_W_M, COURT_H_M);   tl = c2r(0,         COURT_H_M)
        cv2.polylines(roi, [np.array([bl, br, tr, tl], np.int32)],
                      True, (140, 140, 140), 1, cv2.LINE_AA)
        cv2.line(roi, c2r(0, COURT_H_M), c2r(COURT_W_M, COURT_H_M),
                 (100, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(roi, "net", (court_x0, net_ry - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (100, 200, 255), 1, cv2.LINE_AA)
        cv2.line(roi, c2r(0, total_y), c2r(COURT_W_M, total_y),
                 (0, 80, 160), 1, cv2.LINE_AA)
        cv2.line(roi, c2r(COURT_W_M/2, 0), c2r(COURT_W_M/2, COURT_H_M),
                 (60, 60, 60), 1, cv2.LINE_AA)
        cv2.line(roi, c2r(0, 2.13), c2r(COURT_W_M, 2.13),
                 (60, 60, 60), 1, cv2.LINE_AA)

        pts_r: list[tuple[int, int]] = []
        pts_z: list[str]             = []
        for cx, cy, zone in _ball_trail:
            if zone == "uncalib":
                continue
            pts_r.append(c2r(cx, cy))
            pts_z.append(zone)

        z_pri = {"out": 2, "net_zone": 1, "in": 0}
        for i in range(1, len(pts_r)):
            dom = pts_z[i] if z_pri.get(pts_z[i], 0) >= z_pri.get(pts_z[i-1], 0) \
                  else pts_z[i-1]
            cv2.line(roi, pts_r[i-1], pts_r[i],
                     ZONE_COLORS.get(dom, (200, 200, 200)), 2, cv2.LINE_AA)
        if pts_r:
            cv2.circle(roi, pts_r[-1], 5,
                       ZONE_DOT_COLORS.get(pts_z[-1], (180, 180, 180)),
                       -1, cv2.LINE_AA)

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
                     fi: int, trail_len: int,
                     trajectories: dict) -> None:
    """Player positions minimap inside its allocated rectangle."""
    roi = display[y0 : y0 + H, x0 : x0 + W]
    rh, rw = roi.shape[:2]

    roi[:] = np.array([30, 55, 32], dtype=np.uint8)
    cv2.rectangle(roi, (0, 0), (rw-1, rh-1), (140, 140, 140), 1)

    IPAD    = 10
    net_y   = IPAD + 10

    cv2.putText(roi, "Players", (IPAD, 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(roi, (IPAD, net_y), (rw - IPAD, net_y),
             (220, 220, 220), 2, cv2.LINE_AA)
    cv2.putText(roi, "NET", (rw//2 - 12, net_y - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(roi, (rw//2, net_y), (rw//2, rh - IPAD),
             (70, 70, 70), 1, cv2.LINE_AA)

    court_top    = net_y
    court_bottom = rh - IPAD
    court_left   = IPAD
    court_right  = rw - IPAD

    def norm_to_roi(nx: float, ny: float) -> tuple[int, int]:
        rx = int(court_left  + np.clip(nx, 0, 1) * (court_right - court_left))
        ry = int(court_bottom - np.clip(ny, 0, 1) * (court_bottom - court_top))
        return rx, ry

    cut    = fi - trail_len
    any_pt = False
    for pid, feet in trajectories.items():
        p_col = PLAYER_COLORS.get(pid, (255, 255, 255))
        for side, pts_list in feet.items():
            if not pts_list:
                continue
            arr = np.asarray(pts_list, dtype=np.float32)
            rec = arr[arr[:, 0] >= cut]
            if not len(rec):
                continue
            any_pt  = True
            dot_col = CF if side == "left" else CR
            mapped  = [norm_to_roi(float(r[1]), float(r[2])) for r in rec]
            if len(mapped) >= 2:
                cv2.polylines(roi,
                              [np.array(mapped, np.int32).reshape(-1, 1, 2)],
                              False, dot_col, 2, cv2.LINE_AA)
            cv2.circle(roi, mapped[-1], 4, dot_col, -1, cv2.LINE_AA)
            cv2.putText(roi, PLAYER_SHORT.get(pid, "?"),
                        (mapped[-1][0] + 4, mapped[-1][1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, p_col, 1, cv2.LINE_AA)

    if not any_pt:
        cv2.putText(roi, "no player data", (IPAD + 8, rh//2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (100, 100, 180), 1, cv2.LINE_AA)

    cv2.circle(roi, (IPAD + 4, rh - 8), 3, PLAYER_COLORS[0], -1, cv2.LINE_AA)
    cv2.putText(roi, "P0", (IPAD + 10, rh - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, PLAYER_COLORS[0], 1, cv2.LINE_AA)
    cv2.circle(roi, (IPAD + 32, rh - 8), 3, PLAYER_COLORS[1], -1, cv2.LINE_AA)
    cv2.putText(roi, "P1", (IPAD + 38, rh - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, PLAYER_COLORS[1], 1, cv2.LINE_AA)


# ============================================================================
# Court overlay / HUD draw helpers  (unified)
# ============================================================================

def draw_court_overlay(display: np.ndarray) -> None:
    """Draw clicked calibration dots + green court boundary after calibration."""
    with _calib_lock:
        pts   = list(_clicked_points)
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


def draw_net_line(frame: np.ndarray) -> None:
    if net_line_pts is None:
        return
    pt1 = (int(net_line_pts[0][0]), int(net_line_pts[0][1]))
    pt2 = (int(net_line_pts[1][0]), int(net_line_pts[1][1]))
    cv2.line(frame, pt1, pt2, (255, 255, 255), 1, cv2.LINE_AA)
    mx = (pt1[0]+pt2[0])//2
    my = (pt1[1]+pt2[1])//2
    cv2.putText(frame, "NET", (mx-16, my-6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def draw_aruco_overlay(frame: np.ndarray, active_markers: dict,
                        bank: ArucoMemoryBank) -> None:
    for mid, rec in active_markers.items():
        col  = PLAYER_COLORS.get(mid, (255, 255, 255))
        live = bank.is_live(mid)
        cx, cy = rec["cx"], rec["cy"]
        cv2.circle(frame, (cx, cy), 16, col, 2 if live else 1)
        cv2.circle(frame, (cx, cy),  5, col, -1)
        lbl = PLAYER_LABELS.get(mid, f"P{mid}")
        if not live:
            lbl += "[M]"
        cv2.putText(frame, lbl, (cx+18, cy-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2)


def _annotate_ball(display: np.ndarray,
                   result: tuple[float, float, float] | None,
                   fps: float, fi: int,
                   heat_max: float) -> None:
    global _detect_count
    h, w = display.shape[:2]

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

        if cm:
            _ball_trail.append((cm[0], cm[1], zone))
        else:
            _ball_trail.append((px / w, py / h, "uncalib"))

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
    ids_str = " ".join(PLAYER_SHORT.get(i, "") for i in sorted(active_ids)) or "--"
    ts      = datetime.now().strftime("%H:%M:%S")
    txt = (f"F:{fi}  FPS:{fps:.1f}  Players:{ids_str}  "
           f"{ts}  http://localhost:{ARGS.port}")
    cv2.putText(display, txt, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 180, 220), 1)
    if _writer is not None:
        cv2.circle(display, (w - 24, h - 14), 6, (0, 0, 220), -1)
        cv2.putText(display, "REC", (w - 60, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 220), 1)


# ============================================================================
# Calibration camera loop  (Phase 1)
# ============================================================================

def _calibration_loop(cap) -> None:
    print(f"  Phase 1: open http://localhost:{ARGS.port}/ to calibrate.")
    while not _calib_done.is_set():
        ret, frame = cap.read()
        if not ret or _is_green_frame(frame):
            time.sleep(0.03)
            continue
        if not ARGS.no_calib_denoise:
            frame = _maybe_denoise(frame)
        draw_court_overlay(frame)
        with _calib_lock:
            n = len(_clicked_points)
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

    sw, sh    = W / INF_W, H / INF_H
    trail_len = int(TRAIL_SEC * fps)

    aruco_bank       = ArucoMemoryBank(ARUCO_MEMORY_SEC, fps)
    anchored_tracker = AnchoredTracker(fps=fps)
    ema              = EMA()
    trajectories:    dict[int, dict[str, list]] = {}
    log_data:        list = []
    c_masks, c_bboxes, last_seg = [], [], -SEG_EVERY
    fps_history = deque(maxlen=60)
    fi        = 0
    t0        = time.time()
    prev_time = time.time()
    fps_disp  = 0.0

    coord_logger = PlayerCoordLogger(ARGS.coord_dir, ARGS.coord_format)
    print(f"  CoordLogger: format={ARGS.coord_format}  dir={ARGS.coord_dir}/\n")

    LEGEND_ITEMS = [(CF, "L foot"), (CR, "R foot"),
                    (CW_L, "L wrist"), (CW_R, "R wrist")]

    # ------------------------------------------------------------------
    def _record_foot(sid: int, fs: str, px: int, py: int, fi: int) -> None:
        """Convert pixel → court metres, EMA-smooth, store in trajectory +
        PlayerCoordLogger, and optionally append to JSON log."""
        cm = px_to_court_m(px, py)
        if cm is None:
            return
        cx_m, cy_m = cm
        nx, ny = ema((sid, fs),
                     cx_m / COURT_REAL_LENGTH_M,
                     cy_m / COURT_REAL_WIDTH_M)
        if sid not in trajectories:
            trajectories[sid] = {"left": [], "right": []}
        trajectories[sid][fs].append((fi, nx, ny))
        coord_logger.log_foot(player_id=sid, frame=fi, foot=fs,
                               court_x_m=cx_m, court_y_m=cy_m)
        if ARGS.save_json:
            log_data.append({
                "frame": fi, "player": sid,
                "label": PLAYER_LABELS.get(sid, "?"),
                "foot": fs, "pixel_x": px, "pixel_y": py,
                "norm_x": round(nx, 4), "norm_y": round(ny, 4),
                "court_x_m": round(cx_m, 3), "court_y_m": round(cy_m, 3),
            })
    # ------------------------------------------------------------------

    print("  Phase 2: Tracking. Ctrl+C to stop.\n")

    try:
        with torch.no_grad():
            while True:
                ret, raw = cap.read()
                if not ret or _is_green_frame(raw):
                    time.sleep(0.03)
                    continue

                raw = _maybe_denoise(raw)
                fi += 1
                buf     = cv2.resize(raw, (INF_W, INF_H))
                display = raw.copy()

                # ── WASB ball inference ───────────────────────────────────
                with _infer_lock:
                    ball_result = detector.infer(raw)
                    hm          = _best_heatmap(detector)

                heat_max = (float(np.max(detector.last_output))
                            if detector.last_output is not None else 0.0)
                display = _make_heatmap_overlay(display, hm)

                # ── Court + net overlay ───────────────────────────────────
                draw_court_overlay(display)
                draw_net_line(display)

                # ── ArUco ─────────────────────────────────────────────────
                aruco_hits     = detect_aruco(display)
                aruco_bank.update(aruco_hits, fi)
                active_markers = aruco_bank.active(fi)

                # ── Pose inference ────────────────────────────────────────
                try:
                    pr = pose_model(buf, conf=CONF_POSE, device=device,
                                    half=half, verbose=False)[0]
                except Exception as e:
                    pr = None
                    print(f"[F{fi}] pose: {e}")

                active_ids: set[int] = set()
                seen_ids:   set[int] = set()

                if (pr is not None and pr.keypoints is not None
                        and len(pr.keypoints.data)):
                    kpts = pr.keypoints.data.cpu().numpy()

                    # ── Segmentation (every SEG_EVERY frames) ─────────────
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
                        except Exception as e:
                            print(f"[F{fi}] seg: {e}")

                    pb = pose_bboxes(kpts)
                    for _ci, _cb in enumerate(pb):
                        if _cb is not None and not player_on_court(_cb, sw, sh):
                            pb[_ci] = None

                    aruco_ids, _ = match_pose_to_aruco(kpts, active_markers, sw, sh)

                    claimed = set()
                    for i, aid in enumerate(aruco_ids):
                        if aid >= 0 and pb[i] is not None:
                            anchored_tracker.anchor(aid, pb[i], fi)
                            claimed.add(aid)

                    final_ids = list(aruco_ids)
                    for i, aid in enumerate(final_ids):
                        if aid >= 0 or pb[i] is None:
                            continue
                        bridged = anchored_tracker.query(pb[i], fi,
                                                          exclude=claimed)
                        if bridged >= 0:
                            final_ids[i] = bridged
                            claimed.add(bridged)

                    has_a  = any(kp[L_ANKLE][2] >= CONF_KP or
                                 kp[R_ANKLE][2] >= CONF_KP for kp in kpts)
                    assign = (match_masks(pb, c_bboxes, c_masks, kpts, sw, sh)
                              if (c_masks and has_a) else [-1]*len(kpts))

                    for i, kp in enumerate(kpts):
                        sid = final_ids[i]
                        if sid < 0 or sid not in MY_IDS:
                            continue
                        if len(seen_ids) >= 2 and sid not in seen_ids:
                            continue
                        seen_ids.add(sid)
                        active_ids.add(sid)

                        si    = assign[i]
                        col_p = PLAYER_COLORS.get(sid, (200, 200, 200))
                        if sid not in trajectories:
                            trajectories[sid] = {"left": [], "right": []}

                        ankles = [(L_ANKLE, "left",  CF),
                                  (R_ANKLE, "right", CR)]

                        if si < 0:
                            # No seg mask — use raw ankle keypoint
                            for ai, fs, col in ankles:
                                if kp[ai][2] < CONF_KP:
                                    continue
                                px2 = int(kp[ai][0]*sw)
                                py2 = int(kp[ai][1]*sh)
                                if not on_court(px2, py2):
                                    continue
                                draw_dot(display, (px2, py2), col)
                                _record_foot(sid, fs, px2, py2, fi)
                            lh = kp[11]
                            if lh[2] > 0.1:
                                cv2.putText(display, PLAYER_SHORT.get(sid, ""),
                                            (int(lh[0]*sw)+8, int(lh[1]*sh)-8),
                                            cv2.FONT_HERSHEY_SIMPLEX,
                                            0.55, col_p, 2)
                            continue

                        mask = c_masks[si]
                        aok  = {ai: (kp[ai][2] >= CONF_KP
                                     and on_court(kp[ai][0]*sw, kp[ai][1]*sh))
                                for ai, _, _ in ankles}

                        for ai, fs, col in ankles:
                            if not aok[ai]:
                                continue
                            pt = edge_point(mask,
                                            (kp[ai][0]*sw, kp[ai][1]*sh),
                                            fs, W, H, FOOT_ROI)
                            if pt is None:
                                continue
                            draw_dot(display, pt, col)
                            _record_foot(sid, fs, pt[0], pt[1], fi)

                        for wi, ws, wc in [(L_WRIST, "left",  CW_L),
                                           (R_WRIST, "right", CW_R)]:
                            if kp[wi][2] < CONF_KP:
                                continue
                            wx = int(np.clip(kp[wi][0]*sw, 0, W-1))
                            wy = int(np.clip(kp[wi][1]*sh, 0, H-1))
                            if not mask[wy, wx]:
                                continue
                            pt = edge_point(mask,
                                            (kp[wi][0]*sw, kp[wi][1]*sh),
                                            ws, W, H,
                                            (WRIST_ROI, WRIST_ROI, 0))
                            if pt:
                                draw_dot(display, pt, wc)

                        lh = kp[11]
                        if lh[2] > 0.1:
                            cv2.putText(display, PLAYER_SHORT.get(sid, ""),
                                        (int(lh[0]*sw)+8, int(lh[1]*sh)-8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_p, 2)

                    # Flush combined foot rows for each player seen this frame
                    for _sid in seen_ids:
                        coord_logger.flush_frame(_sid, fi)

                # ── ArUco overlay ─────────────────────────────────────────
                draw_aruco_overlay(display, active_markers, aruco_bank)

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
                _draw_panel(display, W, H, fi, trail_len, trajectories)

                # ── Status bar ────────────────────────────────────────────
                _draw_status_bar(display, fi, active_ids, fps_disp)

                # ── Publish ────────────────────────────────────────────────
                with _display_lock:
                    _latest_display = display.copy()
                _publish(display)

                # ── Log ball coords ────────────────────────────────────────
                _log_ball(curr - t0, fi, ball_result)

                # ── JSON stats update ──────────────────────────────────────
                _stats.update({
                    "fps": round(fps_disp, 1),
                    "frame": fi,
                    "aruco_live": [m for m in active_markers
                                   if aruco_bank.is_live(m)],
                    "players": list(active_markers.keys()),
                })

    except KeyboardInterrupt:
        print("\n  Ctrl+C — shutting down…")
    finally:
        if _rec_stop:
            _rec_stop.set()
        coord_logger.close()
        if _writer:
            _writer.release()
            print("  MP4 saved.")
        if _csv_ball_f:
            _csv_ball_f.close()
        cap.release()

    # ── Optional JSON export ──────────────────────────────────────────────────
    if ARGS.save_json and log_data:
        out_json = {
            "camera": "CAM1_NearSide",
            "players": {"P0": "cam-right", "P1": "cam-left"},
            "frame_log": log_data,
            "trajectories": {
                f"player_{pid}": {
                    "label": PLAYER_LABELS.get(pid, str(pid)),
                    "left_foot":  [(x, y) for _, x, y in t["left"]],
                    "right_foot": [(x, y) for _, x, y in t["right"]],
                }
                for pid, t in trajectories.items()
            },
        }
        with open(ARGS.save_json, "w") as f:
            json.dump(out_json, f, indent=2)
        print(f"  Saved → {ARGS.save_json}")


# ============================================================================
# Entry point
# ============================================================================

def main() -> None:
    _reset_calibration()

    cuda   = torch.cuda.is_available()
    device = "cuda:0" if cuda else "cpu"
    half   = cuda
    print(f"\n  Pickleball Merged  |  device: {device}\n")

    pose_model = YOLO(ARGS.pose_model)
    seg_model  = YOLO(ARGS.seg_model)
    if cuda:
        pose_model.to(device)
        seg_model.to(device)
    _dummy = np.zeros((INF_H, INF_W, 3), dtype=np.uint8)
    with torch.no_grad():
        for _ in range(2):
            pose_model(_dummy, device=device, half=half, verbose=False)
            seg_model (_dummy, device=device, half=half, verbose=False)
    print("  YOLO models ready.\n")

    detector = WASBDetector()

    video_path = ARGS.video_path
    if video_path:
        if not os.path.isfile(video_path):
            sys.exit(f"  ERROR: video file not found: {video_path}")
        print(f"  Source: video file → {video_path}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            sys.exit(f"  ERROR: cannot open video file: {video_path}")
    else:
        print("  Source: live camera")
        cap = open_camera()
        if cap is None or not cap.isOpened():
            sys.exit("  ERROR: Could not open camera.")

    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or ARGS.fps

    if isinstance(CAM_SOURCE, int) and not video_path:
        print("  AWB/AE settling…", end="", flush=True)
        t0 = time.time()
        while time.time() - t0 < 1.0:
            cap.read()
        print(" done.")

    print(f"  Stream : {W}×{H} @ {fps:.1f} fps")

    if ARGS.calib:
        try:
            pts = [list(map(int, p.split(",")))
                   for p in ARGS.calib.strip().split()]
            assert len(pts) == 4
            with _calib_lock:
                _clicked_points.extend(pts)
            finalise_calibration(pts)
            print("  --calib provided: skipping calibration UI.\n")
        except Exception as e:
            print(f"  WARNING: --calib failed ({e}). Opening calibration UI.")

    threading.Thread(
        target=lambda: app.run(
            host=ARGS.host, port=ARGS.port,
            threaded=True, debug=False, use_reloader=False),
        daemon=True,
    ).start()
    print(f"  Open http://localhost:{ARGS.port}/ to calibrate court corners.\n")

    if not _calib_done.is_set():
        if video_path:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        _calibration_loop(cap)
        if video_path:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    _start_recording(W, H, fps)
    rec_thread = threading.Thread(
        target=_recorder_worker, args=(fps,), daemon=True)
    rec_thread.start()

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


"""
pickleball_unified.py
=====================
Single consolidated tracker integrating:
  • WASB ball detector   (TensorRT inference, heatmap, zone tagging)
  • Player tracker       (YOLO pose + seg, ArUco anchoring, foot/wrist dots)
  • Court calibration    (4-corner homography — BL→BR→TR→TL click order)
  • Unified HUD          (ball zone-map + player minimap in one panel)
  • Deferred recording   (MP4 starts after calibration)

CALIBRATION CONVENTION  (per PDF spec + IPF standard)
------------------------------------------------------
  Click order  : BL → BR → TR → TL
  BL (0,0)     : baseline left   — origin
  BR           : baseline right
  TR           : NVZ / kitchen line right   (2.13 m from baseline)
  TL           : NVZ / kitchen line left

  The clicked rectangle represents the NEAR HALF from baseline → NVZ.
  The NET (6.71 m from baseline) is projected virtually using IPF dimensions:
    Baseline → NVZ  = 2.13 m
    NVZ → Net       = 4.58 m
    Baseline → Net  = 6.71 m  (COURT_H_M)

COORDINATE SYSTEMS
------------------
  BALL (court metres, 3-D aware):
    X  → right across baseline  0 … 6.10 m  (width, sideline to sideline)
    Y  ↑ baseline → net         0 … 6.71 m
    NOTE: The ball travels in 3-D space (arc, bounce, spin).  The court-metre
    coordinates are the 2-D projection of the detected pixel position through
    the homography, but the jump gate uses a relaxed 3× multiplier during
    carry/recovery to tolerate the true 3-D arc.  Side tolerance is also
    wider (0.50 m) to absorb perspective/barrel errors when the ball is high.
    Zone labels:
      "in"       0.0 ≤ y ≤ 2.13 m  (within NVZ / kitchen, near half)
      "net_zone" 2.13 < y ≤ 6.71 m (NVZ → net, in-flight zone)
      "out"      y  > 6.71 m        (beyond net — suppressed)

  PLAYER (court metres, 2-D floor projection):
    X  → right along baseline   0 … 6.71 m
    Y  ↑ baseline → net         0 … 6.10 m  (hard boundary = net line)
    BL → (0.00, 0.00)   BR → (6.71, 0.00)
    TR → (6.71, 6.10)   TL → (0.00, 6.10)
    Players move on the court surface; 2-D projection is accurate.
    Foot positions are filtered by _player_in_half_court (Y ≤ 6.10 m).

CSV OUTPUT  (one row per frame, single file per session)
---------------------------------------------------------
  frame, timestamp_s,
  ball_pixel_x, ball_pixel_y, ball_court_x_m, ball_court_y_m,
  ball_score, ball_zone,
  p0_left_px, p0_left_py, p0_left_x_m, p0_left_y_m,
  p0_right_px, p0_right_py, p0_right_x_m, p0_right_y_m,
  p0_median_px, p0_median_py, p0_median_x_m, p0_median_y_m,
  p1_left_px, p1_left_py, p1_left_x_m, p1_left_y_m,
  p1_right_px, p1_right_py, p1_right_x_m, p1_right_y_m,
  p1_median_px, p1_median_py, p1_median_x_m, p1_median_y_m

  Ball columns: only written on REAL detections (not carried/interpolated).
  Player columns: written every frame a foot is detected in the near half.
  Both share the same frame number — they are in sync.

SYNC DESIGN
-----------
  Both ball and player data are accumulated in UnifiedLogger._buf[frame].
  log_ball() and log_foot() write into the same dict keyed by frame.
  flush_frame() commits the complete row once per frame, after all tracking.
  Ball detection is occasional — player detection is continuous.
  BallTracker.carry bridges brief ball-miss frames for display but does NOT
  write carried positions to CSV, so the CSV is scientifically honest.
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

from vision.camera_capture import CameraCapture          # noqa: F401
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
    p.add_argument("--quality",          type=int,   default=80)
    p.add_argument("--pose-model",       default="yolov8n-pose.pt")
    p.add_argument("--seg-model",        default="yolov8n-seg.pt")
    p.add_argument("--calib",            default=None,
                   help='"x1,y1 x2,y2 x3,y3 x4,y4" BL BR TR TL')
    p.add_argument("--no-restart-argus", action="store_true")
    p.add_argument("--coord-dir",        default="coords")
    p.add_argument("--coord-format",     default="csv", choices=["csv", "binary"])
    p.add_argument("--save-video",       default=None)
    p.add_argument("--save-json",        default=None)
    p.add_argument("--denoise",          action="store_true", default=False)
    p.add_argument("--denoise-strength", type=int, default=7,
                   choices=[3, 5, 7, 9, 11])
    p.add_argument("--denoise-mode",     default="fast",
                   choices=["fast", "nlm", "bilateral", "combined"])
    p.add_argument("--no-calib-denoise", action="store_true")
    return p.parse_args()

ARGS = _parse_args()

try:
    CAM_SOURCE = int(ARGS.source)
except ValueError:
    CAM_SOURCE = ARGS.source


# ============================================================================
# IPF Court constants
# ============================================================================

# Width / depth of the near half-court
COURT_W_M           = 6.10   # baseline width (sideline to sideline)
COURT_H_M           = 6.71   # baseline → net
NVZ_LINE_M          = 2.13   # kitchen / non-volley zone from baseline
NVZ_TO_NET_M        = 4.58   # NVZ → net (= COURT_H_M - NVZ_LINE_M)
NET_BUFFER          = 0.60   # "net_zone" extends this far beyond net

# Player-tracker convention (matches COURT_REAL_PTS homography)
COURT_REAL_LENGTH_M = 6.71   # X axis: baseline left → right
COURT_REAL_WIDTH_M  = 6.10   # Y axis: baseline → net line (hard tracking boundary)
HALF_COURT_MAX_Y_M  = COURT_REAL_WIDTH_M   # 6.10 m

# ── Homography destination points ────────────────────────────────────────────
# Ball homography: clicked pts (BL BR TR TL) → full half-court metres
# NOTE: TR/TL are clicked on the NVZ line (2.13 m), but we want the homography
# to map the full region from baseline to net (6.71 m).
# We achieve this by mapping clicks to COURT_PTS_M where the "far" edge = net (6.71 m).
# Since the click is on the NVZ line, the court behind NVZ is virtually extended.
COURT_PTS_M = np.array([
    [0.00,       0.00    ],   # BL clicked → baseline left
    [COURT_W_M,  0.00    ],   # BR clicked → baseline right
    [COURT_W_M,  COURT_H_M],  # TR clicked on NVZ → mapped to net right (virtual)
    [0.00,       COURT_H_M],  # TL clicked on NVZ → mapped to net left  (virtual)
], dtype=np.float32)

# Player homography destination corners (BL BR TR TL → net line)
COURT_REAL_PTS = np.array([
    [0.0,                 0.0               ],  # BL baseline left
    [COURT_REAL_LENGTH_M, 0.0               ],  # BR baseline right
    [COURT_REAL_LENGTH_M, COURT_REAL_WIDTH_M],  # TR net right
    [0.0,                 COURT_REAL_WIDTH_M],  # TL net left
], dtype=np.float32)

HOMOGRAPHY_FILE = Path("court_homography.npy")

# Zone / player colours  (BGR)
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
PLAYER_COLORS = {0: (0, 220, 255), 1: (255, 180, 0)}
PLAYER_LABELS = {0: "P0·Right",    1: "P1·Left"}
PLAYER_SHORT  = {0: "P0",          1: "P1"}
CF   = (60,  80, 255)   # left foot
CR   = (255, 80,  60)   # right foot
CW_L = (0,  230, 120)   # left wrist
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

ARUCO_MEMORY_SEC  = 40.0
ARUCO_MATCH_DIST  = 150
MY_IDS            = {0, 1}
PLAYER_MEM_MAX_PX = 300
FOOT_MEDIAN_WIN   = 7

# Ball quality / continuity
BALL_MIN_SCORE    = 0.30   # minimum heatmap peak to accept a detection
BALL_MAX_JUMP_M   = 3.0    # max court-metre jump between accepted detections
                            # (raised from 1.0 to handle full half-court region)
BALL_CARRY_FRAMES = 6      # carry last position this many frames (display only)
BALL_EMA_ALPHA    = 0.65   # smoothing weight on accepted court position

# 3-D aware ball jump: ball travels in 3-D space — it can arc high and land far.
# When mid-carry (recovering from a miss) we give a 3× runway to re-acquire.
# Players are tracked in 2-D floor projection only.
BALL_MAX_JUMP_3D_MULTIPLIER = 3.0   # headroom during carry / recovery


# ============================================================================
# HUD layout
# ============================================================================

PANEL_W   = 240
PANEL_PAD = 12
BMAP_H    = 200
PMAP_H    = 130
PANEL_H   = BMAP_H + PMAP_H + 6


# ============================================================================
# Shared state
# ============================================================================

_jpeg_cv  = threading.Condition()
_jpeg_seq = 0
_latest_jpeg: bytes | None = None

_display_lock    = threading.Lock()
_latest_display: np.ndarray | None = None
_frame_lock      = threading.Lock()
_infer_lock      = threading.Lock()

_writer:         cv2.VideoWriter | None = None
_unified_logger: "UnifiedLogger | None" = None
_rec_stop:       threading.Event | None = None
_session_stamp:  str = ""

_ball_trail: deque[tuple[float, float, str]] = deque(maxlen=50)
_detect_count = 0

_calib_lock      = threading.Lock()
_clicked_points: list[list[int]] = []
_H:    np.ndarray | None = None
_H_inv: np.ndarray | None = None

calib_pts    = []
court_poly   = None
court_margin = None
H_mat        = None
H_inv_mat    = None
net_line_pts = None    # pixel coords of NVZ line (TL → TR) for overlay

_calib_done = threading.Event()

_stats = {
    "fps": 0.0, "frame": 0,
    "aruco_live": [], "players": [],
    "calibrated": False,
    "calib_count": 0,
}


# ============================================================================
# CSV field list
# ============================================================================

_UNIFIED_FIELDS = [
    "frame", "timestamp_s",
    # Ball
    "ball_pixel_x",   "ball_pixel_y",
    "ball_court_x_m", "ball_court_y_m",
    "ball_score",     "ball_zone",
    # Player 0 feet
    "p0_left_px",  "p0_left_py",  "p0_left_x_m",  "p0_left_y_m",
    "p0_right_px", "p0_right_py", "p0_right_x_m", "p0_right_y_m",
    # Player 0 median (centre between feet)
    "p0_median_px", "p0_median_py", "p0_median_x_m", "p0_median_y_m",
    # Player 1 feet
    "p1_left_px",  "p1_left_py",  "p1_left_x_m",  "p1_left_y_m",
    "p1_right_px", "p1_right_py", "p1_right_x_m", "p1_right_y_m",
    # Player 1 median
    "p1_median_px", "p1_median_py", "p1_median_x_m", "p1_median_y_m",
]


# ============================================================================
# Foot median buffer
# ============================================================================

class FootMedianBuffer:
    def __init__(self, win: int = FOOT_MEDIAN_WIN) -> None:
        self._win  = win
        self._bufs: dict[tuple, deque] = {}

    def push(self, pid: int, foot: str, px: int, py: int) -> tuple[int, int]:
        key = (pid, foot)
        if key not in self._bufs:
            self._bufs[key] = deque(maxlen=self._win)
        self._bufs[key].append((px, py))
        arr = np.array(self._bufs[key], dtype=np.float32)
        return int(np.median(arr[:, 0])), int(np.median(arr[:, 1]))


# ============================================================================
# Ball tracker  (score gate → jump gate → EMA → carry)
# ============================================================================

class BallTracker:
    """Quality filter + continuity bridge for WASB ball detections.

    Real detections (carried=False) are written to CSV.
    Carried positions (carried=True) are display-only — NOT logged to CSV.
    This keeps CSV ball data honest while keeping the on-screen trail smooth.
    """

    def __init__(self) -> None:
        self._last_court: tuple[float, float] | None = None
        self._last_pixel: tuple[float, float] | None = None
        self._carry_left: int  = 0
        self._smooth_x:   float | None = None
        self._smooth_y:   float | None = None

    def update(self, raw_result: tuple | None, frame_idx: int) -> dict | None:
        """Process one frame.

        raw_result : (pixel_x, pixel_y, score) in INF space, or None.
        Returns dict {pixel_x, pixel_y, court_x, court_y, score, carried}
        or None when no position at all.

        JUMP GATE — 3-D aware:
          The ball moves in 3-D space (it arcs), so the permissible court-plane
          jump is larger than for a player walking on the floor.  When the
          tracker is mid-carry or just recovering (carry_left > 0) we give an
          extra 3× runway so a re-acquiring detection after a high arc isn't
          wrongly discarded.

          Formula:
            recovering = self._carry_left < BALL_CARRY_FRAMES  (True mid/post carry)
            effective_max_jump = BALL_MAX_JUMP_M * 3.0 if recovering
                                 else BALL_MAX_JUMP_M
        """
        accepted_court: tuple[float, float] | None = None
        accepted_pixel: tuple[float, float] | None = None
        accepted_score: float = 0.0

        if raw_result is not None:
            rpx, rpy, rscore = raw_result
            if rscore >= BALL_MIN_SCORE:
                cm = _px_to_court(rpx, rpy)
                if cm is not None:
                    cx_m, cy_m = cm
                    if _ball_in_near_half(cx_m, cy_m):
                        jump_ok = True
                        if self._last_court is not None:
                            dist = ((cx_m - self._last_court[0]) ** 2 +
                                    (cy_m - self._last_court[1]) ** 2) ** 0.5
                            # 3-D aware adaptive jump gate:
                            # mid-carry or just-recovered → allow 3× larger jump
                            recovering = self._carry_left < BALL_CARRY_FRAMES
                            effective_max_jump = (BALL_MAX_JUMP_M * BALL_MAX_JUMP_3D_MULTIPLIER
                                                  if recovering else BALL_MAX_JUMP_M)
                            if dist > effective_max_jump:
                                jump_ok = False
                        if jump_ok:
                            accepted_court = (cx_m, cy_m)
                            accepted_pixel = (rpx, rpy)
                            accepted_score = rscore

        if accepted_court is not None:
            cx_m, cy_m = accepted_court
            if self._smooth_x is None:
                self._smooth_x, self._smooth_y = cx_m, cy_m
            else:
                self._smooth_x = BALL_EMA_ALPHA * cx_m + (1 - BALL_EMA_ALPHA) * self._smooth_x
                self._smooth_y = BALL_EMA_ALPHA * cy_m + (1 - BALL_EMA_ALPHA) * self._smooth_y
            self._last_court = (self._smooth_x, self._smooth_y)
            self._last_pixel = accepted_pixel
            self._carry_left = BALL_CARRY_FRAMES
            return dict(pixel_x=accepted_pixel[0], pixel_y=accepted_pixel[1],
                        court_x=self._smooth_x,   court_y=self._smooth_y,
                        score=accepted_score,      carried=False)

        if self._carry_left > 0 and self._last_court is not None:
            self._carry_left -= 1
            lpx, lpy = self._last_pixel
            return dict(pixel_x=lpx, pixel_y=lpy,
                        court_x=self._last_court[0], court_y=self._last_court[1],
                        score=0.0, carried=True)

        return None


# ============================================================================
# Persistent identity bank
# ============================================================================

class PersistentIdentityBank:
    def __init__(self) -> None:
        self._db: dict[int, dict] = {}

    def update(self, marker_id: int, cx: int, cy: int,
               bbox=None, norm_pos: tuple | None = None, frame: int = 0) -> None:
        rec = self._db.setdefault(marker_id, {})
        rec.update(cx=cx, cy=cy, frame=frame, live=True)
        if bbox is not None:
            rec["bbox"] = bbox
        if norm_pos is not None:
            rec["norm"] = norm_pos

    def mark_all_not_live(self) -> None:
        for rec in self._db.values():
            rec["live"] = False

    def get(self, marker_id: int) -> dict | None:
        return self._db.get(marker_id)


# ============================================================================
# Player centroid memory  (fallback when ArUco + IoU both fail)
# ============================================================================

class PlayerMemory:
    def __init__(self, memory_sec: float, fps: float) -> None:
        self.memory_frames = int(memory_sec * fps)
        self._db: dict[int, dict] = {}

    def update(self, pid: int, cx_px: float, cy_px: float, fi: int) -> None:
        self._db[pid] = {"cx": cx_px, "cy": cy_px, "frame": fi}

    def find(self, cx_px: float, cy_px: float, fi: int,
             exclude: set, max_dist: float = PLAYER_MEM_MAX_PX) -> int:
        best_dist, best_pid = float("inf"), -1
        for pid, rec in self._db.items():
            if pid in exclude:
                continue
            if fi - rec["frame"] > self.memory_frames:
                continue
            d = ((cx_px - rec["cx"]) ** 2 + (cy_px - rec["cy"]) ** 2) ** 0.5
            if d < best_dist:
                best_dist, best_pid = d, pid
        return best_pid if best_dist <= max_dist else -1


# ============================================================================
# Unified CSV logger  (one row per frame, ball + players in sync)
# ============================================================================

class UnifiedLogger:
    """One CSV per session, one row per frame.

    log_ball() and log_foot() both write into _buf[frame].
    flush_frame() is called once per frame after all tracking, committing
    the complete row — so ball and player data are always aligned by frame.

    Ball CSV policy: only real detections (carried=False) are logged.
    Player CSV policy: written every frame a foot clears the court gate.
    """

    def __init__(self, coord_dir: str, stamp: str) -> None:
        os.makedirs(coord_dir, exist_ok=True)
        self.path    = os.path.join(coord_dir, f"unified_{stamp}.csv")
        self._fh     = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=_UNIFIED_FIELDS)
        self._writer.writeheader()
        self._buf:  dict[int, dict] = {}
        self._feet: dict[int, dict[int, dict[str, tuple]]] = {}
        print(f"  UnifiedLogger → {self.path}")

    def _row(self, frame: int) -> dict:
        return self._buf.setdefault(
            frame, {f: "" for f in _UNIFIED_FIELDS} | {"frame": frame})

    def log_ball(self, frame: int, ts: float, ball: dict | None) -> None:
        """Write ball detection.  carried positions are skipped (CSV policy)."""
        row = self._row(frame)
        row["timestamp_s"] = f"{ts:.4f}"
        if ball is not None and not ball["carried"]:
            row["ball_pixel_x"]   = int(ball["pixel_x"])
            row["ball_pixel_y"]   = int(ball["pixel_y"])
            row["ball_court_x_m"] = f"{ball['court_x']:.4f}"
            row["ball_court_y_m"] = f"{ball['court_y']:.4f}"
            row["ball_score"]     = f"{ball['score']:.4f}"
            row["ball_zone"]      = _classify_zone(ball["court_y"])

    def log_foot(self, pid: int, frame: int, foot: str,
                 med_px: int, med_py: int,
                 player_x_m: float, player_y_m: float) -> None:
        """Write player foot position and recompute the per-player median."""
        row = self._row(frame)
        row[f"p{pid}_{foot}_px"]  = med_px
        row[f"p{pid}_{foot}_py"]  = med_py
        row[f"p{pid}_{foot}_x_m"] = f"{player_x_m:.4f}"
        row[f"p{pid}_{foot}_y_m"] = f"{player_y_m:.4f}"

        # Update foot cache and recompute player centre (median of available feet)
        pid_feet = self._feet.setdefault(frame, {}).setdefault(pid, {})
        pid_feet[foot] = (med_px, med_py, player_x_m, player_y_m)
        vals = list(pid_feet.values())
        row[f"p{pid}_median_px"]  = int(np.median([v[0] for v in vals]))
        row[f"p{pid}_median_py"]  = int(np.median([v[1] for v in vals]))
        row[f"p{pid}_median_x_m"] = f"{float(np.median([v[2] for v in vals])):.4f}"
        row[f"p{pid}_median_y_m"] = f"{float(np.median([v[3] for v in vals])):.4f}"

    def flush_frame(self, frame: int) -> None:
        """Commit the pending row to disk (call once per frame)."""
        row = self._buf.pop(frame, {f: "" for f in _UNIFIED_FIELDS} | {"frame": frame})
        self._writer.writerow(row)
        self._fh.flush()
        self._feet.pop(frame, None)

    def close(self) -> None:
        for frame in sorted(self._buf):
            self._writer.writerow(self._buf[frame])
        self._buf.clear()
        self._feet.clear()
        self._fh.close()
        print(f"  UnifiedLogger: closed → {self.path}")


# ============================================================================
# Calibration helpers
# ============================================================================

def _reset_calibration() -> None:
    global _H, _H_inv, calib_pts, court_poly, court_margin
    global H_mat, H_inv_mat, net_line_pts
    if HOMOGRAPHY_FILE.exists():
        HOMOGRAPHY_FILE.unlink()
    with _calib_lock:
        _H = _H_inv = None
        _clicked_points.clear()
    calib_pts = []
    court_poly = court_margin = H_mat = H_inv_mat = net_line_pts = None
    _calib_done.clear()


def finalise_calibration(pts) -> None:
    """Compute both homographies from 4 clicked corners (BL BR TR TL).

    CLICK CONVENTION (per PDF spec):
      BL = baseline left   BR = baseline right
      TR = NVZ line right  TL = NVZ line left

    HOMOGRAPHY MAPPING:
      Ball-zone: clicks → COURT_PTS_M   (virtually extends NVZ click to net)
        BL → (0, 0)          BR → (6.10, 0)
        TR → (6.10, 6.71)    TL → (0, 6.71)   ← NVZ click maps to NET coords

      Player: clicks → COURT_REAL_PTS
        BL → (0, 0)          BR → (6.71, 0)
        TR → (6.71, 6.10)    TL → (0, 6.10)

    The ball homography maps the NVZ click to the NET position (6.71 m),
    making the virtual net extension automatic and removing the old bug where
    TR/TL were mistakenly treated as net corners in the coordinate labels.

    net_line_pts stores the pixel positions of the actual net line, computed
    by back-projecting (0, 6.71) and (6.10, 6.71) through the inverse
    ball homography — used for the on-screen NET overlay.
    """
    global _H, _H_inv, calib_pts, court_poly, court_margin
    global H_mat, H_inv_mat, net_line_pts

    src = np.array(pts, dtype=np.float32)

    # Ball-zone homography (NVZ clicks → virtual net at 6.71 m)
    H_ball, _ = cv2.findHomography(src, COURT_PTS_M)
    with _calib_lock:
        _H     = H_ball
        _H_inv = np.linalg.inv(H_ball) if H_ball is not None else None

    # Player homography
    H_full, _ = cv2.findHomography(src, COURT_REAL_PTS)
    H_mat     = H_full
    H_inv_mat = np.linalg.inv(H_full) if H_full is not None else None

    calib_pts  = pts
    court_poly = src.reshape(-1, 1, 2)

    baseline_px  = float(np.linalg.norm(src[1] - src[0]))
    nvz_px       = float(np.linalg.norm(src[2] - src[3]))
    px_per_m     = ((baseline_px + nvz_px) / 2.0) / COURT_REAL_LENGTH_M
    court_margin = PLAYER_MARGIN_M * px_per_m

    # Compute virtual NET pixel positions by back-projecting from court metres
    # Net sits at Y = COURT_H_M (6.71 m) in ball-zone coords (0 … 6.10 m wide)
    if _H_inv is not None:
        net_l_court = np.array([[[0.0,       COURT_H_M]]], dtype=np.float32)
        net_r_court = np.array([[[COURT_W_M, COURT_H_M]]], dtype=np.float32)
        nl_px = cv2.perspectiveTransform(net_l_court, _H_inv)[0, 0]
        nr_px = cv2.perspectiveTransform(net_r_court, _H_inv)[0, 0]
        net_line_pts = ((int(nl_px[0]), int(nl_px[1])),
                        (int(nr_px[0]), int(nr_px[1])))
    else:
        net_line_pts = None

    np.save(str(HOMOGRAPHY_FILE), H_ball)
    calib_str = " ".join(f"{p[0]},{p[1]}" for p in pts)
    with open("calib_points.txt", "w") as f:
        f.write(f'--calib "{calib_str}"\n# BL BR TR(NVZ) TL(NVZ)\n')
        for i, p in enumerate(pts):
            f.write(f"# Point {i+1}: ({p[0]}, {p[1]})\n")

    print(f"  Calibration OK: baseline={baseline_px:.0f}px  nvz_line={nvz_px:.0f}px")
    print(f'  --calib "{calib_str}"')
    _stats["calibrated"] = True
    _calib_done.set()


# ── Coordinate helpers ────────────────────────────────────────────────────────

def _px_to_court(px: float, py: float) -> tuple[float, float] | None:
    """Map pixel → ball-zone court metres (X, Y)."""
    with _calib_lock:
        H = _H
    if H is None:
        return None
    out = cv2.perspectiveTransform(np.array([[[px, py]]], dtype=np.float32), H)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def _classify_zone(cy: float) -> str:
    """Ball zone from court Y (baseline=0, net=6.71 m).

    Zones:
      "in"        0.0 ≤ y ≤ 2.13 m   within NVZ / kitchen
      "net_zone"  2.13 < y ≤ 6.71 m  NVZ → net (in-flight)
      "out"       y > 6.71 m           beyond net — suppressed
    """
    if cy > COURT_H_M:
        return "out"
    if cy > NVZ_LINE_M:
        return "net_zone"
    return "in"


def _ball_in_near_half(cx: float, cy: float) -> bool:
    """True if ball is within the trackable near half (baseline → net + buffer).

    Ball moves in 3-D space — it can drift slightly outside the 2-D court
    projection when arcing (spin, camera angle, barrel distortion).  We keep
    a generous side tolerance (0.50 m) and use NET_BUFFER beyond the net so
    a ball just past the net is still accepted before it exits the frame.
    Player positions use 2-D floor projection only and have their own gate
    (_player_in_half_court).
    """
    SIDE_TOL = 0.50   # wider than before to cope with 3-D arc projection error
    return (-SIDE_TOL <= cx <= COURT_W_M + SIDE_TOL and
            0.0 <= cy <= COURT_H_M + NET_BUFFER)


def px_to_court_m(px, py):
    """Map pixel → player-tracker court metres (x_m, y_m)."""
    if H_mat is None:
        return None
    r = cv2.perspectiveTransform(
        np.array([[[float(px), float(py)]]], dtype=np.float32), H_mat)
    return float(r[0, 0, 0]), float(r[0, 0, 1])


def px_to_norm(px, py):
    m = px_to_court_m(px, py)
    if m is None:
        return None
    return m[0] / COURT_REAL_LENGTH_M, m[1] / COURT_REAL_WIDTH_M


def on_court(px, py):
    if court_poly is None:
        return True
    return cv2.pointPolygonTest(court_poly, (float(px), float(py)), True) >= -court_margin


def _player_in_half_court(px: float, py: float) -> bool:
    """True if pixel maps within near half-court (Y ≤ HALF_COURT_MAX_Y_M = 6.10 m)."""
    cm = px_to_court_m(px, py)
    if cm is None:
        return True   # no homography yet — let through
    cx_m, cy_m = cm
    return (0.0 <= cx_m <= COURT_REAL_LENGTH_M and
            0.0 <= cy_m <= HALF_COURT_MAX_Y_M)


# ============================================================================
# Recording helpers
# ============================================================================

def _start_recording(W: int, H: int, fps: float) -> UnifiedLogger:
    global _writer, _unified_logger, _rec_stop, _session_stamp
    _session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("recordings", exist_ok=True)
    os.makedirs(ARGS.coord_dir, exist_ok=True)
    mp4_path = ARGS.save_video or f"recordings/session_{_session_stamp}.mp4"
    os.makedirs(os.path.dirname(os.path.abspath(mp4_path)) or ".", exist_ok=True)
    _writer = cv2.VideoWriter(
        mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    print(f"  Recording → {mp4_path}")
    logger = UnifiedLogger(ARGS.coord_dir, _session_stamp)
    _unified_logger = logger
    _rec_stop = threading.Event()
    return logger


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
    with _frame_lock:
        _latest_jpeg = buf.tobytes()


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
  .corner{color:#ff0;font-weight:bold}
  button{background:#c33;color:#fff;border:none;padding:9px 18px;
         border-radius:5px;cursor:pointer;margin:4px}
  button:hover{background:#e44}
  #status{margin-top:10px;padding:9px;border-radius:5px}
  .pending{background:#333} .success{background:#0a3} .tracking{background:#046}
  .note{color:#aaa;font-size:0.85em;margin-top:8px}
  /* Court diagram */
  .diagram-wrap{display:flex;align-items:flex-start;gap:18px;flex-wrap:wrap}
  svg.court-diagram{background:#1e3a1e;border-radius:6px;border:1px solid #3a6a3a}
  .diagram-legend{font-size:0.82em;color:#ccc;line-height:1.8}
  .diagram-legend b{color:#ff0}
</style></head><body>
<h2>⬡ Pickleball Half-Court Calibration</h2>
<div class="info">
  <div class="diagram-wrap">
    <!-- SVG half-court top-view (camera looks toward net) -->
    <svg class="court-diagram" width="220" height="190" viewBox="0 0 220 190">
      <!-- Court area -->
      <rect x="20" y="30" width="180" height="130" fill="#2d5a2d" stroke="#aaa" stroke-width="1.5"/>
      <!-- NVZ line (2.13 m from baseline) -->
      <line x1="20" y1="85" x2="200" y2="85" stroke="#4f4" stroke-width="2" stroke-dasharray="6,3"/>
      <text x="205" y="89" fill="#4f4" font-size="9">NVZ</text>
      <!-- Net (virtual, 6.71 m) -->
      <line x1="20" y1="30" x2="200" y2="30" stroke="#8af" stroke-width="2"/>
      <text x="205" y="33" fill="#8af" font-size="9">NET</text>
      <!-- Baseline -->
      <line x1="20" y1="160" x2="200" y2="160" stroke="#fa0" stroke-width="2"/>
      <text x="54" y="178" fill="#fa0" font-size="9">BASELINE (you click here + NVZ)</text>
      <!-- Centre line -->
      <line x1="110" y1="30" x2="110" y2="160" stroke="#555" stroke-width="1" stroke-dasharray="4,4"/>
      <!-- Click points -->
      <!-- BL -->
      <circle cx="20" cy="160" r="7" fill="#f00" stroke="#fff" stroke-width="1.5"/>
      <text x="2" y="158" fill="#ff4" font-size="10" font-weight="bold">1</text>
      <text x="2" y="172" fill="#ff4" font-size="8">BL</text>
      <!-- BR -->
      <circle cx="200" cy="160" r="7" fill="#f00" stroke="#fff" stroke-width="1.5"/>
      <text x="205" y="158" fill="#ff4" font-size="10" font-weight="bold">2</text>
      <text x="205" y="172" fill="#ff4" font-size="8">BR</text>
      <!-- TR (NVZ right) -->
      <circle cx="200" cy="85" r="7" fill="#f80" stroke="#fff" stroke-width="1.5"/>
      <text x="205" y="83" fill="#ff4" font-size="10" font-weight="bold">3</text>
      <text x="205" y="96" fill="#ff4" font-size="8">TR</text>
      <!-- TL (NVZ left) -->
      <circle cx="20" cy="85" r="7" fill="#f80" stroke="#fff" stroke-width="1.5"/>
      <text x="2" y="83" fill="#ff4" font-size="10" font-weight="bold">4</text>
      <text x="2" y="96" fill="#ff4" font-size="8">TL</text>
      <!-- labels -->
      <text x="85" y="100" fill="#4f4" font-size="8">NVZ / Kitchen</text>
      <text x="68" y="130" fill="#ccc" font-size="8">Near half-court</text>
      <text x="55" y="20" fill="#8af" font-size="8">(virtual — not clicked)</text>
    </svg>
    <div class="diagram-legend">
      <b>Click order — 4 points only:</b><br>
      <b>1</b> BL — Baseline · Left sideline<br>
      <b>2</b> BR — Baseline · Right sideline<br>
      <b>3</b> TR — <b>NVZ/Kitchen line · Right sideline</b><br>
      <b>4</b> TL — <b>NVZ/Kitchen line · Left sideline</b><br><br>
      <span style="color:#8af">NET (6.71 m)</span> is computed automatically.<br>
      <span style="color:#4f4">NVZ (2.13 m)</span> is what you click.<br><br>
      <span style="color:#fa8">⚠ Ball uses 3-D tracking</span> — the arc<br>
      over the net is handled automatically.<br>
      Player feet use 2-D floor projection.
    </div>
  </div>
  <br>Points clicked: <span id="cnt">0</span>/4<br><br>
  <button onclick="reset()">Reset</button>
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
        setTimeout(()=>{st.textContent="⬡ Live";st.className="tracking";},2000);
      }
    });
  };
  function reset(){
    fetch("/reset",{method:"POST"}).then(()=>{
      n=0;done=false;cnt.textContent="0";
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
    return Response(_generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stats")
def stats():
    return json.dumps(_stats), 200, {"Content-Type": "application/json"}


# ============================================================================
# ArUco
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
        corners, ids, _ = aruco.detectMarkers(gray, ARUCO_DICT, parameters=ARUCO_PARAMS)
    result = {}
    if ids is None:
        return result
    for corner, mid in zip(corners, ids.flatten()):
        mid = int(mid)
        if mid not in MY_IDS:
            continue
        result[mid] = (int(corner[0][:, 0].mean()), int(corner[0][:, 1].mean()))
    return result


class ArucoMemoryBank:
    def __init__(self, memory_sec: float, fps: float) -> None:
        self.memory_frames = int(memory_sec * fps)
        self.bank: dict[int, dict] = {}

    def update(self, hits: dict, fi: int) -> None:
        for mid in self.bank:
            self.bank[mid]["live"] = False
        for mid, (cx, cy) in hits.items():
            self.bank[mid] = {"cx": cx, "cy": cy, "frame": fi, "live": True}

    def active(self, fi: int) -> dict:
        return {mid: rec for mid, rec in self.bank.items()
                if (fi - rec["frame"]) <= self.memory_frames}

    def is_live(self, mid: int) -> bool:
        return self.bank.get(mid, {}).get("live", False)


class AnchoredTracker:
    """IoU + centroid distance bridge for identity continuity."""

    PIX_CDN_MAX = 250

    def __init__(self, iou_t: float = 0.25,
                 max_gap_sec: float = 40.0, fps: float = 30.0) -> None:
        self.iou_t   = iou_t
        self.max_gap = int(max_gap_sec * fps)
        self.tracks: dict[int, dict] = {}

    def anchor(self, aruco_id: int, bbox_px, fi: int) -> None:
        self.tracks[aruco_id] = {"bbox": list(bbox_px), "last": fi}

    def query(self, bbox_px, fi: int, exclude: set) -> int:
        self.tracks = {s: t for s, t in self.tracks.items()
                       if fi - t["last"] <= self.max_gap}
        best_sc, best_id = -1, -1
        nc_x = (bbox_px[0] + bbox_px[2]) / 2
        nc_y = (bbox_px[1] + bbox_px[3]) / 2
        for aid, t in self.tracks.items():
            if aid in exclude:
                continue
            tb       = t["bbox"]
            iou      = _bbox_iou(bbox_px, tb)
            cdn      = _bbox_cdn(bbox_px, tb)
            tc_x     = (tb[0] + tb[2]) / 2
            tc_y     = (tb[1] + tb[3]) / 2
            pix_dist = ((nc_x - tc_x) ** 2 + (nc_y - tc_y) ** 2) ** 0.5
            if iou >= self.iou_t:
                sc = iou
            elif cdn < 0.30:
                sc = 0.4 - cdn
            elif pix_dist <= self.PIX_CDN_MAX:
                sc = 0.1 - pix_dist / 10000.0
            else:
                sc = -1
            if sc > best_sc:
                best_sc, best_id = sc, aid
        return best_id


# ============================================================================
# Player geometry helpers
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
    """Match pose bboxes to segmentation masks.

    Masks are at full-res (W×H).  Keypoints are normalised [0,1] relative
    to INF space; scale by (sw, sh) to convert to full-res pixel coords
    before mask lookup.
    """
    if not masks:
        return [-1] * len(pbboxes)
    assign, used = [-1] * len(pbboxes), set()
    mh, mw = masks[0].shape
    for i, (pb, kp) in enumerate(zip(pbboxes, kpts)):
        if pb is None:
            continue
        v = kp[:, 2] > 0.1
        if not v.any():
            continue
        xs = np.clip((kp[v, 0] * sw).astype(np.int32), 0, mw - 1)
        ys = np.clip((kp[v, 1] * sh).astype(np.int32), 0, mh - 1)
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


def edge_point(mask, xy, side, W, H, fracs):
    """Find extreme foot/wrist pixel in mask (full-res).

    mask : full-res uint8 mask.  xy : full-res (px, py).
    """
    fw, fh, ft = fracs
    ax, ay = int(xy[0]), int(xy[1])
    rw = max(20, int(W * fw))
    rh = max(15, int(H * fh))
    rt = max(2,  int(H * ft))
    x1, x2 = max(0, ax - rw), min(W, ax + rw)
    y1, y2 = max(0, ay - rt), min(H, ay + rh)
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
    b = np.argmin(np.abs(ys[ci] - roi.shape[0] * 0.5))
    return (x1 + int(xs[ci][b]), y1 + int(ys[ci][b]))


def match_pose_to_aruco(kpts, active_markers, sw, sh,
                         max_dist=ARUCO_MATCH_DIST):
    """Match pose keypoints to ArUco markers by hip-centre distance (full-res px)."""
    aruco_ids = [-1] * len(kpts)
    centres   = []
    for kp in kpts:
        lh, rh = kp[11], kp[12]
        if lh[2] > 0.15 and rh[2] > 0.15:
            cx = ((lh[0] + rh[0]) / 2) * sw
            cy = ((lh[1] + rh[1]) / 2) * sh
        else:
            v  = kp[:, 2] > 0.1
            cx = float(kp[v, 0].mean() * sw) if v.any() else -9999
            cy = float(kp[v, 1].mean() * sh) if v.any() else -9999
        centres.append((cx, cy))
    pairs = []
    for i, (pcx, pcy) in enumerate(centres):
        if pcx < 0:
            continue
        for mid, rec in active_markers.items():
            d = ((pcx - rec["cx"]) ** 2 + (pcy - rec["cy"]) ** 2) ** 0.5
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


class EMA:
    def __init__(self, a: float = EMA_ALPHA) -> None:
        self.a, self.s = a, {}

    def __call__(self, k, x: float, y: float) -> tuple[float, float]:
        if k not in self.s:
            self.s[k] = (x, y)
        else:
            px, py    = self.s[k]
            self.s[k] = (self.a * x + (1 - self.a) * px,
                         self.a * y + (1 - self.a) * py)
        return self.s[k]


# ============================================================================
# Camera helpers
# ============================================================================

def _restart_argus() -> bool:
    probe = subprocess.run(
        ["sudo", "-n", "systemctl", "is-active", "nvargus-daemon"],
        capture_output=True, timeout=4)
    if probe.returncode != 0 and b"password" in probe.stderr.lower():
        print("  [argus] sudo requires a password — skipping.")
        return False
    try:
        subprocess.run(
            ["sudo", "-n", "systemctl", "restart", "nvargus-daemon"],
            check=True, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        return True
    except Exception as e:
        print(f"  [argus] restart failed ({e})")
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
        cap = _try_gst_argus(CAM_SOURCE, ARGS.width, ARGS.height, ARGS.fps)
        if cap is not None:
            return cap
        if not ARGS.no_restart_argus and _restart_argus():
            cap = _try_gst_argus(CAM_SOURCE, ARGS.width, ARGS.height, ARGS.fps)
            if cap is not None:
                return cap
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
# Denoising
# ============================================================================

def _sharpen(img: np.ndarray, amount: float = 0.6) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def _denoise_frame(frame: np.ndarray, mode: str = "fast", strength: int = 7) -> np.ndarray:
    if mode == "fast":
        ks = max(3, strength | 1)
        return _sharpen(cv2.GaussianBlur(frame, (ks, ks), 0), 0.5)
    elif mode == "bilateral":
        sc = 10 + strength * 5
        return _sharpen(cv2.bilateralFilter(frame, d=9, sigmaColor=sc, sigmaSpace=sc), 0.45)
    elif mode == "nlm":
        h = max(3, strength)
        return _sharpen(cv2.fastNlMeansDenoisingColored(frame, None, h, h, 7, 21), 0.35)
    elif mode == "combined":
        sc  = 10 + strength * 4
        bil = cv2.bilateralFilter(frame, d=7, sigmaColor=sc, sigmaSpace=sc)
        h   = max(3, strength - 2)
        return _sharpen(cv2.fastNlMeansDenoisingColored(bil, None, h, h, 7, 21), 0.3)
    return frame


def _maybe_denoise(frame: np.ndarray) -> np.ndarray:
    if not ARGS.denoise:
        return frame
    return _denoise_frame(frame, mode=ARGS.denoise_mode, strength=ARGS.denoise_strength)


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


def _make_heatmap_overlay(frame: np.ndarray, hm: np.ndarray | None) -> np.ndarray:
    if hm is None:
        return frame
    small = cv2.GaussianBlur(np.clip(hm * 255.0, 0, 255).astype(np.uint8), (9, 9), 0)
    color = cv2.resize(cv2.applyColorMap(small, cv2.COLORMAP_TURBO),
                       (frame.shape[1], frame.shape[0]))
    return cv2.addWeighted(frame, 0.85, color, 0.15, 0)


# ============================================================================
# HUD panel
# ============================================================================

def _draw_panel(display: np.ndarray, frame_w: int, frame_h: int,
                fi: int, trail_len: int, trajectories: dict) -> None:
    px0 = frame_w - PANEL_W - PANEL_PAD
    py0 = PANEL_PAD
    panel_roi = display[py0 : py0 + PANEL_H, px0 : px0 + PANEL_W]
    panel_roi[:] = (panel_roi.astype(np.int32) * 0.25).astype(np.uint8)
    cv2.rectangle(display, (px0-1, py0-1), (px0+PANEL_W, py0+PANEL_H), (160,160,160), 1)
    _draw_ball_map(display, px0, py0, PANEL_W, BMAP_H, fi)
    div_y = py0 + BMAP_H + 3
    cv2.line(display, (px0, div_y), (px0+PANEL_W, div_y), (80,80,80), 1)
    _draw_player_map(display, px0, py0+BMAP_H+6, PANEL_W, PMAP_H, fi, trail_len, trajectories)


def _draw_ball_map(display: np.ndarray, x0: int, y0: int, W: int, H: int, fi: int) -> None:
    roi = display[y0 : y0+H, x0 : x0+W]
    rh, rw = roi.shape[:2]
    IPAD = 14; LABEL_H = 18
    court_x0 = IPAD; court_y0 = LABEL_H
    court_w = rw - 2*IPAD; court_h = rh - LABEL_H - IPAD
    total_y = COURT_H_M + NET_BUFFER

    def c2r(cx: float, cy: float) -> tuple[int, int]:
        cx = max(0.0, min(COURT_W_M, cx))
        cy = max(0.0, min(total_y, cy))
        return (int(court_x0 + (cx / COURT_W_M) * court_w),
                int(court_y0 + court_h - (cy / total_y) * court_h))

    cv2.putText(roi, "Ball Tracker", (IPAD, 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1, cv2.LINE_AA)

    with _calib_lock:
        has_H = _H is not None

    if has_H:
        # NVZ / kitchen line (2.13 m)
        cv2.line(roi, c2r(0, NVZ_LINE_M), c2r(COURT_W_M, NVZ_LINE_M),
                 (80, 180, 80), 1, cv2.LINE_AA)
        cv2.putText(roi, "NVZ (2.13m)", (court_x0, c2r(0, NVZ_LINE_M)[1] - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.26, (80, 200, 80), 1, cv2.LINE_AA)
        # Net line (6.71 m)
        cv2.line(roi, c2r(0, COURT_H_M), c2r(COURT_W_M, COURT_H_M),
                 (100, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(roi, "NET (6.71m)", (court_x0, c2r(0, COURT_H_M)[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (100,200,255), 1, cv2.LINE_AA)
        # Court outline
        cv2.polylines(roi, [np.array([c2r(0,0), c2r(COURT_W_M,0),
                                      c2r(COURT_W_M,COURT_H_M), c2r(0,COURT_H_M)], np.int32)],
                      True, (140,140,140), 1, cv2.LINE_AA)
        # Baseline label
        cv2.putText(roi, "Baseline", (court_x0, court_y0+court_h-3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, (160,160,100), 1, cv2.LINE_AA)
        # Centre line
        cv2.line(roi, c2r(COURT_W_M/2, 0), c2r(COURT_W_M/2, COURT_H_M),
                 (60,60,60), 1, cv2.LINE_AA)
        # Ball trail
        pts_r, pts_z = [], []
        for cx, cy, zone in _ball_trail:
            if zone == "uncalib":
                continue
            pts_r.append(c2r(cx, cy)); pts_z.append(zone)
        z_pri = {"out": 2, "net_zone": 1, "in": 0}
        for i in range(1, len(pts_r)):
            dom = pts_z[i] if z_pri.get(pts_z[i], 0) >= z_pri.get(pts_z[i-1], 0) else pts_z[i-1]
            cv2.line(roi, pts_r[i-1], pts_r[i], ZONE_COLORS.get(dom, (200,200,200)), 2, cv2.LINE_AA)
        if pts_r:
            cv2.circle(roi, pts_r[-1], 5, ZONE_DOT_COLORS.get(pts_z[-1], (180,180,180)),
                       -1, cv2.LINE_AA)
    else:
        pts = [(int(np.clip(cx*rw, 0, rw-1)), int(np.clip(cy*rh, 0, rh-1)))
               for cx, cy, _ in _ball_trail]
        for i in range(1, len(pts)):
            cv2.line(roi, pts[i-1], pts[i], (0,200,0), 2, cv2.LINE_AA)
        if pts:
            cv2.circle(roi, pts[-1], 5, (0,0,200), -1, cv2.LINE_AA)


def _draw_player_map(display: np.ndarray, x0: int, y0: int, W: int, H: int,
                     fi: int, trail_len: int, trajectories: dict) -> None:
    roi = display[y0 : y0+H, x0 : x0+W]
    rh, rw = roi.shape[:2]
    roi[:] = np.array([28, 52, 30], dtype=np.uint8)
    cv2.rectangle(roi, (0,0), (rw-1, rh-1), (140,140,140), 1)
    IPAD = 8; TITLE_H = 16; LEGEND_H = 14
    court_top    = TITLE_H + 4
    court_bottom = rh - LEGEND_H - 4
    court_left   = IPAD; court_right = rw - IPAD
    court_height = court_bottom - court_top

    cv2.putText(roi, "Players (near half)", (IPAD, TITLE_H-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180,180,180), 1, cv2.LINE_AA)
    cv2.line(roi, (court_left, court_top), (court_right, court_top), (220,220,220), 2, cv2.LINE_AA)
    cv2.putText(roi, "NET (6.10m)", (court_left+2, court_top-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (220,220,220), 1, cv2.LINE_AA)
    cv2.line(roi, (court_left, court_bottom), (court_right, court_bottom), (160,160,100), 1, cv2.LINE_AA)
    cv2.putText(roi, "Baseline (0.00m)", (court_left+2, court_bottom+9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.24, (160,160,100), 1, cv2.LINE_AA)
    nvz_y = int(court_bottom - (NVZ_LINE_M / HALF_COURT_MAX_Y_M) * court_height)
    cv2.line(roi, (court_left, nvz_y), (court_right, nvz_y), (80,180,80), 1, cv2.LINE_AA)
    cv2.putText(roi, "NVZ (2.13m)", (court_left+2, nvz_y-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.27, (80,200,80), 1, cv2.LINE_AA)
    cv2.line(roi, (rw//2, court_top), (rw//2, court_bottom), (70,70,70), 1, cv2.LINE_AA)
    cv2.rectangle(roi, (court_left, court_top), (court_right, court_bottom), (120,120,120), 1)

    def norm_to_roi(nx: float, ny: float) -> tuple[int, int]:
        return (int(court_left + np.clip(nx, 0, 1) * (court_right - court_left)),
                int(court_bottom - np.clip(ny, 0, 1) * court_height))

    cut = fi - trail_len; any_pt = False
    for pid, feet in trajectories.items():
        p_col = PLAYER_COLORS.get(pid, (255,255,255))
        for side, pts_list in feet.items():
            if not pts_list:
                continue
            arr = np.asarray(pts_list, dtype=np.float32)
            rec = arr[arr[:, 0] >= cut]
            if not len(rec):
                continue
            any_pt = True
            dot_col = CF if side == "left" else CR
            mapped  = [norm_to_roi(float(r[1]), float(r[2])) for r in rec]
            if len(mapped) >= 2:
                cv2.polylines(roi, [np.array(mapped, np.int32).reshape(-1,1,2)],
                              False, dot_col, 2, cv2.LINE_AA)
            cv2.circle(roi, mapped[-1], 4, dot_col, -1, cv2.LINE_AA)
            cv2.putText(roi, PLAYER_SHORT.get(pid, "?"),
                        (mapped[-1][0]+4, mapped[-1][1]-3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, p_col, 1, cv2.LINE_AA)

    if not any_pt:
        cv2.putText(roi, "no player data", (IPAD+8, (court_top+court_bottom)//2+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (100,100,180), 1, cv2.LINE_AA)

    leg_y = rh - 4
    cv2.circle(roi, (IPAD+4, leg_y-4), 3, PLAYER_COLORS[0], -1, cv2.LINE_AA)
    cv2.putText(roi, "P0", (IPAD+10, leg_y), cv2.FONT_HERSHEY_SIMPLEX, 0.28, PLAYER_COLORS[0], 1)
    cv2.circle(roi, (IPAD+32, leg_y-4), 3, PLAYER_COLORS[1], -1, cv2.LINE_AA)
    cv2.putText(roi, "P1", (IPAD+38, leg_y), cv2.FONT_HERSHEY_SIMPLEX, 0.28, PLAYER_COLORS[1], 1)


# ============================================================================
# Court overlay helpers
# ============================================================================

def draw_court_overlay(display: np.ndarray) -> None:
    """Draw calibration dots, partial lines during calibration,
    and the full NVZ boundary + virtual net line after calibration."""
    with _calib_lock:
        pts   = list(_clicked_points)
        H_inv = _H_inv

    for i, p in enumerate(pts):
        cv2.circle(display, tuple(p), 10, (0, 0, 255), -1)
        cv2.circle(display, tuple(p), 12, (255, 255, 255), 2)
        labels = ["BL (0,0)", "BR", "TR (NVZ)", "TL (NVZ)"]
        cv2.putText(display, labels[i] if i < len(labels) else str(i+1),
                    (p[0]+15, p[1]+5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if len(pts) >= 2:
        for i in range(len(pts) - 1):
            cv2.line(display, tuple(pts[i]), tuple(pts[i+1]), (0, 255, 255), 2)

    if len(pts) == 4:
        # Green NVZ / kitchen boundary (what was clicked)
        cv2.polylines(display, [np.array(pts, dtype=np.int32)], True, (0, 255, 0), 2)
        cv2.putText(display, "CALIBRATED", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        # Label NVZ line (TR → TL)
        pt_tr = tuple(pts[2]); pt_tl = tuple(pts[3])
        cv2.line(display, pt_tl, pt_tr, (60, 200, 60), 2, cv2.LINE_AA)
        mx = (pt_tl[0] + pt_tr[0]) // 2
        my = (pt_tl[1] + pt_tr[1]) // 2
        cv2.putText(display, "NVZ / Kitchen (2.13m)", (mx-100, my-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 220, 60), 1, cv2.LINE_AA)


def draw_net_line(frame: np.ndarray) -> None:
    """Draw the virtual NET line (back-projected from court metres)."""
    if net_line_pts is None:
        return
    pt1, pt2 = net_line_pts
    cv2.line(frame, pt1, pt2, (200, 200, 255), 2, cv2.LINE_AA)
    mx = (pt1[0] + pt2[0]) // 2
    my = (pt1[1] + pt2[1]) // 2
    cv2.putText(frame, "NET (virtual, 6.71m)", (mx - 80, my - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1, cv2.LINE_AA)


def draw_aruco_overlay(frame: np.ndarray, active_markers: dict, bank: ArucoMemoryBank) -> None:
    for mid, rec in active_markers.items():
        col  = PLAYER_COLORS.get(mid, (255, 255, 255))
        live = bank.is_live(mid)
        cx, cy = rec["cx"], rec["cy"]
        cv2.circle(frame, (cx, cy), 16, col, 2 if live else 1)
        cv2.circle(frame, (cx, cy),  5, col, -1)
        lbl = PLAYER_LABELS.get(mid, f"P{mid}") + ("" if live else "[M]")
        cv2.putText(frame, lbl, (cx+18, cy-8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2)


def _annotate_ball(display: np.ndarray, ball: dict | None,
                   fps: float, fi: int, heat_max: float) -> None:
    global _detect_count
    h, w = display.shape[:2]
    cv2.rectangle(display, (8, 8), (340, 145), (0,0,0), -1)
    cv2.rectangle(display, (8, 8), (340, 145), (60,60,60), 1)
    cv2.putText(display, f"FPS: {fps:.1f}", (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,230,0), 2, cv2.LINE_AA)
    cv2.putText(display, f"HeatMax: {heat_max:.3f}", (16, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0,210,210), 1, cv2.LINE_AA)
    cv2.putText(display, f"Ball hits: {_detect_count}", (16, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (80,220,80), 1, cv2.LINE_AA)

    if ball is not None:
        px   = int(ball["pixel_x"]); py   = int(ball["pixel_y"])
        cx   = ball["court_x"];      cy   = ball["court_y"]
        carried = ball["carried"]
        zone     = _classify_zone(cy)
        z_col    = ZONE_COLORS.get(zone, (200,200,200))
        zone_lbl = {"in": "IN (NVZ)", "net_zone": "NET ZONE", "out": "OUT"}.get(zone, zone)

        if not carried:
            _detect_count += 1
            _ball_trail.append((cx, cy, zone))
            cv2.circle(display, (px, py), 15, z_col, 3)
            cv2.circle(display, (px, py),  5, (0,0,200), -1)
            cv2.putText(display, f"BALL  {zone_lbl}", (16, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.70, z_col, 2, cv2.LINE_AA)
            cv2.putText(display, f"({cx:.2f}m, {cy:.2f}m)  sc={ball['score']:.2f}",
                        (16, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.48, z_col, 1, cv2.LINE_AA)
            cv2.putText(display, f"{zone_lbl} ({cx:.2f},{cy:.2f})m",
                        (px+16, py-12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, z_col, 1, cv2.LINE_AA)
        else:
            # Carried / interpolated — dimmed display only
            cv2.circle(display, (px, py), 15, tuple(int(c*0.5) for c in z_col), 2)
            cv2.circle(display, (px, py),  5, (60,60,160), -1)
            cv2.putText(display, f"BALL ~carried  ({cx:.2f},{cy:.2f})m",
                        (px+16, py-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120,120,180), 1)
            cv2.putText(display, "BALL ~carried", (16, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.70, (80,80,180), 2, cv2.LINE_AA)
    else:
        cv2.putText(display, "NO BALL", (16, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0,0,200), 2, cv2.LINE_AA)

    if not _calib_done.is_set():
        cv2.putText(display, "Waiting for calibration  /",
                    (16, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,160,255), 2, cv2.LINE_AA)


def _draw_status_bar(display: np.ndarray, fi: int, active_ids: set, fps: float) -> None:
    h, w = display.shape[:2]
    cv2.rectangle(display, (0, h-28), (w, h), (0,0,0), -1)
    ids_str = " ".join(PLAYER_SHORT.get(i, "") for i in sorted(active_ids)) or "--"
    ts      = datetime.now().strftime("%H:%M:%S")
    cv2.putText(display,
                f"F:{fi}  FPS:{fps:.1f}  Players:{ids_str}  {ts}  http://localhost:{ARGS.port}",
                (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140,180,220), 1)
    if _writer is not None:
        cv2.circle(display, (w-24, h-14), 6, (0,0,220), -1)
        cv2.putText(display, "REC", (w-60, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0,0,220), 1)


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
        prompt = ["Click BL (baseline left)", "Click BR (baseline right)",
                  "Click TR (NVZ right)", "Click TL (NVZ left)"]
        hint = prompt[n] if n < 4 else "Done"
        cv2.putText(frame, f"[{n}/4] {hint}",
                    (10, frame.shape[0]-16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        _publish(frame)
        time.sleep(0.03)
    print("  Calibration done — starting tracking + recording.\n")


# ============================================================================
# Main tracking loop  (Phase 2)
# ============================================================================

def _tracking_loop(cap, detector: WASBDetector,
                   pose_model, seg_model,
                   device: str, half: bool,
                   W: int, H: int, fps: float,
                   unified: UnifiedLogger) -> None:
    global _latest_display

    sw, sh    = W / INF_W, H / INF_H
    trail_len = int(TRAIL_SEC * fps)

    aruco_bank   = ArucoMemoryBank(ARUCO_MEMORY_SEC, fps)
    anch_tracker = AnchoredTracker(fps=fps)
    pid_bank     = PersistentIdentityBank()
    player_mem   = PlayerMemory(ARUCO_MEMORY_SEC, fps)
    foot_med     = FootMedianBuffer(FOOT_MEDIAN_WIN)
    ball_tracker = BallTracker()
    ema          = EMA()

    trajectories: dict[int, dict[str, list]] = {}
    log_data:     list = []
    c_masks, c_bboxes, last_seg = [], [], -SEG_EVERY
    fps_disp  = 0.0
    fi        = 0
    t0        = time.time()
    prev_time = time.time()

    LEGEND_ITEMS = [(CF, "L foot"), (CR, "R foot"), (CW_L, "L wrist"), (CW_R, "R wrist")]

    # ── Foot recording pipeline ───────────────────────────────────────────────
    def _record_foot(sid: int, fs: str, raw_px: int, raw_py: int,
                     frame_idx: int) -> None:
        """raw keypoint px → median filter → half-court gate → court m → EMA → CSV."""
        med_px, med_py = foot_med.push(sid, fs, raw_px, raw_py)

        # Gate: reject if beyond net line (Y > 6.10 m)
        if not _player_in_half_court(med_px, med_py):
            return

        cm = px_to_court_m(med_px, med_py)
        if cm is None:
            return
        cx_m, cy_m = cm

        nx, ny = ema((sid, fs), cx_m / COURT_REAL_LENGTH_M, cy_m / COURT_REAL_WIDTH_M)

        if sid not in trajectories:
            trajectories[sid] = {"left": [], "right": []}
        trajectories[sid][fs].append((frame_idx, nx, ny))

        pid_bank.update(sid, med_px, med_py, norm_pos=(nx, ny), frame=frame_idx)

        # CSV — synced with ball via unified._buf[frame_idx]
        unified.log_foot(sid, frame_idx, fs, med_px, med_py, cx_m, cy_m)

        if ARGS.save_json:
            log_data.append({
                "frame": frame_idx, "player": sid,
                "label": PLAYER_LABELS.get(sid, "?"), "foot": fs,
                "pixel_x": med_px, "pixel_y": med_py,
                "norm_x": round(nx, 4), "norm_y": round(ny, 4),
                "court_x_m": round(cx_m, 3), "court_y_m": round(cy_m, 3),
            })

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
                # Ball detector runs on INF-res buf (640×360)
                buf     = cv2.resize(raw, (INF_W, INF_H))
                display = raw.copy()
                ts      = time.time() - t0

                # ── WASB ball inference ───────────────────────────────────────
                with _infer_lock:
                    raw_ball = detector.infer(buf)   # returns (px, py, score) in INF space
                    hm       = _best_heatmap(detector)

                heat_max = (float(np.max(detector.last_output))
                            if detector.last_output is not None else 0.0)
                display = _make_heatmap_overlay(display, hm)

                # Scale INF-space pixel to full-res before quality pipeline
                raw_ball_full = None
                if raw_ball is not None:
                    rpx_f = raw_ball[0] * sw
                    rpy_f = raw_ball[1] * sh
                    raw_ball_full = (rpx_f, rpy_f, raw_ball[2])

                # BallTracker: score gate → jump gate → EMA → carry
                ball = ball_tracker.update(raw_ball_full, fi)

                # ── Court + NVZ + virtual NET overlay ────────────────────────
                draw_court_overlay(display)
                draw_net_line(display)

                # ── ArUco ────────────────────────────────────────────────────
                aruco_hits = detect_aruco(display)
                aruco_bank.update(aruco_hits, fi)
                pid_bank.mark_all_not_live()
                for mid, (cx, cy) in aruco_hits.items():
                    pid_bank.update(mid, cx, cy, frame=fi)
                active_markers = aruco_bank.active(fi)

                # ── Pose inference ────────────────────────────────────────────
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

                    # ── Segmentation (every SEG_EVERY frames) ─────────────────
                    if fi - last_seg >= SEG_EVERY:
                        try:
                            sr = seg_model(buf, conf=CONF_SEG, device=device,
                                           half=half, verbose=False)[0]
                            if sr.masks is not None and len(sr.masks.data):
                                rm       = sr.masks.data.cpu().numpy()
                                c_bboxes = (sr.boxes.xyxy.cpu().numpy().tolist()
                                            if sr.boxes else [None]*len(rm))
                                # Upsample masks to full-res for edge_point lookups
                                c_masks  = [
                                    (cv2.resize(m, (W, H), cv2.INTER_NEAREST) > 0.5
                                     ).astype(np.uint8) for m in rm]
                            else:
                                c_masks, c_bboxes = [], []
                            last_seg = fi
                        except Exception as e:
                            print(f"[F{fi}] seg: {e}")

                    pb = pose_bboxes(kpts)
                    pb_px = []
                    for _ci, _cb in enumerate(pb):
                        if _cb is not None:
                            cx_c = (_cb[0] + _cb[2]) / 2 * sw
                            cy_c = (_cb[1] + _cb[3]) / 2 * sh
                            if not on_court(cx_c, cy_c):
                                pb[_ci] = None
                                pb_px.append(None)
                            else:
                                pb_px.append([_cb[0]*sw, _cb[1]*sh,
                                              _cb[2]*sw, _cb[3]*sh])
                        else:
                            pb_px.append(None)

                    # ── Step 1: direct ArUco match ─────────────────────────────
                    aruco_ids, _ = match_pose_to_aruco(kpts, active_markers, sw, sh)
                    claimed = set()
                    for i, aid in enumerate(aruco_ids):
                        if aid >= 0 and pb_px[i] is not None:
                            anch_tracker.anchor(aid, pb_px[i], fi)
                            claimed.add(aid)

                    # ── Step 2: IoU bridge ─────────────────────────────────────
                    final_ids = list(aruco_ids)
                    for i, aid in enumerate(final_ids):
                        if aid >= 0 or pb_px[i] is None:
                            continue
                        bridged = anch_tracker.query(pb_px[i], fi, exclude=claimed)
                        if bridged >= 0:
                            final_ids[i] = bridged
                            claimed.add(bridged)

                    # ── Step 3: PlayerMemory centroid fallback ─────────────────
                    for i, aid in enumerate(final_ids):
                        if aid >= 0 or pb_px[i] is None:
                            continue
                        ncx = (pb_px[i][0] + pb_px[i][2]) / 2
                        ncy = (pb_px[i][1] + pb_px[i][3]) / 2
                        mem_pid = player_mem.find(ncx, ncy, fi, exclude=claimed)
                        if mem_pid >= 0:
                            final_ids[i] = mem_pid
                            claimed.add(mem_pid)

                    # ── Step 4: refresh all memory stores ─────────────────────
                    for i, sid in enumerate(final_ids):
                        if sid < 0 or pb_px[i] is None:
                            continue
                        ncx = (pb_px[i][0] + pb_px[i][2]) / 2
                        ncy = (pb_px[i][1] + pb_px[i][3]) / 2
                        player_mem.update(sid, ncx, ncy, fi)
                        anch_tracker.anchor(sid, pb_px[i], fi)
                        if sid in aruco_bank.bank:
                            aruco_bank.bank[sid]["cx"] = int(ncx)
                            aruco_bank.bank[sid]["cy"] = int(ncy)
                        if sid in active_markers:
                            active_markers[sid]["cx"] = int(ncx)
                            active_markers[sid]["cy"] = int(ncy)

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

                        ankles = [(L_ANKLE, "left", CF), (R_ANKLE, "right", CR)]

                        if si < 0:
                            # No seg mask — use raw ankle keypoints
                            for ai, fs, col in ankles:
                                if kp[ai][2] < CONF_KP:
                                    continue
                                px2 = int(kp[ai][0] * sw)
                                py2 = int(kp[ai][1] * sh)
                                if not on_court(px2, py2):
                                    continue
                                draw_dot(display, (px2, py2), col)
                                _record_foot(sid, fs, px2, py2, fi)
                            lh = kp[11]
                            if lh[2] > 0.1:
                                cv2.putText(display, PLAYER_SHORT.get(sid, ""),
                                            (int(lh[0]*sw)+8, int(lh[1]*sh)-8),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_p, 2)
                            continue

                        mask = c_masks[si]
                        aok  = {ai: (kp[ai][2] >= CONF_KP and
                                     on_court(kp[ai][0]*sw, kp[ai][1]*sh))
                                for ai, _, _ in ankles}

                        for ai, fs, col in ankles:
                            if not aok[ai]:
                                continue
                            pt = edge_point(mask, (kp[ai][0]*sw, kp[ai][1]*sh),
                                            fs, W, H, FOOT_ROI)
                            if pt is None:
                                continue
                            draw_dot(display, pt, col)
                            _record_foot(sid, fs, pt[0], pt[1], fi)

                        for wi, ws, wc in [(L_WRIST, "left", CW_L),
                                           (R_WRIST, "right", CW_R)]:
                            if kp[wi][2] < CONF_KP:
                                continue
                            wx = int(np.clip(kp[wi][0]*sw, 0, W-1))
                            wy = int(np.clip(kp[wi][1]*sh, 0, H-1))
                            if not mask[wy, wx]:
                                continue
                            pt = edge_point(mask, (kp[wi][0]*sw, kp[wi][1]*sh),
                                            ws, W, H, (WRIST_ROI, WRIST_ROI, 0))
                            if pt:
                                draw_dot(display, pt, wc)

                        lh = kp[11]
                        if lh[2] > 0.1:
                            cv2.putText(display, PLAYER_SHORT.get(sid, ""),
                                        (int(lh[0]*sw)+8, int(lh[1]*sh)-8),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_p, 2)

                # ── ArUco overlay ─────────────────────────────────────────────
                draw_aruco_overlay(display, active_markers, aruco_bank)

                # ── FPS ───────────────────────────────────────────────────────
                curr      = time.time()
                inst      = 1.0 / max(curr - prev_time, 0.001)
                prev_time = curr
                fps_disp  = 0.9 * fps_disp + 0.1 * inst

                # ── Ball annotation ───────────────────────────────────────────
                _annotate_ball(display, ball, fps_disp, fi, heat_max)

                # ── Unified CSV flush (ball + all foot data in one row) ───────
                # log_ball skips carried frames. log_foot was called via _record_foot.
                # flush_frame commits the complete row for this frame index.
                unified.log_ball(fi, curr - t0, ball)
                unified.flush_frame(fi)

                # ── Legend ────────────────────────────────────────────────────
                leg_y0 = H - 34 - len(LEGEND_ITEMS) * 18
                cv2.rectangle(display, (8, leg_y0-4), (130, H-34), (0,0,0), -1)
                for k, (col, lbl) in enumerate(LEGEND_ITEMS):
                    y = leg_y0 + k * 18
                    cv2.circle(display, (16, y+5), 4, col, -1)
                    cv2.putText(display, lbl, (24, y+9), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)

                # ── Right-side HUD panel ──────────────────────────────────────
                _draw_panel(display, W, H, fi, trail_len, trajectories)

                # ── Status bar ────────────────────────────────────────────────
                _draw_status_bar(display, fi, active_ids, fps_disp)

                # ── Publish ───────────────────────────────────────────────────
                with _display_lock:
                    _latest_display = display.copy()
                _publish(display)

                _stats.update({
                    "fps": round(fps_disp, 1), "frame": fi,
                    "aruco_live": [m for m in active_markers if aruco_bank.is_live(m)],
                    "players": list(active_markers.keys()),
                })

    except KeyboardInterrupt:
        print("\n  Ctrl+C — shutting down…")
    finally:
        if _rec_stop:
            _rec_stop.set()
        unified.close()
        if _writer:
            _writer.release()
            print("  MP4 saved.")
        cap.release()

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
    print(f"\n  Pickleball Unified Tracker  |  device: {device}")
    print(f"  Denoising: {'ON (mode=' + ARGS.denoise_mode + ')' if ARGS.denoise else 'OFF (--denoise to enable)'}\n")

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
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            sys.exit(f"  ERROR: cannot open video: {video_path}")
    else:
        cap = open_camera()
        if cap is None or not cap.isOpened():
            sys.exit("  ERROR: Could not open camera.")

    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or ARGS.fps

    if isinstance(CAM_SOURCE, int) and not video_path:
        t0 = time.time()
        while time.time() - t0 < 1.0:
            cap.read()

    print(f"  Stream : {W}×{H} @ {fps:.1f} fps")

    if ARGS.calib:
        try:
            pts = [list(map(int, p.split(","))) for p in ARGS.calib.strip().split()]
            assert len(pts) == 4
            with _calib_lock:
                _clicked_points.extend(pts)
            finalise_calibration(pts)
            print("  --calib provided: skipping calibration UI.\n")
        except Exception as e:
            print(f"  WARNING: --calib failed ({e}). Opening calibration UI.")

    threading.Thread(
        target=lambda: app.run(host=ARGS.host, port=ARGS.port,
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

    unified_logger = _start_recording(W, H, fps)

    rec_thread = threading.Thread(target=_recorder_worker, args=(fps,), daemon=True)
    rec_thread.start()

    _tracking_loop(cap, detector, pose_model, seg_model,
                   device, half, W, H, fps, unified=unified_logger)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n  Stopped.")
    except Exception as e:
        import traceback
        traceback.print_exc()


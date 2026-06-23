"""
wasb_integrated.py
==================
Unified WASB ball detector + court calibration + real-world coordinate logging.

Usage
-----
  # Live camera — calibration UI opens automatically on every run
  python wasb_integrated.py

  # Process a recorded video
  python wasb_integrated.py path/to/video.mp4

Routes
------
  /               – live annotated MJPEG stream (redirects to /calibrate until done)
  /calibrate      – click-to-calibrate court UI (overwrites court_homography.npy)

Calibration
-----------
  court_homography.npy is DELETED on every startup so corners are always
  re-selected fresh.  The main view is blocked until calibration completes.

Zone definitions (court Y in metres, net = 0)
---------------------------------------------
  in        0.0  ≤ y ≤  COURT_H_M   (your half of the court)
  net_zone -NET_BUFFER ≤ y <  0.0   (ball at / crossing the net)
  out       y  < -NET_BUFFER         (clearly on opponent side)

Output files (created alongside each run)
------------------------------------------
  wasb_recording_YYYYMMDD_HHMMSS.mp4
  wasb_coords_YYYYMMDD_HHMMSS.csv
      columns: timestamp_s, frame, pixel_x, pixel_y,
               court_x_m, court_y_m, score, zone
"""

from __future__ import annotations

import csv
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, request

from vision.camera_capture import CameraCapture
from existing.wasb_detector_v2 import WASBDetector


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Standard pickleball half-court in metres.
# Clicked corner order in the calibration UI: BL → BR → TR → TL
# Origin (0, 0) = Bottom-Left (baseline, left sideline)
# X grows right →   Y grows toward the net ↑
#
#   TL (0, 6.71) ──────── TR (6.10, 6.71)   ← net
#        |                      |
#   BL (0, 0.00) ──────── BR (6.10, 0.00)   ← baseline  ← origin here

COURT_PTS_M = np.array(
    [
        [0.00, 0.00],   # Bottom-Left  (baseline, left sideline)   ← origin
        [6.10, 0.00],   # Bottom-Right (baseline, right sideline)
        [6.10, 6.71],   # Top-Right    (net, right sideline)
        [0.00, 6.71],   # Top-Left     (net, left sideline)
    ],
    dtype=np.float32,
)

COURT_W_M = 6.10   # width in metres  (left → right)
COURT_H_M = 6.71   # depth in metres  (baseline → net)

# Buffer beyond the net (y > COURT_H_M) that counts as "net_zone"
NET_BUFFER = 0.60  # metres (~2 ft)

# Zone definitions  (Y axis: 0 = baseline, COURT_H_M = net)
#   in        0.0 ≤ y ≤ COURT_H_M
#   net_zone  COURT_H_M < y ≤ COURT_H_M + NET_BUFFER
#   out       y > COURT_H_M + NET_BUFFER

# BGR colours used in the tracker mini-map per zone
ZONE_COLORS = {
    "in":       (0,  220,   0),   # green
    "net_zone": (0,  220, 220),   # yellow
    "out":      (0,  130, 255),   # orange
}
# Dot colour for the latest-position circle per zone
ZONE_DOT_COLORS = {
    "in":       (0,   0, 200),
    "net_zone": (0, 180, 200),
    "out":      (0,  80, 220),
}

HOMOGRAPHY_FILE = Path("court_homography.npy")

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

app = Flask(__name__)
detector = WASBDetector()

# MJPEG state
_jpeg_cv    = threading.Condition()
_jpeg_seq   = 0
latest_jpeg: bytes | None = None

# Latest inference result (set by inference thread)
_infer_lock   = threading.Lock()
latest_result: tuple[float, float, float] | None = None  # (px, py, score)

# Latest annotated frame (for the recorder thread)
_display_lock   = threading.Lock()
latest_display: np.ndarray | None = None

# Recording / CSV handles (set in run_camera / run_video)
writer: cv2.VideoWriter | None = None
csv_writer: csv.DictWriter | None = None
csv_file = None
output_file: str | None = None

# Ball trail entries: (court_x, court_y, zone)
# zone is "in" | "net_zone" | "out" | "uncalib" (no homography yet)
track_points: deque[tuple[float, float, str]] = deque(maxlen=40)

detect_count = 0

# Calibration state
_calib_lock     = threading.Lock()
_clicked_pts: list[list[int]] = []
_H: np.ndarray | None = None          # homography  image → court (metres)
_H_inv: np.ndarray | None = None      # homography  court → image


# ---------------------------------------------------------------------------
# Homography helpers
# ---------------------------------------------------------------------------

def _reset_homography() -> None:
    """Delete any saved homography so calibration always starts fresh."""
    global _H, _H_inv
    if HOMOGRAPHY_FILE.exists():
        HOMOGRAPHY_FILE.unlink()
        print(f"🗑️   Deleted {HOMOGRAPHY_FILE} — fresh calibration required.")
    with _calib_lock:
        _H     = None
        _H_inv = None
        _clicked_pts.clear()


def _pixel_to_court(px: float, py: float) -> tuple[float, float] | None:
    """Transform one image point to court metres.  Returns None if no H."""
    with _calib_lock:
        H = _H
    if H is None:
        return None
    pt = np.array([[[px, py]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def _classify_zone(court_x: float, court_y: float) -> str:
    """Return the zone label for a court-space coordinate.

    Y axis: 0 = baseline, COURT_H_M = net, >COURT_H_M = beyond net.

      in        0.0 ≤ y ≤ COURT_H_M
      net_zone  COURT_H_M < y ≤ COURT_H_M + NET_BUFFER
      out       y > COURT_H_M + NET_BUFFER
    """
    if court_y > COURT_H_M + NET_BUFFER:
        return "out"
    if court_y > COURT_H_M:
        return "net_zone"
    return "in"


def _compute_and_save_homography(image_pts: list[list[int]]) -> None:
    """Compute H from 4 clicked image points and persist to disk."""
    global _H, _H_inv
    src = np.array(image_pts, dtype=np.float32)
    H, _ = cv2.findHomography(src, COURT_PTS_M)
    np.save(str(HOMOGRAPHY_FILE), H)
    with _calib_lock:
        _H     = H
        _H_inv = np.linalg.inv(H)
    print(f"✅  Homography computed and saved → {HOMOGRAPHY_FILE}")


# ---------------------------------------------------------------------------
# Flask – MJPEG helpers
# ---------------------------------------------------------------------------

def _publish_jpeg(frame: np.ndarray) -> None:
    global latest_jpeg, _jpeg_seq
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        return
    with _jpeg_cv:
        latest_jpeg = buf.tobytes()
        _jpeg_seq  += 1
        _jpeg_cv.notify_all()


def _generate():
    last_seq = -1
    while True:
        with _jpeg_cv:
            _jpeg_cv.wait_for(lambda: _jpeg_seq != last_seq, timeout=1.0)
            if latest_jpeg is None:
                continue
            last_seq = _jpeg_seq
            data = latest_jpeg
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
        )


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    with _calib_lock:
        calibrated = _H is not None
    if not calibrated:
        # Block access to the live view until court corners are selected
        return """
<html><head><title>WASB — Calibration required</title>
<meta http-equiv="refresh" content="2;url=/calibrate">
<style>body{background:#111;color:#eee;font-family:sans-serif;
  display:flex;align-items:center;justify-content:center;height:100vh;margin:0}
  .box{text-align:center;padding:40px;border:1px solid #333;border-radius:12px}
  h2{color:#f90;margin-bottom:8px} p{color:#aaa;margin:0 0 20px}
  a{display:inline-block;padding:10px 24px;background:#1a5a9a;color:#fff;
    border-radius:6px;text-decoration:none;font-size:15px}
  a:hover{background:#2a7acc}
</style></head><body>
<div class="box">
  <h2>⚠️ Court calibration required</h2>
  <p>Redirecting to calibration page…</p>
  <a href="/calibrate">Calibrate now →</a>
</div>
</body></html>
"""
    return """
<html><head><title>WASB Live</title>
<style>
  body{background:#111;color:#eee;font-family:sans-serif;padding:16px}
  h2{color:#4af}
  .status{padding:6px 12px;border-radius:4px;display:inline-block;background:#1a4a1a}
  .legend{display:flex;gap:16px;margin:10px 0;font-size:13px}
  .dot{width:12px;height:12px;border-radius:50%;display:inline-block;margin-right:5px}
</style></head><body>
<h2>WASB · Live</h2>
<p class="status">✅ Calibrated</p>
<div class="legend">
  <span><span class="dot" style="background:#00dc00"></span>in court</span>
  <span><span class="dot" style="background:#00dcdc"></span>net zone</span>
  <span><span class="dot" style="background:#0082ff"></span>out (opponent side)</span>
</div>
<p style="color:#aaa;font-size:13px">Coords → wasb_coords_*.csv alongside recording.</p>
<img src="/video_feed" width="1280" style="border:1px solid #333;border-radius:4px">
</body></html>
"""


@app.route("/video_feed")
def video_feed():
    return Response(_generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


# ---------------------------------------------------------------------------
# Calibration UI
# ---------------------------------------------------------------------------

_CALIB_HTML = """
<html><head><title>Court Calibration</title>
<style>
  body{background:#1a1a2e;color:#eee;font-family:Arial,sans-serif;padding:20px}
  h2{color:#4af}
  .info{background:#0d1a2e;padding:15px;border-radius:8px;margin-bottom:15px;border:1px solid #1e3a5f}
  .point-list{color:#4f4}
  button{background:#c33;color:#fff;border:none;padding:10px 20px;border-radius:5px;cursor:pointer;margin:4px}
  button:hover{background:#e44}
  button.ok{background:#1a7a1a} button.ok:hover{background:#2a9a2a}
  #video{cursor:crosshair;border:2px solid #4af;border-radius:8px}
  #status{margin-top:10px;padding:10px;border-radius:5px}
  .success{background:#0a3} .pending{background:#333}
</style></head><body>
<h2>⬡ Court Calibration</h2>
<div class="info">
  <p><b>Click the 4 court corners in order:</b></p>
  <ol class="point-list">
    <li>Bottom-Left  (far baseline, left sideline)</li>
    <li>Bottom-Right (far baseline, right sideline)</li>
    <li>Top-Right    (net, right sideline)</li>
    <li>Top-Left     (net, left sideline)</li>
  </ol>
  <p>Points clicked: <span id="count">0</span>/4</p>
  <button onclick="resetPoints()">Reset</button>
  <a href="/"><button class="ok">← Back to live view</button></a>
</div>
<img id="video" src="/video_feed" width="1280">
<div id="status" class="pending">Waiting for calibration points…</div>
<script>
  const img=document.getElementById("video");
  const countEl=document.getElementById("count");
  const statusEl=document.getElementById("status");
  let pc=0;
  img.onclick=function(e){
    if(pc>=4)return;
    const r=img.getBoundingClientRect();
    const x=Math.round((e.clientX-r.left)*(1280/r.width));
    const y=Math.round((e.clientY-r.top)*(720/r.height));
    fetch("/calib_click",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({x,y})})
    .then(r=>r.json()).then(d=>{
      pc=d.count; countEl.textContent=pc;
      if(d.calibrated){
        statusEl.textContent="✓ Calibration saved to court_homography.npy";
        statusEl.className="success";
      }
    });
  };
  function resetPoints(){
    fetch("/calib_reset",{method:"POST"}).then(()=>{
      pc=0;countEl.textContent="0";
      statusEl.textContent="Waiting for calibration points…";
      statusEl.className="pending";
    });
  }
</script></body></html>
"""


@app.route("/calibrate")
def calibrate():
    return _CALIB_HTML


@app.route("/calib_click", methods=["POST"])
def calib_click():
    data = request.get_json()
    x, y = int(data["x"]), int(data["y"])
    with _calib_lock:
        _clicked_pts.append([x, y])
        count = len(_clicked_pts)
        calibrated = False
        if count == 4:
            pts_copy = list(_clicked_pts)
            calibrated = True
    if calibrated:
        _compute_and_save_homography(pts_copy)
        # Persist pixel points for reference
        calib_str = " ".join(f"{p[0]},{p[1]}" for p in pts_copy)
        with open("calib_points.txt", "w") as f:
            f.write(f"--calib \"{calib_str}\"\n")
            f.write("# BL BR TR TL\n")
            for i, p in enumerate(pts_copy):
                f.write(f"# Point {i+1}: ({p[0]}, {p[1]})\n")
    return {"ok": True, "count": count, "calibrated": calibrated}


@app.route("/calib_reset", methods=["POST"])
def calib_reset():
    with _calib_lock:
        _clicked_pts.clear()
    print("  Calibration points reset")
    return {"ok": True}


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _best_heatmap() -> np.ndarray | None:
    out = detector.last_output
    if out is None:
        return None
    best = out[0, 0]
    best_max = best.max()
    for ch in range(1, out.shape[1]):
        m = out[0, ch].max()
        if m > best_max:
            best, best_max = out[0, ch], m
    return best


def _make_overlay(frame: np.ndarray, heatmap: np.ndarray | None) -> np.ndarray:
    if heatmap is None:
        return frame
    small = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    small = cv2.GaussianBlur(small, (9, 9), 0)
    color = cv2.applyColorMap(small, cv2.COLORMAP_TURBO)
    color = cv2.resize(color, (frame.shape[1], frame.shape[0]))
    return cv2.addWeighted(frame, 0.85, color, 0.15, 0)


def _draw_court_overlay(display: np.ndarray) -> None:
    """Draw calibration outlines when H_inv is available."""
    with _calib_lock:
        H_inv     = _H_inv
        clicked   = list(_clicked_pts)

    # Clicked points so far (calibration in progress)
    for i, p in enumerate(clicked):
        cv2.circle(display, tuple(p), 10, (0, 0, 255), -1)
        cv2.circle(display, tuple(p), 12, (255, 255, 255), 2)
        cv2.putText(display, str(i + 1), (p[0] + 15, p[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if len(clicked) >= 2:
        for i in range(len(clicked) - 1):
            cv2.line(display, tuple(clicked[i]), tuple(clicked[i + 1]),
                     (0, 255, 255), 2)

    # Full court outline once calibrated
    if H_inv is not None:
        outline = np.array(
            [[0., 0.], [COURT_W_M, 0.], [COURT_W_M, COURT_H_M], [0., COURT_H_M]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        img_pts = cv2.perspectiveTransform(outline, H_inv).astype(np.int32)
        cv2.polylines(display, [img_pts], True, (0, 255, 0), 2)


def _annotate(
    display: np.ndarray,
    result: tuple[float, float, float] | None,
    fps: float,
    frame_idx: int,
) -> None:
    global detect_count, track_points

    h, w = display.shape[:2]

    heat_max = 0.0
    if detector.last_output is not None:
        heat_max = float(np.max(detector.last_output))

    # ── Ball detection ─────────────────────────────────────────────────────
    court_xy: tuple[float, float] | None = None
    zone = "uncalib"

    if result is not None:
        detect_count += 1
        px, py, score = result
        court_xy = _pixel_to_court(px, py)

        if court_xy is not None:
            zone = _classify_zone(court_xy[0], court_xy[1])
            track_points.append((court_xy[0], court_xy[1], zone))
        else:
            track_points.append((px / w, py / h, "uncalib"))

        cv2.circle(display, (int(px), int(py)), 15, (0, 255, 0), 3)
        cv2.circle(display, (int(px), int(py)), 5,  (0, 0, 255), -1)

        zone_label_bgr = {
            "in":       (0, 220,   0),
            "net_zone": (0, 220, 220),
            "out":      (0, 130, 255),
            "uncalib":  (200, 200, 200),
        }.get(zone, (200, 200, 200))

        label = f"Peak {score:.1f}"
        if court_xy:
            label += f"  ({court_xy[0]:.2f}m, {court_xy[1]:.2f}m)  [{zone}]"
        cv2.putText(display, label, (int(px) + 15, int(py) - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, zone_label_bgr, 2)
        cv2.putText(display, "DETECTED", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        cv2.putText(display, "NO DETECTION", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # ── HUD text ───────────────────────────────────────────────────────────
    cv2.putText(display, f"FPS: {fps:.1f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(display, f"HeatMax: {heat_max:.3f}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(display, f"Detections: {detect_count}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    with _calib_lock:
        has_H = _H is not None
    if not has_H:
        cv2.putText(display, "No court calibration — visit /calibrate",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    # ── Court tracker mini-map ────────────────────────────────────────────
    _draw_tracker_map(display, w, h)

    # ── Court outline on main view ────────────────────────────────────────
    _draw_court_overlay(display)


def _draw_tracker_map(display: np.ndarray, frame_w: int, frame_h: int) -> None:
    """Render the top-right mini-map.

    All drawing is done onto an isolated ROI numpy slice so OpenCV's own
    pixel writes are physically incapable of escaping the MAP box — no
    clipping math needed for each individual draw call.

    Court coords outside [0, COURT_W_M] x [0, COURT_H_M] (e.g. ball above
    the net) are clamped before plotting so the trail dot stays inside the
    box and is drawn in a distinct orange colour to signal it is out-of-bounds.
    """
    MAP    = 220
    PAD    = 20          # outer padding from frame edges
    IPAD   = 18          # inner padding inside the MAP box for the court diagram
    LABEL_H = 22         # pixels reserved at top for the "Tracker" label

    x0 = frame_w - MAP - PAD
    y0 = PAD

    # ── 1. Draw background + border directly on display (these are always safe) ──
    cv2.rectangle(display, (x0, y0), (x0 + MAP, y0 + MAP), (25, 25, 25), -1)
    cv2.rectangle(display, (x0, y0), (x0 + MAP, y0 + MAP), (200, 200, 200), 2)
    cv2.putText(display, "Tracker", (x0 + IPAD, y0 + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1,
                cv2.LINE_AA)

    # ── 2. Carve out an ROI for all subsequent drawing ────────────────────────
    # +2 / -4 keeps us 1 px inside the border stroke so the border stays clean.
    roi = display[y0 + 2 : y0 + MAP - 2, x0 + 2 : x0 + MAP - 4]
    roi_h, roi_w = roi.shape[:2]

    with _calib_lock:
        has_H = _H is not None

    if has_H:
        # Court drawing area within the ROI
        court_x0 = IPAD - 2          # left edge of court rect inside ROI
        court_y0 = LABEL_H           # top edge (below label)
        court_w  = roi_w - 2 * IPAD  # usable width
        court_h  = roi_h - LABEL_H - IPAD  # usable height

        def court_to_roi_clamped(cx: float, cy: float, zone: str) -> tuple[int, int]:
            """Map court metres → ROI pixels, clamped to the drawable area.

            Y axis in court space: 0 = baseline (bottom), COURT_H_M = net (top).
            Total Y range displayed: 0 (baseline) → COURT_H_M + NET_BUFFER (beyond net).

            In ROI pixel space:  top of drawable area = beyond-net edge,
                                 bottom = baseline.
            So cy=0 (baseline) maps to the BOTTOM of the court rect,
            cy=COURT_H_M (net) maps to the net line,
            cy>COURT_H_M maps into the net-zone strip above the net line.
            """
            total_y = COURT_H_M + NET_BUFFER
            cx_c  = max(0.0, min(COURT_W_M, cx))
            cy_c  = max(0.0, min(total_y, cy))
            rx = int(court_x0 + (cx_c / COURT_W_M) * court_w)
            # Invert Y: cy=0 → bottom of rect, cy=total_y → top
            ry = int(court_y0 + court_h - (cy_c / total_y) * court_h)
            return rx, ry

        # ── Zone strip: shade the net-buffer area (top of the map) ────────
        total_y   = COURT_H_M + NET_BUFFER
        # Pixel row where the net line sits inside the ROI
        net_y_roi = int(court_y0 + court_h - (COURT_H_M / total_y) * court_h)
        # Faint yellow tint for the net-zone strip above the net line
        net_strip = roi[court_y0 : net_y_roi, court_x0 : court_x0 + court_w]
        if net_strip.size > 0:
            net_strip[:] = np.clip(
                net_strip.astype(np.int32) + np.array([0, 18, 18], dtype=np.int32),
                0, 255,
            ).astype(np.uint8)

        # Court boundary rect  (BL at bottom-left, TR at top-right)
        bl = court_to_roi_clamped(0,         0,         "in")
        br = court_to_roi_clamped(COURT_W_M, 0,         "in")
        tr = court_to_roi_clamped(COURT_W_M, COURT_H_M, "in")
        tl = court_to_roi_clamped(0,         COURT_H_M, "in")
        cv2.polylines(roi, [np.array([bl, br, tr, tl], dtype=np.int32)],
                      True, (160, 160, 160), 1, cv2.LINE_AA)

        # Net line (cy = COURT_H_M)
        net_l = court_to_roi_clamped(0,         COURT_H_M, "in")
        net_r = court_to_roi_clamped(COURT_W_M, COURT_H_M, "in")
        cv2.line(roi, net_l, net_r, (100, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(roi, "net", (court_x0, net_y_roi - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (100, 200, 255), 1, cv2.LINE_AA)

        # Outer edge of net-zone strip (cy = COURT_H_M + NET_BUFFER)
        oob_l = court_to_roi_clamped(0,         COURT_H_M + NET_BUFFER, "out")
        oob_r = court_to_roi_clamped(COURT_W_M, COURT_H_M + NET_BUFFER, "out")
        cv2.line(roi, oob_l, oob_r, (0, 100, 200), 1, cv2.LINE_AA)

        # Centre line (x = COURT_W_M / 2)
        cv2.line(roi, court_to_roi_clamped(COURT_W_M / 2, 0,         "in"),
                      court_to_roi_clamped(COURT_W_M / 2, COURT_H_M, "in"),
                 (70, 70, 70), 1, cv2.LINE_AA)

        # Kitchen / NVZ line (2.13 m from baseline)
        cv2.line(roi, court_to_roi_clamped(0,         2.13, "in"),
                      court_to_roi_clamped(COURT_W_M, 2.13, "in"),
                 (70, 70, 70), 1, cv2.LINE_AA)

        # ── Trail ──────────────────────────────────────────────────────────
        pts_roi:   list[tuple[int, int]] = []
        pts_zones: list[str]             = []

        for (cx, cy, zone) in track_points:
            if zone == "uncalib":
                continue
            rp = court_to_roi_clamped(cx, cy, zone)
            pts_roi.append(rp)
            pts_zones.append(zone)

        for i in range(1, len(pts_roi)):
            # Segment colour: use the "worse" zone of its two endpoints
            z_priority = {"out": 2, "net_zone": 1, "in": 0}
            dominant = pts_zones[i] if (
                z_priority.get(pts_zones[i], 0) >= z_priority.get(pts_zones[i - 1], 0)
            ) else pts_zones[i - 1]
            color = ZONE_COLORS.get(dominant, (200, 200, 200))
            cv2.line(roi, pts_roi[i - 1], pts_roi[i], color, 2, cv2.LINE_AA)

        if pts_roi:
            dot_color = ZONE_DOT_COLORS.get(pts_zones[-1], (180, 180, 180))
            cv2.circle(roi, pts_roi[-1], 5, dot_color, -1, cv2.LINE_AA)

        # ── Zone legend inside the map ──────────────────────────────────────
        legend_y = roi_h - 30
        for i, (lbl, bgr) in enumerate(
            [("in", ZONE_COLORS["in"]),
             ("net", ZONE_COLORS["net_zone"]),
             ("out", ZONE_COLORS["out"])]
        ):
            lx = court_x0 + i * 56
            cv2.circle(roi, (lx + 5, legend_y + 5), 4, bgr, -1, cv2.LINE_AA)
            cv2.putText(roi, lbl, (lx + 12, legend_y + 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, bgr, 1, cv2.LINE_AA)

    else:
        # ── Fallback: pixel-ratio scatter (no homography) ──────────────────
        pts = []
        for (cx, cy, _) in track_points:
            # cx/cy are already normalised [0,1] in this branch
            mx = int(np.clip(cx * roi_w, 0, roi_w - 1))
            my = int(np.clip(cy * roi_h, 0, roi_h - 1))
            pts.append((mx, my))
        for i in range(1, len(pts)):
            cv2.line(roi, pts[i - 1], pts[i], (0, 220, 0), 2, cv2.LINE_AA)
        if pts:
            cv2.circle(roi, pts[-1], 5, (0, 0, 255), -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# CSV logging
# ---------------------------------------------------------------------------

def _log_coord(
    ts: float,
    frame_idx: int,
    result: tuple[float, float, float] | None,
) -> None:
    if csv_writer is None or result is None:
        return
    px, py, score = result
    court_xy = _pixel_to_court(px, py)
    zone = _classify_zone(court_xy[0], court_xy[1]) if court_xy else ""
    row = {
        "timestamp_s": f"{ts:.4f}",
        "frame":        frame_idx,
        "pixel_x":      int(px),
        "pixel_y":      int(py),
        "court_x_m":    f"{court_xy[0]:.4f}" if court_xy else "",
        "court_y_m":    f"{court_xy[1]:.4f}" if court_xy else "",
        "score":        f"{score:.4f}",
        "zone":         zone,
    }
    csv_writer.writerow(row)
    csv_file.flush()


# ---------------------------------------------------------------------------
# Camera mode worker
# ---------------------------------------------------------------------------

def _recorder_worker(fps: float, stop_event: threading.Event) -> None:
    interval = 1.0 / fps
    next_t   = time.monotonic()
    while not stop_event.is_set():
        with _display_lock:
            frame = latest_display
        if frame is not None and writer is not None:
            writer.write(frame)
        next_t += interval
        delay   = next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_t = time.monotonic()


def run_camera(camera: CameraCapture) -> None:
    global writer, csv_writer, csv_file, output_file, latest_display

    fps = camera.source_fps
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file  = f"wasb_recording_{stamp}.mp4"
    csv_path     = f"wasb_coords_{stamp}.csv"

    writer = cv2.VideoWriter(
        output_file,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (camera.width, camera.height),
    )
    csv_file   = open(csv_path, "w", newline="")
    csv_writer = csv.DictWriter(
        csv_file,
        fieldnames=["timestamp_s", "frame", "pixel_x", "pixel_y",
                    "court_x_m", "court_y_m", "score", "zone"],
    )
    csv_writer.writeheader()

    print(f"🎥  Recording @ {fps:.1f} fps → {output_file}")
    print(f"📄  Coords     → {csv_path}")

    stop_event = threading.Event()
    rec_thread = threading.Thread(
        target=_recorder_worker, args=(fps, stop_event), daemon=True
    )
    rec_thread.start()

    prev_time = time.time()
    fps_disp  = 0.0
    last_ts   = None
    frame_idx = 0
    t0        = time.time()

    try:
        while True:
            frame, ts = camera.get_frame()
            if frame is None:
                time.sleep(0.005)
                continue
            if ts == last_ts:
                time.sleep(0.002)
                continue
            last_ts    = ts
            frame_idx += 1

            with _infer_lock:
                result = detector.infer(frame)
                hm     = _best_heatmap()

            display = _make_overlay(frame, hm)

            curr      = time.time()
            inst      = 1.0 / max(curr - prev_time, 0.001)
            prev_time = curr
            fps_disp  = 0.9 * fps_disp + 0.1 * inst

            _annotate(display, result, fps_disp, frame_idx)

            with _display_lock:
                latest_display = display

            _publish_jpeg(display)
            _log_coord(curr - t0, frame_idx, result)

    except KeyboardInterrupt:
        print("Ctrl+C — shutting down…")
    finally:
        stop_event.set()
        rec_thread.join(timeout=2.0)
        if writer:
            writer.release()
        if csv_file:
            csv_file.close()
        camera.release()
        print("Saved:", output_file)


# ---------------------------------------------------------------------------
# Video-file mode
# ---------------------------------------------------------------------------

def run_video(camera: CameraCapture) -> None:
    global writer, csv_writer, csv_file, output_file

    fps   = camera.source_fps
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"wasb_recording_{stamp}.mp4"
    csv_path    = f"wasb_coords_{stamp}.csv"

    writer = cv2.VideoWriter(
        output_file,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (camera.width, camera.height),
    )
    csv_file   = open(csv_path, "w", newline="")
    csv_writer = csv.DictWriter(
        csv_file,
        fieldnames=["timestamp_s", "frame", "pixel_x", "pixel_y",
                    "court_x_m", "court_y_m", "score", "zone"],
    )
    csv_writer.writeheader()

    print(f"🎥  Recording @ {fps:.3f} fps → {output_file}")
    print(f"📄  Coords     → {csv_path}")

    prev_time = time.time()
    fps_disp  = 0.0
    frame_idx = 0

    try:
        while True:
            frame, ts = camera.get_frame()
            if frame is None:
                print("End of video.")
                break
            frame_idx += 1
            ts_s       = frame_idx / fps

            result = detector.infer(frame)
            hm     = _best_heatmap()

            display = _make_overlay(frame, hm)

            curr      = time.time()
            inst      = 1.0 / max(curr - prev_time, 0.001)
            prev_time = curr
            fps_disp  = 0.9 * fps_disp + 0.1 * inst

            _annotate(display, result, fps_disp, frame_idx)

            writer.write(display)
            _publish_jpeg(display)
            _log_coord(ts_s, frame_idx, result)

    except KeyboardInterrupt:
        print("Ctrl+C — shutting down…")
    finally:
        if writer:
            writer.release()
        if csv_file:
            csv_file.close()
        camera.release()
        print("Saved:", output_file)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    # Always start fresh — delete any previous homography so corners are
    # re-selected every run.
    _reset_homography()

    video_path = sys.argv[1] if len(sys.argv) > 1 else None
    if video_path:
        print(f"Using video: {video_path}")
        camera = CameraCapture(video_path=video_path)
    else:
        print("Using camera")
        camera = CameraCapture()

    camera.init_camera()
    time.sleep(1)

    flask_thread = threading.Thread(
        target=lambda: app.run(
            host="0.0.0.0",
            port=5000,
            threaded=True,
            debug=False,
            use_reloader=False,
        ),
        daemon=True,
    )
    flask_thread.start()
    print("🌐  Flask → http://0.0.0.0:5000  (calibration: /calibrate)")

    if video_path:
        run_video(camera)
    else:
        run_camera(camera)


if __name__ == "__main__":
    main()

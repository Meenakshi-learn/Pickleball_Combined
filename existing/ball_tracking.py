"""
existing/ball_tracking.py — Ball Detection (Stable Version)
"""

import numpy as np
import cv2
import os

# Safe import
try:
    from ultralytics import YOLO
    model = YOLO(os.path.join(os.path.dirname(__file__), "models/best.pt"))
    MODEL_LOADED = True
except Exception as e:
    print("⚠️ YOLO load failed:", e)
    model = None
    MODEL_LOADED = False


_last_position = None


# ── Color fallback ───────────────────────────────────────────
HSV_LOWER = np.array([20, 100, 100])
HSV_UPPER = np.array([35, 255, 255])


def _detect_ball_color(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 50 < area < 2000:
            x, y, w, h = cv2.boundingRect(cnt)
            if 0.6 < w / float(h) < 1.4:
                if area > best_area:
                    best_area = area
                    best = (x, y, x + w, y + h)

    return best, best_area


# ── Main detection ───────────────────────────────────────────
def detect_ball(frame: np.ndarray):

    global _last_position

    # ── 1. YOLO detection (safe) ─────────────────────
    if MODEL_LOADED:
        try:
            results = model(frame, conf=0.2, device="cuda", verbose=False)[0]

            best_box = None
            best_conf = 0.0

            if results.boxes is not None:
                for box in results.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())

                    # Stability check
                    if _last_position is not None:
                        cx = (x1 + x2) // 2
                        cy = (y1 + y2) // 2
                        dist = np.hypot(cx - _last_position[0], cy - _last_position[1])

                        if dist > 150 and conf < 0.5:
                            continue

                    if conf > best_conf:
                        best_conf = conf
                        best_box = (x1, y1, x2, y2)

            if best_box and best_conf > 0.2:
                x1, y1, x2, y2 = best_box
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                size = (x2 - x1) * (y2 - y1)

                _last_position = (cx, cy)

                return (cx, cy, float(size), float(best_conf))

        except Exception as e:
            print("⚠️ YOLO inference error:", e)

    # ── 2. Color fallback ─────────────────────────────
    box, area = _detect_ball_color(frame)

    if box is not None:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        _last_position = (cx, cy)

        return (cx, cy, float(area), 0.5)

    # ── 3. No detection ───────────────────────────────
    return None

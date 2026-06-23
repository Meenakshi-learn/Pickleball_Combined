from flask import Flask, Response
from datetime import datetime
import threading
import time
import sys

import cv2
import numpy as np

from vision.camera_capture import CameraCapture
from existing.wasb_detector_v2 import WASBDetector


app = Flask(__name__)

detector = WASBDetector()

# ── Preview (MJPEG) state ──────────────────────────────────────────────
_jpeg_cv = threading.Condition()
latest_jpeg = None
_jpeg_seq = 0

# ── Latest inference result (camera mode: produced by a worker thread) ──
_infer_lock = threading.Lock()
latest_result = None      # (x, y, score) or None
latest_heatmap = None     # small sigmoid heatmap (H x W float) or None

# ── Recording state ────────────────────────────────────────────────────
_display_lock = threading.Lock()
latest_display = None     # most recent annotated BGR frame (for the recorder)
writer = None
output_file = None
from collections import deque

track_points = deque(maxlen=25)
detect_count = 0

# =======================================================================
# Flask
# =======================================================================

@app.route("/")
def index():
    return """
    <html>
    <head><title>WASB Live</title></head>
    <body>
        <h2>WASB Tennis TensorRT Live</h2>
        <img src="/video_feed" width="1280">
    </body>
    </html>
    """


def generate():
    # Wait for a NEW frame instead of busy-spinning and re-sending the same
    # bytes thousands of times/sec (which pegs a core and starves the
    # capture/inference threads of the GIL).
    last_seq = -1
    while True:
        with _jpeg_cv:
            _jpeg_cv.wait_for(
                lambda: _jpeg_seq != last_seq,
                timeout=1.0
            )

            if latest_jpeg is None:
                continue

            last_seq = _jpeg_seq
            data = latest_jpeg

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            data +
            b'\r\n'
        )


@app.route("/video_feed")
def video_feed():
    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


def publish_jpeg(display):
    """Encode + publish a frame to the MJPEG stream, waking up viewers."""
    ok, buffer = cv2.imencode(
        ".jpg",
        display,
        [cv2.IMWRITE_JPEG_QUALITY, 70]
    )

    if not ok:
        return

    data = buffer.tobytes()

    global latest_jpeg, _jpeg_seq

    with _jpeg_cv:
        latest_jpeg = data
        _jpeg_seq += 1
        _jpeg_cv.notify_all()


# =======================================================================
# Rendering
# =======================================================================

def best_heatmap():
    """Pick the strongest of the detector's (already-sigmoided) channels."""
    out = detector.last_output

    if out is None:
        return None

    best = out[0, 0]
    best_max = best.max()

    for ch in range(1, out.shape[1]):
        m = out[0, ch].max()
        if m > best_max:
            best = out[0, ch]
            best_max = m

    return best


def make_overlay(frame, heatmap):

    if heatmap is None:
        return frame

    small = np.clip(
        heatmap * 255.0,
        0,
        255
    ).astype(np.uint8)

    small = cv2.GaussianBlur(
        small,
        (9, 9),
        0
    )

    color = cv2.applyColorMap(
        small,
        cv2.COLORMAP_TURBO
    )

    color = cv2.resize(
        color,
        (
            frame.shape[1],
            frame.shape[0]
        )
    )

    return cv2.addWeighted(
        frame,
        0.85,
        color,
        0.15,
        0
    )

def annotate(display, result, fps):

    global track_points

    heat_max = 0.0

    if detector.last_output is not None:
        heat_max = float(
            np.max(detector.last_output)
        )

    if result is not None:
        global detect_count
        detect_count += 1
        x = int(result[0])
        y = int(result[1])
        score = result[2]

        track_points.append((x, y))

        cv2.circle(
            display,
            (x, y),
            15,
            (0, 255, 0),
            3
        )

        cv2.circle(
            display,
            (x, y),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            display,
            f"Peak {score:.1f}",
            (x + 15, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            "DETECTED",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            display,
            "NO DETECTION",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.putText(
        display,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        f"HeatMax: {heat_max:.3f}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )
    cv2.putText(
        display,
        f"Detections: {detect_count}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # tracker map

    MAP = 220

    h, w = display.shape[:2]

    x0 = w - MAP - 20
    y0 = 20

    cv2.rectangle(
        display,
        (x0, y0),
        (x0 + MAP, y0 + MAP),
        (20, 20, 20),
        -1
    )

    cv2.rectangle(
        display,
        (x0, y0),
        (x0 + MAP, y0 + MAP),
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        "Tracker",
        (x0 + 10, y0 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    pts = []

    for px, py in track_points:

        mx = int(
            x0 + (px / w) * MAP
        )

        my = int(
            y0 + (py / h) * MAP
        )

        pts.append((mx, my))

    for i in range(1, len(pts)):

        cv2.line(
            display,
            pts[i - 1],
            pts[i],
            (0, 255, 0),
            2
        )

    if len(pts) > 0:

        cv2.circle(
            display,
            pts[-1],
            5,
            (0, 0, 255),
            -1
        )

# =======================================================================
# Camera mode: inference + recording run on their own threads so the
# preview stays smooth and the recording stays real-time.
# =======================================================================



def recorder_worker(fps, stop_event):
    """Writes the latest annotated frame at a steady real-time cadence.

    Because it ticks on the wall clock (duplicating the current frame when
    inference is slow), the recording's duration always matches real time —
    no fast-forward, regardless of the processing fps.
    """
    interval = 1.0 / fps
    next_t = time.monotonic()

    while not stop_event.is_set():
        with _display_lock:
            frame = latest_display

        if frame is not None and writer is not None:
            writer.write(frame)

        next_t += interval
        delay = next_t - time.monotonic()

        if delay > 0:
            time.sleep(delay)
        else:
            # Fell behind: reset the schedule instead of writing a burst.
            next_t = time.monotonic()


def run_camera(camera):
    global writer, output_file, latest_display

    fps = camera.source_fps  # target camera fps (e.g. 30)

    output_file = (
        "wasb_recording_" +
        datetime.now().strftime("%Y%m%d_%H%M%S") +
        ".mp4"
    )

    writer = cv2.VideoWriter(
        output_file,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (camera.width, camera.height)
    )

    print(f"🎥 Recording real-time @ {fps:.1f} fps:", output_file)

    stop_event = threading.Event()


    rec_thread = threading.Thread(
        target=recorder_worker,
        args=(fps, stop_event),
        daemon=True
    )

    rec_thread.start()

    prev_time = time.time()
    fps_disp = 0.0
    last_ts = None

    try:
        while True:
            frame, ts = camera.get_frame()

            if frame is None:
                time.sleep(0.005)
                continue

            # Skip redrawing when the camera hasn't produced a new frame.
            if ts == last_ts:
                time.sleep(0.002)
                continue

            last_ts = ts

            with _infer_lock:
                result = detector.infer(frame)
                hm = best_heatmap()

            display = make_overlay(frame, hm)

            curr = time.time()
            inst = 1.0 / max(curr - prev_time, 0.001)
            prev_time = curr
            fps_disp = 0.9 * fps_disp + 0.1 * inst

            annotate(display, result, fps_disp)

            with _display_lock:
                latest_display = display

            publish_jpeg(display)

    except KeyboardInterrupt:
        print("Ctrl+C received")

    finally:
        stop_event.set()
        
        rec_thread.join(timeout=2.0)

        if writer is not None:
            writer.release()

        camera.release()
        print("Saved:", output_file)


# =======================================================================
# Video-file mode: process EVERY frame and write at the source fps, so
# the output has the same duration and frame count as the input.
# =======================================================================

def run_video(camera):
    global writer, output_file

    fps = camera.source_fps

    output_file = (
        "wasb_recording_" +
        datetime.now().strftime("%Y%m%d_%H%M%S") +
        ".mp4"
    )

    writer = cv2.VideoWriter(
        output_file,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (camera.width, camera.height)
    )

    print(f"🎥 Recording @ {fps:.3f} fps (matches source):", output_file)

    prev_time = time.time()
    fps_disp = 0.0

    try:
        while True:
            frame, ts = camera.get_frame()

            if frame is None:
                print("End of video")
                break

            result = detector.infer(frame)
            hm = best_heatmap()

            display = make_overlay(frame, hm)

            curr = time.time()
            inst = 1.0 / max(curr - prev_time, 0.001)
            prev_time = curr
            fps_disp = 0.9 * fps_disp + 0.1 * inst

            annotate(display, result, fps_disp)

            # One output frame per source frame → identical duration.
            writer.write(display)

            publish_jpeg(display)

    except KeyboardInterrupt:
        print("Ctrl+C received")

    finally:
        if writer is not None:
            writer.release()

        camera.release()
        print("Saved:", output_file)


# =======================================================================
# Main
# =======================================================================

def main():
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
            use_reloader=False
        ),
        daemon=True
    )

    flask_thread.start()
    print("🌐 Flask running on port 5000")

    if video_path:
        run_video(camera)
    else:
        run_camera(camera)


if __name__ == "__main__":
    main()

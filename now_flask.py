from flask import Flask, Response, request
from collections import deque
import threading
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from vision.camera_capture import CameraCapture
from vision.court_calibrator import CourtCalibrator
from vision.ball_tracker_adapter import BallTrackerAdapter


# -----------------------------------------------------------------------------
# Globals
# -----------------------------------------------------------------------------

app = Flask(__name__)

latest_jpeg = None
trajectory = deque(maxlen=30)

VIDEO_PATH = None

if len(sys.argv) > 1:
    VIDEO_PATH = sys.argv[1]

clicked_points = []
calibrated = False

calibrator = CourtCalibrator()
ball_tracker = None

writer = None
output_file = None


# -----------------------------------------------------------------------------
# Flask Routes
# -----------------------------------------------------------------------------

@app.route("/")
def index():

    return """
<html>
<head>
<title>Pickleball Calibration</title>
</head>

<body>

<h2>Pickleball Court Calibration</h2>

<p>
Click the court corners in this order:
<br>
1. Bottom Left
<br>
2. Bottom Right
<br>
3. Top Right
<br>
4. Top Left
</p>

<img id="video"
     src="/video_feed"
     width="1280">

<script>

const img = document.getElementById("video");

img.addEventListener("click", function(e){

    const rect = img.getBoundingClientRect();

    const x = Math.round(e.clientX - rect.left);
    const y = Math.round(e.clientY - rect.top);

    fetch("/click", {

        method: "POST",

        headers: {
            "Content-Type":"application/json"
        },

        body: JSON.stringify({
            x:x,
            y:y
        })

    });

});

</script>

</body>
</html>
"""


@app.route("/click", methods=["POST"])
def click():

    global clicked_points
    global calibrated
    global ball_tracker
    global writer
    global output_file

    data = request.get_json()

    x = int(data["x"])
    y = int(data["y"])

    clicked_points.append([x, y])

    print(f"Clicked: {x}, {y}")

    if len(clicked_points) == 4:

        calibrator.calibrate_manual(
            np.array(clicked_points, dtype=np.float32)
        )

        ball_tracker = BallTrackerAdapter(
            calibrator,
            "A"
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        output_file = f"debug_{timestamp}.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_file,
            fourcc,
            30,
            (1280, 720)
        )

        calibrated = True

        print("✅ Calibration complete")
        print("🎥 Recording:", output_file)

    return {"status": "ok"}


@app.route("/reset")
def reset():

    global clicked_points
    global calibrated
    global ball_tracker

    clicked_points = []
    calibrated = False
    ball_tracker = None

    print("🔄 Calibration reset")

    return "reset"


def generate():

    global latest_jpeg

    while True:

        if latest_jpeg is None:
            time.sleep(0.01)
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + latest_jpeg +
            b'\r\n'
        )


@app.route("/video_feed")
def video_feed():

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# -----------------------------------------------------------------------------
# Drawing
# -----------------------------------------------------------------------------

def draw_court(frame, calibrator):

    corners = [
        (-10, -22),
        (10, -22),
        (10, 22),
        (-10, 22)
    ]

    pts = np.array(
        [calibrator.court_to_pixel(x, y)
         for x, y in corners],
        dtype=np.int32
    )

    cv2.polylines(
        frame,
        [pts],
        True,
        (255, 0, 0),
        2
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():

    global latest_jpeg
    global calibrated
    global ball_tracker
    global writer

    if VIDEO_PATH:
        print(f"📹 Using video: {VIDEO_PATH}")
        camera = CameraCapture(
            video_path=VIDEO_PATH
        )
    else:
        print("🎥 Using CSI Camera")
        camera = CameraCapture()

    camera.init_camera()

    time.sleep(1)

    frame, _ = camera.get_frame()

    if frame is None:
        raise RuntimeError(
            "Failed to get first frame"
        )

    print("Frame:", frame.shape)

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

    prev_time = time.time()
    fps = 0

    try:

        while True:

            frame, ts = camera.get_frame()

            if frame is None:

                if VIDEO_PATH:
                    print("🎉 Video ended")
                    break

                continue

            ball = None

            if calibrated and ball_tracker is not None:

                draw_court(
                    frame,
                    calibrator
                )

                ball = ball_tracker.process_frame(
                    frame,
                    ts
                )

            else:

                cv2.putText(
                    frame,
                    "WAITING FOR CALIBRATION",
                    (100, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

            if ball:

                bx = int(ball.pixel_x)
                by = int(ball.pixel_y)

                trajectory.append(
                    (bx, by)
                )

                cv2.circle(
                    frame,
                    (bx, by),
                    6,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    frame,
                    f"Conf: {ball.confidence:.2f}",
                    (bx + 10, by - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1
                )

            for i in range(
                1,
                len(trajectory)
            ):

                cv2.line(
                    frame,
                    trajectory[i - 1],
                    trajectory[i],
                    (0, 255, 255),
                    2
                )

            curr = time.time()

            inst = 1.0 / max(
                curr - prev_time,
                0.001
            )

            prev_time = curr

            fps = (
                0.9 * fps +
                0.1 * inst
            )

            cv2.putText(
                frame,
                f"FPS: {fps:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            if writer is not None:
                writer.write(frame)

            ok, buffer = cv2.imencode(
                ".jpg",
                frame
            )

            if ok:
                latest_jpeg = (
                    buffer.tobytes()
                )

    except KeyboardInterrupt:

        print("Ctrl+C received")

    finally:

        if writer is not None:
            writer.release()

        camera.release()

        print(
            "✅ Recording saved:",
            output_file
        )


if __name__ == "__main__":
    main()

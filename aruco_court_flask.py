from flask import Flask, Response
import threading
import time
import cv2
import numpy as np

from vision.camera_capture import CameraCapture

# --------------------------------------------------
# Flask
# --------------------------------------------------

app = Flask(__name__)

latest_jpeg = None
homography = None

# --------------------------------------------------
# ArUco Setup
# --------------------------------------------------

aruco_dict = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

aruco_params = cv2.aruco.DetectorParameters_create()

# --------------------------------------------------
# Court Coordinates
# Marker placement:
#
# ID0 -------- ID1
#  |            |
#  |            |
# ID3 -------- ID2
#
# --------------------------------------------------

COURT_POINTS = {
    0: [0, 0],
    1: [610, 0],
    2: [610, 1341],
    3: [0, 1341]
}

# --------------------------------------------------
# Flask Routes
# --------------------------------------------------

@app.route("/")
def index():

    return """
    <html>
    <head>
        <title>ArUco Court Calibration</title>

        <style>
            body{
                margin:0;
                background:black;
                text-align:center;
            }

            img{
                width:100%;
                max-width:1280px;
                height:auto;
            }
        </style>

    </head>

    <body>

        <h2 style="color:white;">
            Pickleball Court Calibration
        </h2>

        <img src="/video_feed">

    </body>
    </html>
    """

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

# --------------------------------------------------
# Draw Court
# --------------------------------------------------

def draw_court(frame, H):

    try:

        court = np.array([
            [0, 0],
            [610, 0],
            [610, 1341],
            [0, 1341]
        ], dtype=np.float32)

        court = court.reshape(-1, 1, 2)

        projected = cv2.perspectiveTransform(
            court,
            np.linalg.inv(H)
        )

        projected = projected.astype(np.int32)

        cv2.polylines(
            frame,
            [projected],
            True,
            (0, 255, 0),
            4
        )

    except:
        pass

# --------------------------------------------------
# Processing Thread
# --------------------------------------------------

def process_frames():

    global latest_jpeg
    global homography

    print("Starting camera...")

    camera = CameraCapture()
    camera.init_camera()

    time.sleep(2)

    while True:

        frame, ts = camera.get_frame()

        if frame is None:
            continue

        corners, ids, rejected = cv2.aruco.detectMarkers(
            frame,
            aruco_dict,
            parameters=aruco_params
        )

        if ids is not None:

            cv2.aruco.drawDetectedMarkers(
                frame,
                corners,
                ids
            )

            detected = {}

            for i in range(len(ids)):

                marker_id = int(ids[i][0])

                center = corners[i][0].mean(axis=0)

                detected[marker_id] = center

                cx = int(center[0])
                cy = int(center[1])

                cv2.putText(
                    frame,
                    f"ID:{marker_id}",
                    (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,255),
                    2
                )

            visible_ids = sorted(list(detected.keys()))

            cv2.putText(
                frame,
                f"Visible: {visible_ids}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,255,0),
                2
            )

            if all(x in detected for x in [0,1,2,3]):

                image_pts = np.array([
                    detected[0],
                    detected[1],
                    detected[2],
                    detected[3]
                ], dtype=np.float32)

                world_pts = np.array([
                    COURT_POINTS[0],
                    COURT_POINTS[1],
                    COURT_POINTS[2],
                    COURT_POINTS[3]
                ], dtype=np.float32)

                homography, _ = cv2.findHomography(
                    image_pts,
                    world_pts
                )

                cv2.putText(
                    frame,
                    "CALIBRATED",
                    (20,90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0,255,0),
                    3
                )

        else:

            cv2.putText(
                frame,
                "SHOW IDs 0,1,2,3",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                2
            )

        if homography is not None:
            draw_court(frame, homography)

        ok, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

        if ok:
            latest_jpeg = buffer.tobytes()

# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    threading.Thread(
        target=process_frames,
        daemon=True
    ).start()

    print("Open browser:")
    print("http://<JETSON-IP>:5000")

    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True,
        debug=False
    )

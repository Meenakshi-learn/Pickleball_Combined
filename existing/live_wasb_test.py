import cv2
import sys
import os
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)
from collections import deque

from wasb_detector import WASBDetector
from vision.camera_capture import _gstreamer_pipeline
from shared.config import cfg

trajectory = deque(maxlen=50)

detector = WASBDetector()

pipeline = _gstreamer_pipeline(
    sensor_id=cfg.camera.index,
    width=cfg.camera.width,
    height=cfg.camera.height,
    fps=cfg.camera.fps,
)

print("Opening camera...")
print(pipeline)

cap = cv2.VideoCapture(
    pipeline,
    cv2.CAP_GSTREAMER
)

if not cap.isOpened():
    print("FAILED TO OPEN GSTREAMER CAMERA")
    exit(1)

print("Camera opened")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame read failed")
        break

    result = detector.infer(frame)

    if result is not None:

        x, y, score = result

        x = int(x)
        y = int(y)

        trajectory.append((x, y))

        cv2.circle(
            frame,
            (x, y),
            10,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{score:.2f}",
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    for i in range(1, len(trajectory)):

        cv2.line(
            frame,
            trajectory[i - 1],
            trajectory[i],
            (0, 255, 255),
            2
        )

    cv2.imshow("LIVE WASB TEST", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()

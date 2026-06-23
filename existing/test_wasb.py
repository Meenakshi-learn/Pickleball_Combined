import cv2
import time
from collections import deque

from wasb_detector import WASBDetector

VIDEO_PATH = "/home/univision1/pick-arch/pick-arch/compressed.mp4"

detector = WASBDetector()

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("FAILED TO OPEN:", VIDEO_PATH)
    exit(1)

trajectory = deque(maxlen=50)

frame_id = 0

prev_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_id += 1

    result = detector.infer(frame)

    current_time = time.time()
    fps = 1.0 / max(current_time - prev_time, 1e-6)
    prev_time = current_time

    if result is not None:

        x, y, score = result

        x = int(x)
        y = int(y)

        trajectory.append((x, y))

        # Ball marker
        cv2.circle(
            frame,
            (x, y),
            10,
            (0, 255, 0),
            2
        )

        cv2.circle(
            frame,
            (x, y),
            2,
            (0, 0, 255),
            -1
        )

        # Confidence text
        cv2.putText(
            frame,
            f"Conf: {score:.2f}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        print(
            f"Frame {frame_id}: "
            f"x={x}, y={y}, score={score:.2f}"
        )

    # Draw trajectory
    for i in range(1, len(trajectory)):

        pt1 = trajectory[i - 1]
        pt2 = trajectory[i]

        cv2.line(
            frame,
            pt1,
            pt2,
            (0, 255, 255),
            2
        )

    # FPS
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    # Frame number
    cv2.putText(
        frame,
        f"Frame: {frame_id}",
        (10, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    cv2.imshow("WASB Tennis Detector", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()

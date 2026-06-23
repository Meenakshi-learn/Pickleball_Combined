import sys
import cv2
import time
from collections import deque
from existing.wasb_detector_v2 import WASBDetector
from vision.camera_capture import CameraCapture

trajectory = deque(maxlen=50)

VIDEO_PATH = None

if len(sys.argv) > 1:
    VIDEO_PATH = sys.argv[1]

detector = WASBDetector()

# --------------------------------------------------
# Input source
# --------------------------------------------------

if VIDEO_PATH:
    print(f"📹 Using video: {VIDEO_PATH}")
    camera = CameraCapture(video_path=VIDEO_PATH)
else:
    print("🎥 Using CSI Camera")
    camera = CameraCapture()

camera.init_camera()

time.sleep(1)

# --------------------------------------------------
# Recording
# --------------------------------------------------

timestamp = time.strftime("%Y%m%d_%H%M%S")

output_file = f"wasb_debug_{timestamp}.mp4"

writer = cv2.VideoWriter(
    output_file,
    cv2.VideoWriter_fourcc(*"mp4v"),
    30,
    (1280, 720)
)

print("🎥 Recording:", output_file)

# --------------------------------------------------
# FPS
# --------------------------------------------------

prev_time = time.time()
fps = 0

# --------------------------------------------------
# Main loop
# --------------------------------------------------

try:

    while True:

        frame, ts = camera.get_frame()

        if frame is None:

            if VIDEO_PATH:
                continue

            continue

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

            cv2.circle(
                frame,
                (x, y),
                3,
                (0, 0, 255),
                -1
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

        # trajectory

        for i in range(1, len(trajectory)):

            cv2.line(
                frame,
                trajectory[i - 1],
                trajectory[i],
                (0, 255, 255),
                2
            )

        # fps

        curr = time.time()

        inst = 1.0 / max(curr - prev_time, 0.001)

        prev_time = curr

        fps = 0.9 * fps + 0.1 * inst

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        writer.write(frame)

        cv2.imshow("WASB Detector", frame)

        key = cv2.waitKey(1)

        if key == 27:
            break

except KeyboardInterrupt:

    pass

finally:

    writer.release()

    camera.release()

    cv2.destroyAllWindows()

    print("✅ Saved:", output_file)

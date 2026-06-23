import sys
import cv2
import time
import numpy as np

from existing.wasb_detector_v2 import WASBDetector
from vision.camera_capture import CameraCapture

trajectory = []


def draw_overlay(frame, heatmap):

    h, w = frame.shape[:2]

    hm = cv2.resize(
        heatmap,
        (w, h)
    )

    hm = np.clip(
        hm * 255,
        0,
        255
    ).astype(np.uint8)

    hm = cv2.applyColorMap(
        hm,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        frame,
        0.7,
        hm,
        0.3,
        0
    )

    return overlay


def main():

    detector = WASBDetector()

    video_path = None

    if len(sys.argv) > 1:
        video_path = sys.argv[1]

    camera = CameraCapture(video_path)

    camera.init_camera()

    prev_time = time.time()
    fps = 0

    while True:

        frame, ts = camera.get_frame()

        if frame is None:
            continue

        result = detector.infer(frame)

        heatmap = detector._sigmoid(
            detector.h_output.copy()
        )[0, 2]

        display = frame.copy()

        if result is not None:

            x, y, score = result

            x = int(x)
            y = int(y)

            trajectory.append((x, y))

            if len(trajectory) > 50:
                trajectory.pop(0)

            cv2.circle(
                display,
                (x, y),
                8,
                (0, 255, 0),
                -1
            )

            cv2.putText(
                display,
                f"Score {score:.2f}",
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        for i in range(1, len(trajectory)):

            cv2.line(
                display,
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
            display,
            f"FPS {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        overlay = draw_overlay(
            frame,
            heatmap
        )

        cv2.imshow(
            "WASB Detector",
            display
        )

        cv2.imshow(
            "WASB Heatmap Overlay",
            overlay
        )

        key = cv2.waitKey(1)

        if key == 27:
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

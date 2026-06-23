import cv2
import time

from vision.camera_capture import CameraCapture
from vision.court_calibrator import CourtCalibrator
from vision.ball_tracker_adapter import BallTrackerAdapter
from vision.player_tracker_adapter import PlayerTrackerAdapter

VIDEO_PATH = "compressed.mp4"  # change if needed


def main():

    camera = CameraCapture(video_path=VIDEO_PATH)
    camera.init_camera()

    calibrator = CourtCalibrator()

    # --- Calibration ---
    frames = []
    for _ in range(10):
        frame, _ = camera.get_frame()
        if frame is not None:
            frames.append(frame)
        time.sleep(0.05)

    calibrator.calibrate(frames)

    ball_tracker = BallTrackerAdapter(calibrator, "A")
    player_tracker = PlayerTrackerAdapter(calibrator, "A")

    print("🚀 Starting visualization... Press 'q' to quit")

    while True:
        frame, ts = camera.get_frame()

        if frame is None:
            continue

        # --- Ball Detection ---
        ball = ball_tracker.process_frame(frame, ts)

        if ball:
            cv2.circle(frame, (int(ball.pixel_x), int(ball.pixel_y)), 10, (0, 0, 255), 2)
            cv2.putText(frame, "BALL", (int(ball.pixel_x), int(ball.pixel_y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # --- Player Detection ---
        players = player_tracker.process_frame(frame, ts)

        for p in players:
            x1, y1, x2, y2 = p.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "PLAYER", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # --- Display ---
        cv2.imshow("Vision Debug", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

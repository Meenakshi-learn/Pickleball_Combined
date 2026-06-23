import cv2
import time
import numpy as np

from vision.camera_capture import CameraCapture
from vision.court_calibrator import CourtCalibrator
from vision.ball_tracker_adapter import BallTrackerAdapter
from vision.player_tracker_adapter import PlayerTrackerAdapter

VIDEO_PATH = "fixed.mp4"

clicked_points = []

def mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append([x, y])
        print(f"Clicked: {x}, {y}")


def manual_calibration(frame, calibrator):
    global clicked_points
    clicked_points = []

    cv2.namedWindow("Select Court", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Select Court", 1280, 720)
    cv2.setMouseCallback("Select Court", mouse_click)

    print("\nClick 4 points:")
    print("BL → BR → TR → TL")

    while True:
        temp = frame.copy()
        for p in clicked_points:
            cv2.circle(temp, tuple(p), 5, (0, 0, 255), -1)

        cv2.imshow("Select Court", temp)

        if len(clicked_points) == 4:
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyWindow("Select Court")

    calibrator.calibrate_manual(np.array(clicked_points, dtype=np.float32))
    print("✅ Calibration done")


def draw_court(frame, calibrator):
    corners = [(-10,-22),(10,-22),(10,22),(-10,22)]
    pts = np.array([calibrator.court_to_pixel(x,y) for x,y in corners], dtype=np.int32)
    cv2.polylines(frame, [pts], True, (255,0,0), 2)


def main():

    camera = CameraCapture(video_path=VIDEO_PATH)
    camera.init_camera()

    time.sleep(1)
    frame, _ = camera.get_frame()

    print("Frame:", frame.shape)

    calibrator = CourtCalibrator()
    manual_calibration(frame, calibrator)

    ball_tracker = BallTrackerAdapter(calibrator, "A")
    player_tracker = None

    cv2.namedWindow("FINAL OUTPUT", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("FINAL OUTPUT", 1280, 720)

    prev_time = time.time()
    fps = 0

    while True:

        frame, ts = camera.get_frame()
        if frame is None:
            continue

        draw_court(frame, calibrator)

        # BALL
        ball = ball_tracker.process_frame(frame, ts)
        if ball:
            cv2.circle(frame, (int(ball.pixel_x), int(ball.pixel_y)), 6, (0,0,255), -1)

        # PLAYERS
        players = player_tracker.process_frame(frame, ts)
        for p in players:
            x1,y1,x2,y2 = p.bbox
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

        # FPS
        curr = time.time()
        inst = 1/(curr - prev_time)
        prev_time = curr
        fps = 0.9*fps + 0.1*inst

        cv2.putText(frame, f"FPS: {fps:.2f}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("FINAL OUTPUT", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

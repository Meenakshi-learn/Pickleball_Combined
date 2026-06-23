import cv2
import time
import numpy as np

from vision.camera_capture import CameraCapture
from vision.court_calibrator import CourtCalibrator
from vision.ball_tracker_adapter import BallTrackerAdapter
from vision.player_tracker_adapter import PlayerTrackerAdapter

from detection.bounce_detector import BounceDetector
from detection.fault_detector import FaultDetector
from detection.serve_detector import ServeDetector


VIDEO_PATH = "compressed.mp4"


# ─────────────────────────────────────────
# MANUAL POINT SELECTION
# ─────────────────────────────────────────
clicked_points = []

def mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append([x, y])
        print(f"Clicked: {x}, {y}")


def manual_calibration(frame, calibrator):
    global clicked_points
    clicked_points = []

    cv2.namedWindow("Select Court")
    cv2.setMouseCallback("Select Court", mouse_click)

    print("\nClick 4 points in order:")
    print("1. Bottom-Left")
    print("2. Bottom-Right")
    print("3. Top-Right")
    print("4. Top-Left")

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

    pixel_points = np.array(clicked_points, dtype=np.float32)
    calibrator.calibrate_manual(pixel_points)

    print("✅ Manual calibration done")


# ─────────────────────────────────────────
# DRAW COURT
# ─────────────────────────────────────────
def draw_court(frame, calibrator):

    corners = [
        (-10, -22),
        (10, -22),
        (10, 22),
        (-10, 22)
    ]

    pts = [calibrator.court_to_pixel(x, y) for x, y in corners]
    pts = np.array(pts, dtype=np.int32)

    cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 0), thickness=2)


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():

    camera = CameraCapture(VIDEO_PATH)
    camera.init_camera()

    time.sleep(1)
    frame, ts = camera.get_frame()

    calibrator = CourtCalibrator()
    manual_calibration(frame, calibrator)

    ball_tracker = BallTrackerAdapter(calibrator, "A")
    player_tracker = PlayerTrackerAdapter(calibrator, "A")

    # 🔥 NEW: DETECTORS
    bounce_detector = BounceDetector(calibrator, "A")
    fault_detector = FaultDetector(calibrator=None, device_id="A")  # IMPORTANT
    serve_detector = ServeDetector()

    serve_detector.set_serve_info("PLAYER_NEAR", "RIGHT")

    print("🚀 Running STAGE 3 DEBUG")

    while True:

        frame, ts = camera.get_frame()

        if frame is None:
            continue

        # COURT
        draw_court(frame, calibrator)

        # BALL
        ball = ball_tracker.process_frame(frame, ts)
        trajectory = ball_tracker.get_trajectory()

        bounce = None
        if ball:
            # Draw ball
            cv2.circle(frame, (int(ball.pixel_x), int(ball.pixel_y)),
                       6, (0, 0, 255), -1)

            # Draw trajectory
            for i in range(1, len(trajectory)):
                p1 = trajectory[i - 1]
                p2 = trajectory[i]

                pt1 = (int(p1.pixel_x), int(p1.pixel_y))
                pt2 = (int(p2.pixel_x), int(p2.pixel_y))

                cv2.line(frame, pt1, pt2, (0, 255, 255), 2)

            # 🔥 Bounce detection
            bounce = bounce_detector.process_frame(ball, trajectory)

        bounce_count = bounce_detector.get_bounce_count()

        # 🔥 Fault detection
        fault = fault_detector.process_frame(ball, bounce, bounce_count)

        # PLAYERS
        players = player_tracker.process_frame(frame, ts)
        for p in players:
            x1, y1, x2, y2 = p.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          (0, 255, 0), 2)

        # ─────────────────────────────
        # 🔥 VISUALIZE DETECTION
        # ─────────────────────────────

        # Bounce
        if bounce:
            cv2.putText(frame, f"BOUNCE: {bounce.zone}",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

            cv2.circle(frame,
                       (int(ball.pixel_x), int(ball.pixel_y)),
                       12, (0, 255, 255), 2)

        # Fault
        if fault:
            cv2.putText(frame, f"FAULT: {fault.fault_type}",
                        (20, 90), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

        # Serve detection
        serve_event = serve_detector.process_frame(ball, players[0] if players else None)

        if serve_event:
            cv2.putText(frame, "SERVE INITIATED",
                        (20, 130), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 0), 2)

        if bounce:
            serve_result = serve_detector.process_landing(bounce)
            if serve_result:
                cv2.putText(frame, f"SERVE: {serve_result.type}",
                            (20, 170), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 0), 2)

        # Debug info
        cv2.putText(frame, f"Bounce Count: {bounce_count}",
                    (20, 210), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

        # Show
        cv2.imshow("STAGE 3 DEBUG", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

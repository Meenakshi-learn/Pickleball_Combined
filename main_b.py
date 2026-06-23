"""
main_b.py — Jetson-B Orchestrator

RUNS ON: B only

Boots the vision and detection pipeline, runs the main processing
loop at 30fps, and publishes all detected events to Jetson-A via
ZeroMQ. Jetson-B does NOT run the game engine, web server, GPIO
handler, or logger — those are A-only modules.

DATA FLOW:
  Orchestrates vision + detection + transport modules.
  All events are published to Jetson-A for game engine processing.

BOOT SEQUENCE (in boot()):
  1. Load config, verify device.role == "B"
  2. Init health monitor
  3. Init camera, run warmup
  4. Init court calibrator, run initial calibration
  5. Init ball tracker adapter
  6. Init player tracker adapter
  7. Init bounce detector
  8. Init fault detector
  9. Init ZMQ publisher (event port) and subscriber (state port from A)
  10. Sync clock with A
  11. Start periodic clock sync
  12. Start health monitoring
  13. Start background recalibration
  14. Publish DEVICE_READY event

MAIN LOOP (in run(), 30fps target):
  Each frame, execute these 10 steps:
  1. Get frame from camera
  2. Process ball detection -> BallDetection
  3. Process player detection -> list[PlayerDetection]
  4. Run bounce detector -> BounceEvent | None
  5. Run fault detector -> FaultEvent | None
  6. Adjust timestamps by clock offset
  7. Publish detected events to A
  8. Receive game state from A (for dashboard sync, optional)
  9. Send heartbeat
  10. Sleep to maintain frame rate
"""

import sys
import time

from shared.config import cfg
from shared.events import Event, BOUNCE_DETECTED, DEVICE_READY
from vision.camera_capture import CameraCapture
from vision.court_calibrator import CourtCalibrator
from vision.ball_tracker_adapter import BallTrackerAdapter
from vision.player_tracker_adapter import PlayerTrackerAdapter
from detection.bounce_detector import BounceDetector
from detection.fault_detector import FaultDetector
from transport.messaging import (
    init_publisher, init_subscriber, publish_event,
    receive_state, send_heartbeat,
)
from transport.clock_sync import sync_clock, get_offset, start_periodic_sync
from infra.health_monitor import HealthMonitor

# ── Module-level references (set during boot) ───────────────────────────────

_camera: CameraCapture | None = None
_calibrator: CourtCalibrator | None = None
_ball_tracker: BallTrackerAdapter | None = None
_player_tracker: PlayerTrackerAdapter | None = None
_bounce_detector: BounceDetector | None = None
_fault_detector: FaultDetector | None = None
_health_monitor: HealthMonitor | None = None
_pub_socket = None
_sub_socket = None

FRAME_INTERVAL = 1.0 / cfg.camera.fps  # target seconds per frame


def boot() -> None:
    """
    Boot sequence: initialize vision + detection + transport modules.

    IMPLEMENTATION STEPS:
      1. Verify cfg.device.role == "B", abort if not
      2. Init HealthMonitor("B")
      3. Init CameraCapture, call init_camera()
      4. Grab 5 frames for calibration
      5. Init CourtCalibrator, call calibrate(frames)
      6. Init BallTrackerAdapter(calibrator, "B")
      7. Init PlayerTrackerAdapter(calibrator, "B")
      8. Init BounceDetector(calibrator, "B")
      9. Init FaultDetector(calibrator, "B")
      10. Init ZMQ: publisher on event_port, subscriber to A's state_port
      11. Sync clock: sync_clock(A_ip, clock_port)
      12. Start periodic clock sync
      13. Start health monitoring, set FPS source
      14. Start background recalibration
      15. Publish DEVICE_READY event
    """
    raise NotImplementedError("Boot vision + detection + transport modules")


def run() -> None:
    """
    Main processing loop — runs at 30fps.

    IMPLEMENTATION STEPS (per frame):
      1. frame, ts = _camera.get_frame()
         If frame is None: continue
      2. ball = _ball_tracker.process_frame(frame, ts)
      3. players = _player_tracker.process_frame(frame, ts)
      4. bounce = None
         If ball is not None:
           trajectory = _ball_tracker.get_trajectory()
           bounce = _bounce_detector.process_frame(ball, trajectory)
      5. fault = None
         If ball is not None or bounce is not None:
           fault = _fault_detector.process_frame(
               ball, bounce, _bounce_detector.get_bounce_count())
      6. Adjust timestamps: offset = get_offset()
         For each event to publish, add offset to timestamp
      7. Publish events: for each non-None event (bounce, fault):
           Create Event envelope, call publish_event(_pub_socket, event)
      8. Receive game state from A (optional): receive_state(_sub_socket)
      9. send_heartbeat(_pub_socket, "B")
      10. Sleep to maintain FRAME_INTERVAL
    """
    raise NotImplementedError("Main 30fps processing loop with event publishing")


def shutdown() -> None:
    """
    Graceful shutdown: release all resources.

    IMPLEMENTATION STEPS:
      1. Stop health monitor
      2. Stop recalibration
      3. Release camera
      4. Close ZMQ sockets
    """
    raise NotImplementedError("Graceful shutdown of all modules")


if __name__ == "__main__":
    try:
        boot()
        run()
    except KeyboardInterrupt:
        print("\nShutting down Jetson-B...")
    finally:
        shutdown()

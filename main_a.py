"""
main_a.py — Jetson-A Orchestrator

RUNS ON: A only

Boots all modules, runs the main processing loop at 30fps, and
orchestrates the full game pipeline. Jetson-A is the "brain" — it
runs the game engine, web dashboard, GPIO handler, and logger in
addition to the shared vision and detection pipeline.

DATA FLOW:
  Orchestrates all modules. See individual module docstrings for
  detailed data flow.

BOOT SEQUENCE (in boot()):
  1. Load config, verify device.role == "A"
  2. Init logger
  3. Init health monitor
  4. Init camera, run warmup
  5. Init court calibrator, run initial calibration
  6. Init ball tracker adapter
  7. Init player tracker adapter
  8. Init bounce detector
  9. Init serve detector
  10. Init fault detector
  11. Init game state manager
  12. Init game engine
  13. Init ZMQ publisher (state port) and subscriber (event port from B)
  14. Start clock sync server
  15. Start web server
  16. Init GPIO handler
  17. Start health monitoring
  18. Start background recalibration
  19. Publish DEVICE_READY event

MAIN LOOP (in run(), 30fps target):
  Each frame, execute these 13 steps:
  1. Get frame from camera
  2. Process ball detection -> BallDetection
  3. Process player detection -> list[PlayerDetection]
  4. Run bounce detector -> BounceEvent | None
  5. Run fault detector -> FaultEvent | None
  6. Run serve detector -> Event | None
  7. Receive events from B via messaging
  8. Feed B's events to game engine arbiter
  9. Feed local events to game engine
  10. Update engine with latest ball + player positions
  11. Publish game state to B
  12. Send heartbeat
  13. Sleep to maintain frame rate
"""

import sys
import time

from shared.config import cfg
from shared.events import (
    Event, BOUNCE_DETECTED, SERVE_INITIATED, SERVE_LEGAL, SERVE_FAULT,
    OOB_FAULT, DOUBLE_BOUNCE_FAULT, NET_FAULT, TRACKING_LOST,
    GAME_START, GAME_RESET, GAME_PAUSE, MANUAL_OVERRIDE,
    DEVICE_READY, CALIBRATION_COMPLETE,
)
from vision.camera_capture import CameraCapture
from vision.court_calibrator import CourtCalibrator
from vision.ball_tracker_adapter import BallTrackerAdapter
from vision.player_tracker_adapter import PlayerTrackerAdapter
from detection.bounce_detector import BounceDetector
from detection.serve_detector import ServeDetector
from detection.fault_detector import FaultDetector
from engine.game_engine import GameEngine
from engine.game_state import GameStateManager
from transport.messaging import (
    init_publisher, init_subscriber, publish_event,
    receive_events, publish_state, send_heartbeat,
)
from transport.clock_sync import start_server as start_clock_server
from web.web_server import start_server as start_web_server
from infra.health_monitor import HealthMonitor
from infra.gpio_handler import GpioHandler
from infra.logger import MatchLogger

# ── Module-level references (set during boot) ───────────────────────────────

_camera: CameraCapture | None = None
_calibrator: CourtCalibrator | None = None
_ball_tracker: BallTrackerAdapter | None = None
_player_tracker: PlayerTrackerAdapter | None = None
_bounce_detector: BounceDetector | None = None
_serve_detector: ServeDetector | None = None
_fault_detector: FaultDetector | None = None
_game_state: GameStateManager | None = None
_game_engine: GameEngine | None = None
_health_monitor: HealthMonitor | None = None
_gpio_handler: GpioHandler | None = None
_logger: MatchLogger | None = None
_pub_socket = None
_sub_socket = None

FRAME_INTERVAL = 1.0 / cfg.camera.fps  # target seconds per frame


def boot() -> None:
    """
    Boot sequence: initialize all modules in dependency order.

    IMPLEMENTATION STEPS:
      1. Verify cfg.device.role == "A", abort if not
      2. Init MatchLogger, call init_log()
      3. Init HealthMonitor("A")
      4. Init CameraCapture, call init_camera()
      5. Grab 5 frames for calibration
      6. Init CourtCalibrator, call calibrate(frames)
      7. Init BallTrackerAdapter(calibrator, "A")
      8. Init PlayerTrackerAdapter(calibrator, "A")
      9. Init BounceDetector(calibrator, "A")
      10. Init ServeDetector()
      11. Init FaultDetector(calibrator, "A")
      12. Init GameStateManager()
      13. Init GameEngine(game_state)
      14. Init ZMQ: publisher on state_port, subscriber to B's event_port
      15. Start clock sync server on clock_port
      16. Start web server on web.port
      17. Init GpioHandler with button callback
      18. Start health monitoring, set FPS source
      19. Start background recalibration
      20. Publish DEVICE_READY event
    """
    raise NotImplementedError("Boot all modules in dependency order")


def run() -> None:
    """
    Main processing loop — runs at 30fps.

    IMPLEMENTATION STEPS (per frame):
      1. frame, ts = _camera.get_frame()
         If frame is None: continue (camera hiccup)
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
      6. serve_event = None
         If _game_engine.get_phase() in (AWAITING_SERVE, SERVE_IN_FLIGHT):
           server = _player_tracker.get_player(
               _game_state._score.serving_player)
           serve_event = _serve_detector.process_frame(ball, server)
      7. b_events = receive_events(_sub_socket)
      8. If b_events: _game_engine.process_events_from_b(b_events)
      9. For each local event (bounce, fault, serve_event):
           if not None: _game_engine.process_event(event)
      10. _game_engine.set_last_ball(ball) if ball
          _game_engine.set_last_players(players)
      11. publish_state(_pub_socket, _game_state.get_state())
      12. send_heartbeat(_pub_socket, "A")
      13. Sleep to maintain FRAME_INTERVAL
    """
    raise NotImplementedError("Main 30fps processing loop")


def shutdown() -> None:
    """
    Graceful shutdown: release all resources.

    IMPLEMENTATION STEPS:
      1. Stop health monitor
      2. Stop recalibration
      3. Release camera
      4. Cleanup GPIO
      5. Finalize logger
      6. Close ZMQ sockets
    """
    raise NotImplementedError("Graceful shutdown of all modules")


def _on_button_press(press_type: str) -> None:
    """
    GPIO button callback — route short/long press to game engine.

    Args:
        press_type: "short" or "long".

    IMPLEMENTATION STEPS:
      1. If press_type == "short":
         Create GAME_START event if IDLE, else MANUAL_OVERRIDE
      2. If press_type == "long":
         Create GAME_RESET event
      3. Send event to _game_engine.process_event()
    """
    raise NotImplementedError("Route button press to game engine")


if __name__ == "__main__":
    try:
        boot()
        run()
    except KeyboardInterrupt:
        print("\nShutting down Jetson-A...")
    finally:
        shutdown()

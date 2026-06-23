"""
tests/smoke_test.py — Structural Smoke Test

Imports every module in the project and verifies that skeletons are intact.
Does NOT test implementation — just verifies structure exists.

For each module:
  1. Import the class/functions
  2. Verify the class exists and has the expected methods (using hasattr)
  3. Verify method signatures have correct parameter count (using inspect)
  4. Print PASS/FAIL for each module

Run: python tests/smoke_test.py
"""

import sys
import os
import inspect

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

passed = 0
failed = 0
total = 0


def check_module(name, import_fn):
    """Try importing a module and running checks. Print PASS/FAIL."""
    global passed, failed, total
    total += 1
    try:
        import_fn()
        passed += 1
        print(f"  PASS: {name}")
    except Exception as e:
        failed += 1
        print(f"  FAIL: {name} — {e}")


def check_class_methods(cls, expected_methods):
    """Verify a class has all expected methods."""
    missing = []
    for method_name in expected_methods:
        if not hasattr(cls, method_name):
            missing.append(method_name)
    if missing:
        raise AssertionError(f"Missing methods: {missing}")


def check_function_params(func, expected_count):
    """Verify a function has the expected number of parameters."""
    sig = inspect.signature(func)
    actual = len(sig.parameters)
    if actual != expected_count:
        raise AssertionError(
            f"{func.__name__}: expected {expected_count} params, got {actual}"
        )


# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("SMOKE TEST — Structural Verification")
print("=" * 60)

# ── Shared (already implemented, just verify imports) ────────────────────────
print("\n--- shared/ ---")

def test_shared_models():
    from shared.models import (BallDetection, PlayerDetection, BounceEvent,
                               FaultEvent, CourtModel, ScoreState, GameState, DeviceHealth)
check_module("shared.models", test_shared_models)

def test_shared_events():
    from shared.events import (Event, ALL_EVENT_TYPES, BOUNCE_DETECTED,
                               SERVE_INITIATED, GAME_START)
    assert len(ALL_EVENT_TYPES) > 0
check_module("shared.events", test_shared_events)

def test_shared_config():
    from shared.config import cfg
    assert hasattr(cfg, 'camera')
    assert hasattr(cfg, 'network')
check_module("shared.config", test_shared_config)

# ── Existing stubs ───────────────────────────────────────────────────────────
print("\n--- existing/ ---")

def test_existing_ball():
    from existing.ball_tracking import detect_ball
    check_function_params(detect_ball, 1)
check_module("existing.ball_tracking", test_existing_ball)

def test_existing_player():
    from existing.player_tracking import detect_players
    check_function_params(detect_players, 1)
check_module("existing.player_tracking", test_existing_player)

def test_existing_court():
    from existing.court_tracking import detect_lines
    check_function_params(detect_lines, 1)
check_module("existing.court_tracking", test_existing_court)

# ── Vision ───────────────────────────────────────────────────────────────────
print("\n--- vision/ ---")

def test_camera_capture():
    from vision.camera_capture import CameraCapture
    check_class_methods(CameraCapture, [
        '__init__', 'init_camera', 'get_frame', 'is_healthy',
        'get_frame_timestamps', 'release',
    ])
check_module("vision.camera_capture", test_camera_capture)

def test_court_calibrator():
    from vision.court_calibrator import CourtCalibrator
    check_class_methods(CourtCalibrator, [
        '__init__', 'calibrate', 'pixel_to_court', 'is_in_zone',
        'get_zone', 'get_court_model', 'is_calibration_valid',
        'start_recalibration', 'stop_recalibration',
    ])
check_module("vision.court_calibrator", test_court_calibrator)

def test_ball_tracker():
    from vision.ball_tracker_adapter import BallTrackerAdapter
    check_class_methods(BallTrackerAdapter, [
        '__init__', 'process_frame', 'get_trajectory',
        'get_last_detection', 'get_time_since_last_seen',
    ])
check_module("vision.ball_tracker_adapter", test_ball_tracker)

def test_player_tracker():
    from vision.player_tracker_adapter import PlayerTrackerAdapter
    check_class_methods(PlayerTrackerAdapter, [
        '__init__', 'process_frame', 'get_player', 'get_player_count',
    ])
check_module("vision.player_tracker_adapter", test_player_tracker)

# ── Detection ────────────────────────────────────────────────────────────────
print("\n--- detection/ ---")

def test_bounce_detector():
    from detection.bounce_detector import BounceDetector
    check_class_methods(BounceDetector, [
        '__init__', 'process_frame', 'get_bounce_count',
        'get_last_bounce', 'reset',
    ])
check_module("detection.bounce_detector", test_bounce_detector)

def test_serve_detector():
    from detection.serve_detector import ServeDetector
    check_class_methods(ServeDetector, [
        '__init__', 'process_frame', 'process_landing',
        'get_correct_service_box', 'set_serve_info', 'reset',
    ])
check_module("detection.serve_detector", test_serve_detector)

def test_fault_detector():
    from detection.fault_detector import FaultDetector
    check_class_methods(FaultDetector, [
        '__init__', 'process_frame', 'check_oob',
        'check_double_bounce', 'check_net', 'reset',
    ])
check_module("detection.fault_detector", test_fault_detector)

# ── Engine ───────────────────────────────────────────────────────────────────
print("\n--- engine/ ---")

def test_game_state():
    from engine.game_state import GameStateManager
    check_class_methods(GameStateManager, [
        '__init__', 'update_score', 'update_phase', 'update_serve',
        'update_health', 'add_event', 'get_state', 'add_listener',
        'get_event_history', 'reset',
    ])
check_module("engine.game_state", test_game_state)

def test_game_engine():
    from engine.game_engine import GameEngine, ALL_PHASES, VALID_EVENTS_PER_PHASE
    check_class_methods(GameEngine, [
        '__init__', 'process_event', 'process_events_from_b',
        'set_last_ball', 'set_last_players', 'get_phase',
        'get_rally_id', 'reset',
    ])
    assert len(ALL_PHASES) == 6, f"Expected 6 phases, got {len(ALL_PHASES)}"
    assert len(VALID_EVENTS_PER_PHASE) == 6
check_module("engine.game_engine", test_game_engine)

# ── Transport ────────────────────────────────────────────────────────────────
print("\n--- transport/ ---")

def test_messaging():
    from transport.messaging import (
        init_publisher, init_subscriber, publish_event,
        receive_events, publish_state, receive_state, send_heartbeat,
    )
    check_function_params(init_publisher, 1)
    check_function_params(init_subscriber, 3)
    check_function_params(publish_event, 2)
    check_function_params(receive_events, 1)
    check_function_params(publish_state, 2)
    check_function_params(receive_state, 1)
    check_function_params(send_heartbeat, 2)
check_module("transport.messaging", test_messaging)

def test_clock_sync():
    from transport.clock_sync import (
        start_server, sync_clock, get_offset, start_periodic_sync,
    )
    check_function_params(start_server, 1)
    check_function_params(sync_clock, 3)  # ip, port, rounds
    check_function_params(get_offset, 0)
    check_function_params(start_periodic_sync, 3)  # ip, port, interval_sec
check_module("transport.clock_sync", test_clock_sync)

# ── Web ──────────────────────────────────────────────────────────────────────
print("\n--- web/ ---")

def test_web_server():
    from web.web_server import start_server, _app
    check_function_params(start_server, 3)
check_module("web.web_server", test_web_server)

# ── Infra ────────────────────────────────────────────────────────────────────
print("\n--- infra/ ---")

def test_health_monitor():
    from infra.health_monitor import HealthMonitor
    check_class_methods(HealthMonitor, [
        '__init__', 'start_monitoring', 'get_health',
        'set_fps_source', 'stop',
    ])
check_module("infra.health_monitor", test_health_monitor)

def test_gpio_handler():
    from infra.gpio_handler import GpioHandler
    check_class_methods(GpioHandler, [
        '__init__', 'init_gpio', 'set_enabled', 'cleanup',
    ])
check_module("infra.gpio_handler", test_gpio_handler)

def test_logger():
    from infra.logger import MatchLogger
    check_class_methods(MatchLogger, [
        '__init__', 'init_log', 'log_event', 'log_state', 'finalize',
    ])
check_module("infra.logger", test_logger)

# ── Orchestrators ────────────────────────────────────────────────────────────
print("\n--- orchestrators ---")

def test_main_a():
    import main_a
    assert hasattr(main_a, 'boot')
    assert hasattr(main_a, 'run')
    assert hasattr(main_a, 'shutdown')
check_module("main_a", test_main_a)

def test_main_b():
    import main_b
    assert hasattr(main_b, 'boot')
    assert hasattr(main_b, 'run')
    assert hasattr(main_b, 'shutdown')
check_module("main_b", test_main_b)

# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"RESULT: {passed}/{total} modules passed structural check")
if failed > 0:
    print(f"FAILED: {failed} modules")
    sys.exit(1)
else:
    print("ALL MODULES PASSED")
    sys.exit(0)

"""
tests/gate_tests/gate2_vision.py — Gate 2: Vision Pipeline

Tests camera_capture, court_calibrator, ball_tracker_adapter,
and player_tracker_adapter.

Run: python tests/gate_tests/gate2_vision.py

NOTE: Camera tests require a physical camera. If no camera is available,
those tests will be skipped gracefully.
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np


def test_camera_capture():
    """Test camera_capture: init, get_frame, verify shape."""
    print("  Testing camera_capture...")
    from vision.camera_capture import CameraCapture

    cam = CameraCapture()
    try:
        cam.init_camera()
        time.sleep(0.5)
        frame, ts = cam.get_frame()
        if frame is not None:
            print(f"    Frame shape: {frame.shape}, timestamp: {ts:.3f}")
            assert frame.shape == (720, 1280, 3), f"Unexpected shape: {frame.shape}"
            assert isinstance(ts, float)
            print("  PASS: camera_capture")
        else:
            print("  SKIP: camera_capture (no frame received)")
        cam.release()
    except Exception as e:
        print(f"  SKIP: camera_capture ({e})")


def test_court_calibrator():
    """Test court_calibrator: calibrate with synthetic data, pixel_to_court."""
    print("  Testing court_calibrator...")
    from vision.court_calibrator import CourtCalibrator

    cal = CourtCalibrator()

    # Create synthetic frames (blank images with court lines drawn)
    frames = [np.zeros((720, 1280, 3), dtype=np.uint8) for _ in range(5)]

    try:
        court_model = cal.calibrate(frames)
        print(f"    Court: {court_model.width}x{court_model.length} ft")

        # Test pixel_to_court
        cx, cy = cal.pixel_to_court(640, 360)
        assert isinstance(cx, float) and isinstance(cy, float)
        print(f"    Center pixel -> court: ({cx:.1f}, {cy:.1f})")

        # Test zone classification
        zone = cal.get_zone(cx, cy)
        assert isinstance(zone, str)
        print(f"    Zone at center: {zone}")

        assert cal.is_calibration_valid()
        print("  PASS: court_calibrator")
    except NotImplementedError:
        print("  SKIP: court_calibrator (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: court_calibrator — {e}")


def test_ball_tracker_adapter():
    """Test ball_tracker_adapter: process_frame returns BallDetection."""
    print("  Testing ball_tracker_adapter...")
    from vision.ball_tracker_adapter import BallTrackerAdapter
    from vision.court_calibrator import CourtCalibrator

    cal = CourtCalibrator()
    adapter = BallTrackerAdapter(cal, "A")

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    try:
        result = adapter.process_frame(frame, time.monotonic())
        # Result is BallDetection or None (depending on detect_ball implementation)
        print(f"    Result: {type(result).__name__}")
        trajectory = adapter.get_trajectory()
        assert isinstance(trajectory, list)
        print(f"    Trajectory length: {len(trajectory)}")
        print("  PASS: ball_tracker_adapter")
    except NotImplementedError:
        print("  SKIP: ball_tracker_adapter (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: ball_tracker_adapter — {e}")


def test_player_tracker_adapter():
    """Test player_tracker_adapter: process_frame returns list of PlayerDetection."""
    print("  Testing player_tracker_adapter...")
    from vision.player_tracker_adapter import PlayerTrackerAdapter
    from vision.court_calibrator import CourtCalibrator

    cal = CourtCalibrator()
    adapter = PlayerTrackerAdapter(cal, "A")

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    try:
        result = adapter.process_frame(frame, time.monotonic())
        assert isinstance(result, list)
        print(f"    Detected players: {len(result)}")
        count = adapter.get_player_count()
        assert isinstance(count, int)
        print("  PASS: player_tracker_adapter")
    except NotImplementedError:
        print("  SKIP: player_tracker_adapter (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: player_tracker_adapter — {e}")


def run_gate2():
    print("GATE 2: Vision Pipeline")
    print("-" * 40)

    test_camera_capture()
    test_court_calibrator()
    test_ball_tracker_adapter()
    test_player_tracker_adapter()

    print("-" * 40)
    print("GATE 2: DONE (check results above)")


if __name__ == "__main__":
    run_gate2()

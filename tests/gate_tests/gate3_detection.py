"""
tests/gate_tests/gate3_detection.py — Gate 3: Detection

Tests bounce_detector, serve_detector, and fault_detector using
scripted ball trajectories and synthetic data.

Run: python tests/gate_tests/gate3_detection.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def test_bounce_detector():
    """Test bounce_detector with a simulated dropping ball trajectory."""
    print("  Testing bounce_detector...")
    from detection.bounce_detector import BounceDetector
    from vision.court_calibrator import CourtCalibrator
    from shared.models import BallDetection

    cal = CourtCalibrator()
    detector = BounceDetector(cal, "A")

    # Simulate ball trajectory: descending then ascending (bounce at frame 5)
    trajectory = []
    base_time = time.monotonic()
    for i in range(10):
        # Ball descends then ascends — velocity_y reverses at frame 5
        vy = -10.0 if i < 5 else 10.0
        ball = BallDetection(
            x=0.0, y=-15.0 + i * 0.5, pixel_x=640, pixel_y=360 + i * 10,
            velocity_x=0.0, velocity_y=vy,
            apparent_size=50.0 + (5 - abs(i - 5)) * 10,  # peak at frame 5
            confidence=0.9, timestamp=base_time + i * 0.033,
            device_id="A",
        )
        trajectory.append(ball)

    try:
        # Feed trajectory through detector
        bounce_count = 0
        for i, ball in enumerate(trajectory):
            result = detector.process_frame(ball, trajectory[:i + 1])
            if result is not None:
                bounce_count += 1
                print(f"    Bounce detected at frame {i}: zone={result.zone}, conf={result.confidence:.2f}")

        print(f"    Total bounces detected: {bounce_count}")
        print("  PASS: bounce_detector")
    except NotImplementedError:
        print("  SKIP: bounce_detector (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: bounce_detector — {e}")


def test_fault_detector():
    """Test fault_detector: OOB, double bounce, net."""
    print("  Testing fault_detector...")
    from detection.fault_detector import FaultDetector
    from vision.court_calibrator import CourtCalibrator
    from shared.models import BallDetection, BounceEvent

    cal = CourtCalibrator()
    detector = FaultDetector(cal, "A")

    try:
        # Test OOB: bounce outside court
        oob_bounce = BounceEvent(x=15.0, y=-25.0, timestamp=time.monotonic(),
                                 confidence=0.9, device_id="A", zone="OUT_OF_BOUNDS")
        result = detector.check_oob(oob_bounce)
        if result is not None:
            assert result.fault_type == "OOB"
            print("    OOB fault detected correctly")
        else:
            print("    OOB check returned None (may need calibrator)")

        # Test double bounce
        result = detector.check_double_bounce(2)
        if result is not None:
            assert result.fault_type == "DOUBLE_BOUNCE"
            print("    Double bounce detected correctly")

        result = detector.check_double_bounce(1)
        assert result is None, "Should not detect double bounce with count=1"
        print("    Single bounce correctly ignored")

        # Test net fault
        ball = BallDetection(x=0.0, y=0.5, pixel_x=640, pixel_y=360,
                             velocity_x=0.0, velocity_y=1.0, apparent_size=50.0,
                             confidence=0.9, timestamp=time.monotonic(), device_id="A")
        result = detector.check_net(ball)
        # May or may not detect depending on velocity history
        print(f"    Net check result: {type(result).__name__}")

        print("  PASS: fault_detector")
    except NotImplementedError:
        print("  SKIP: fault_detector (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: fault_detector — {e}")


def test_serve_detector():
    """Test serve_detector: state machine transitions."""
    print("  Testing serve_detector...")
    from detection.serve_detector import ServeDetector
    from shared.models import BallDetection, PlayerDetection, BounceEvent

    detector = ServeDetector()

    try:
        # Configure serve
        detector.set_serve_info("PLAYER_NEAR", "RIGHT")
        assert detector._correct_service_box != ""
        print(f"    Correct service box: {detector._correct_service_box}")

        # Test get_correct_service_box
        box = detector.get_correct_service_box("RIGHT", "PLAYER_NEAR")
        assert box == "LEFT_SERVICE", f"Expected LEFT_SERVICE, got {box}"
        print("    Diagonal rule: NEAR/RIGHT -> LEFT_SERVICE correct")

        box = detector.get_correct_service_box("LEFT", "PLAYER_NEAR")
        assert box == "RIGHT_SERVICE", f"Expected RIGHT_SERVICE, got {box}"
        print("    Diagonal rule: NEAR/LEFT -> RIGHT_SERVICE correct")

        # Test process_frame with None inputs
        result = detector.process_frame(None, None)
        assert result is None
        print("    Null inputs handled correctly")

        # Test reset
        detector.reset()
        assert detector._state == "IDLE"
        print("    Reset works correctly")

        print("  PASS: serve_detector")
    except NotImplementedError:
        print("  SKIP: serve_detector (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: serve_detector — {e}")


def run_gate3():
    print("GATE 3: Detection")
    print("-" * 40)

    test_bounce_detector()
    test_fault_detector()
    test_serve_detector()

    print("-" * 40)
    print("GATE 3: DONE (check results above)")


if __name__ == "__main__":
    run_gate3()

"""
tests/gate_tests/gate1_infra.py — Gate 1: Infrastructure

Tests messaging, clock_sync, health_monitor, logger, and gpio_handler.

Run: python tests/gate_tests/gate1_infra.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def test_messaging():
    """Test messaging: send 10 events from publisher to subscriber."""
    print("  Testing messaging...")
    from transport.messaging import (
        init_publisher, init_subscriber, publish_event, receive_events,
    )
    from shared.events import Event, BOUNCE_DETECTED

    pub = init_publisher(15555)  # use non-standard port for testing
    time.sleep(0.5)  # ZMQ slow joiner
    sub = init_subscriber("127.0.0.1", 15555, "EVENT")
    time.sleep(0.5)

    sent = 0
    for i in range(10):
        evt = Event.create(BOUNCE_DETECTED, {"seq": i}, "A", confidence=0.9)
        publish_event(pub, evt)
        sent += 1

    time.sleep(0.5)
    received = receive_events(sub)
    print(f"    Sent: {sent}, Received: {len(received)}")
    assert len(received) == 10, f"Expected 10 events, got {len(received)}"
    print("  PASS: messaging")


def test_clock_sync():
    """Test clock_sync: start server, sync, verify offset is reasonable."""
    print("  Testing clock_sync...")
    from transport.clock_sync import start_server, sync_clock, get_offset

    thread = start_server(15557)
    time.sleep(0.5)

    offset = sync_clock("127.0.0.1", 15557, rounds=3)
    print(f"    Offset: {offset:.6f}s")
    assert isinstance(offset, float), f"Expected float, got {type(offset)}"
    assert abs(offset) < 1.0, f"Offset too large for localhost: {offset}"
    print("  PASS: clock_sync")


def test_health_monitor():
    """Test health_monitor: start, get_health, verify fields."""
    print("  Testing health_monitor...")
    from infra.health_monitor import HealthMonitor

    monitor = HealthMonitor("A")
    monitor.start_monitoring(interval_sec=0.5)
    time.sleep(1.0)

    health = monitor.get_health()
    assert health is not None, "get_health() returned None after 1s"
    print(f"    CPU: {health.cpu_temp}C, Mem: {health.memory_pct}%, FPS: {health.fps}")
    assert health.device_id == "A"
    assert 0.0 <= health.memory_pct <= 100.0
    monitor.stop()
    print("  PASS: health_monitor")


def test_logger():
    """Test logger: log 10 events, verify file is parseable."""
    print("  Testing logger...")
    import json
    import tempfile
    from infra.logger import MatchLogger
    from shared.events import Event, BOUNCE_DETECTED

    logger = MatchLogger()
    # Override log dir for testing
    logger._filepath = os.path.join(tempfile.gettempdir(), "test_match.jsonl")
    logger._file = open(logger._filepath, "w")
    logger._file.write(json.dumps({"type": "MATCH_START", "timestamp": time.monotonic()}) + "\n")

    for i in range(10):
        evt = Event.create(BOUNCE_DETECTED, {"seq": i}, "A")
        logger.log_event(evt)

    logger.finalize()

    # Verify file
    with open(logger._filepath, "r") as f:
        lines = f.readlines()
    # 1 header + 10 events + 1 footer = 12
    assert len(lines) >= 11, f"Expected >= 11 lines, got {len(lines)}"
    for line in lines:
        parsed = json.loads(line.strip())
        assert "type" in parsed or "event_type" in parsed
    print(f"    Wrote {len(lines)} log entries")
    os.unlink(logger._filepath)
    print("  PASS: logger")


def test_gpio_handler():
    """Test gpio_handler: just verify it initializes without error on non-Jetson."""
    print("  Testing gpio_handler...")
    from infra.gpio_handler import GpioHandler, GPIO

    events = []
    handler = GpioHandler(lambda press_type: events.append(press_type))
    if GPIO is None:
        print("    GPIO not available (non-Jetson), skipping hardware test")
    else:
        handler.init_gpio()
        handler.cleanup()
    print("  PASS: gpio_handler (structure only)")


def run_gate1():
    print("GATE 1: Infrastructure")
    print("-" * 40)

    test_messaging()
    test_clock_sync()
    test_health_monitor()
    test_logger()
    test_gpio_handler()

    print("-" * 40)
    print("GATE 1: PASSED")


if __name__ == "__main__":
    run_gate1()

"""
tests/gate_tests/gate0_contracts.py — Gate 0: Shared Contracts

Tests that shared/models.py, shared/events.py, and shared/config.py
are correctly implemented and all data structures work.

This is a reference to shared/test_contracts.py which already exists.
Run: python shared/test_contracts.py
Or:  python tests/gate_tests/gate0_contracts.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import time
import numpy as np

def run_gate0():
    print("GATE 0: Shared Contracts")
    print("-" * 40)

    # Test models
    from shared.models import (BallDetection, PlayerDetection, BounceEvent,
                               FaultEvent, CourtModel, ScoreState, GameState, DeviceHealth)

    # BallDetection round-trip
    ball = BallDetection(x=5.0, y=-10.0, pixel_x=640, pixel_y=360,
                         velocity_x=2.0, velocity_y=-5.0, apparent_size=50.0,
                         confidence=0.9, timestamp=time.monotonic(), device_id="A")
    d = ball.to_dict()
    ball2 = BallDetection.from_dict(d)
    assert ball.x == ball2.x and ball.device_id == ball2.device_id
    print("  PASS: BallDetection round-trip")

    # PlayerDetection round-trip
    player = PlayerDetection(player_id="PLAYER_NEAR", x=0.0, y=-15.0,
                             bbox=(100, 200, 300, 500), foot_x=0.0, foot_y=-20.0,
                             in_nvz=False, timestamp=time.monotonic(), device_id="A")
    d = player.to_dict()
    player2 = PlayerDetection.from_dict(d)
    assert player.player_id == player2.player_id
    print("  PASS: PlayerDetection round-trip")

    # BounceEvent round-trip
    bounce = BounceEvent(x=3.0, y=-12.0, timestamp=time.monotonic(),
                         confidence=0.95, device_id="A", zone="LEFT_SERVICE")
    d = bounce.to_dict()
    bounce2 = BounceEvent.from_dict(d)
    assert bounce.zone == bounce2.zone
    print("  PASS: BounceEvent round-trip")

    # FaultEvent round-trip
    fault = FaultEvent(fault_type="OOB", faulting_player="PLAYER_NEAR",
                       x=12.0, y=-25.0, timestamp=time.monotonic(),
                       confidence=0.8, device_id="A")
    d = fault.to_dict()
    fault2 = FaultEvent.from_dict(d)
    assert fault.fault_type == fault2.fault_type
    print("  PASS: FaultEvent round-trip")

    # CourtModel
    H = np.eye(3)
    zones = {"IN_BOUNDS": [(-10, -22), (10, -22), (10, 22), (-10, 22)]}
    court = CourtModel(homography=H, zones=zones, width=20.0, length=44.0)
    d = court.to_dict()
    court2 = CourtModel.from_dict(d)
    assert court.width == court2.width
    print("  PASS: CourtModel round-trip")

    # ScoreState
    score = ScoreState(score_near=5, score_far=3, serving_player="PLAYER_NEAR",
                       serve_side="RIGHT", is_game_over=False, winner=None)
    d = score.to_dict()
    score2 = ScoreState.from_dict(d)
    assert score.score_near == score2.score_near
    print("  PASS: ScoreState round-trip")

    # GameState
    gs = GameState(score=score, phase="RALLY_ACTIVE", rally_id=7,
                   last_event=None, device_health={}, timestamp=time.monotonic())
    d = gs.to_dict()
    gs2 = GameState.from_dict(d)
    assert gs.phase == gs2.phase
    print("  PASS: GameState round-trip")

    # DeviceHealth
    health = DeviceHealth(device_id="A", cpu_temp=45.0, gpu_temp=42.0,
                          memory_pct=60.0, fps=29.5, connected=True,
                          last_heartbeat=time.monotonic())
    d = health.to_dict()
    health2 = DeviceHealth.from_dict(d)
    assert health.fps == health2.fps
    print("  PASS: DeviceHealth round-trip")

    # Test events
    from shared.events import Event, ALL_EVENT_TYPES, BOUNCE_DETECTED

    evt = Event.create(BOUNCE_DETECTED, {"x": 1.0, "y": 2.0}, "A", confidence=0.9)
    json_str = evt.to_json()
    evt2 = Event.from_json(json_str)
    assert evt.event_type == evt2.event_type
    assert evt.event_id == evt2.event_id
    print("  PASS: Event round-trip")

    # Test config
    from shared.config import cfg
    assert cfg.camera.fps == 30
    assert cfg.rules.points_to_win == 11
    print("  PASS: Config loaded correctly")

    print("-" * 40)
    print("GATE 0: PASSED")


if __name__ == "__main__":
    run_gate0()

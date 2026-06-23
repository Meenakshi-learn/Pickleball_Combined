"""
Contract tests for shared models, events, and config.

Run with: python -m shared.test_contracts
   or:    python shared/test_contracts.py

Uses plain assert statements. Prints 'ALL TESTS PASSED' on success.
"""

import json
import sys
import os
import time
import uuid

# Ensure the project root is on the path so `shared` is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from shared.models import (
    BallDetection,
    BounceEvent,
    CourtModel,
    DeviceHealth,
    FaultEvent,
    GameState,
    PlayerDetection,
    ScoreState,
)
from shared.events import (
    ALL_EVENT_TYPES,
    BOUNCE_DETECTED,
    GAME_START,
    OOB_FAULT,
    SERVE_FAULT,
    SERVE_INITIATED,
    SCORE_UPDATED,
    PHASE_CHANGED,
    Event,
)
from shared.config import cfg


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL TESTS
# ═══════════════════════════════════════════════════════════════════════════════

def test_ball_detection_round_trip():
    bd = BallDetection(
        x=10.5, y=22.3, pixel_x=640, pixel_y=360,
        velocity_x=5.2, velocity_y=-3.1, apparent_size=12.0,
        confidence=0.95, timestamp=1000.0, device_id="A",
    )
    d = bd.to_dict()
    assert isinstance(d, dict), "to_dict must return a dict"
    bd2 = BallDetection.from_dict(d)
    assert bd2.x == bd.x
    assert bd2.y == bd.y
    assert bd2.pixel_x == bd.pixel_x
    assert bd2.pixel_y == bd.pixel_y
    assert bd2.velocity_x == bd.velocity_x
    assert bd2.velocity_y == bd.velocity_y
    assert bd2.apparent_size == bd.apparent_size
    assert bd2.confidence == bd.confidence
    assert bd2.timestamp == bd.timestamp
    assert bd2.device_id == bd.device_id
    print("  [OK] BallDetection round-trip")


def test_player_detection_round_trip():
    pd = PlayerDetection(
        player_id="PLAYER_NEAR", x=5.0, y=10.0,
        bbox=(100, 200, 300, 500), foot_x=5.0, foot_y=0.5,
        in_nvz=True, timestamp=1000.0, device_id="A",
    )
    d = pd.to_dict()
    assert isinstance(d, dict)
    pd2 = PlayerDetection.from_dict(d)
    assert pd2.player_id == pd.player_id
    assert pd2.x == pd.x
    assert pd2.y == pd.y
    assert tuple(pd2.bbox) == tuple(pd.bbox)
    assert pd2.foot_x == pd.foot_x
    assert pd2.foot_y == pd.foot_y
    assert pd2.in_nvz == pd.in_nvz
    assert pd2.timestamp == pd.timestamp
    assert pd2.device_id == pd.device_id
    print("  [OK] PlayerDetection round-trip")


def test_bounce_event_round_trip():
    be = BounceEvent(
        x=15.0, y=30.0, timestamp=1001.0,
        confidence=0.85, device_id="B", zone="LEFT_SERVICE",
    )
    d = be.to_dict()
    assert isinstance(d, dict)
    be2 = BounceEvent.from_dict(d)
    assert be2.x == be.x
    assert be2.y == be.y
    assert be2.timestamp == be.timestamp
    assert be2.confidence == be.confidence
    assert be2.device_id == be.device_id
    assert be2.zone == be.zone
    print("  [OK] BounceEvent round-trip")


def test_fault_event_round_trip():
    fe = FaultEvent(
        fault_type="OOB", faulting_player="PLAYER_FAR",
        x=21.0, y=45.0, timestamp=1002.0,
        confidence=0.9, device_id="A",
    )
    d = fe.to_dict()
    assert isinstance(d, dict)
    fe2 = FaultEvent.from_dict(d)
    assert fe2.fault_type == fe.fault_type
    assert fe2.faulting_player == fe.faulting_player
    assert fe2.x == fe.x
    assert fe2.y == fe.y
    assert fe2.timestamp == fe.timestamp
    assert fe2.confidence == fe.confidence
    assert fe2.device_id == fe.device_id
    print("  [OK] FaultEvent round-trip")


def test_court_model_round_trip():
    cm = CourtModel(
        homography=np.eye(3),
        zones={
            "LEFT_SERVICE": [(0.0, 0.0), (10.0, 0.0), (10.0, 15.0), (0.0, 15.0)],
            "NVZ_NEAR": [(0.0, 15.0), (20.0, 15.0), (20.0, 22.0), (0.0, 22.0)],
        },
        width=20.0,
        length=44.0,
    )
    d = cm.to_dict()
    assert isinstance(d, dict)
    # homography must be a nested list, not a numpy array
    assert isinstance(d["homography"], list)
    assert isinstance(d["homography"][0], list)

    cm2 = CourtModel.from_dict(d)
    assert isinstance(cm2.homography, np.ndarray), "from_dict must convert homography back to numpy"
    assert cm2.homography.shape == (3, 3)
    assert np.allclose(cm2.homography, cm.homography)
    assert cm2.width == cm.width
    assert cm2.length == cm.length
    assert cm2.zones.keys() == cm.zones.keys()
    print("  [OK] CourtModel round-trip (numpy ↔ list)")


def test_score_state_round_trip():
    ss = ScoreState(
        score_near=7, score_far=5,
        serving_player="PLAYER_NEAR", serve_side="RIGHT",
        is_game_over=False, winner=None,
    )
    d = ss.to_dict()
    assert isinstance(d, dict)
    ss2 = ScoreState.from_dict(d)
    assert ss2.score_near == ss.score_near
    assert ss2.score_far == ss.score_far
    assert ss2.serving_player == ss.serving_player
    assert ss2.serve_side == ss.serve_side
    assert ss2.is_game_over == ss.is_game_over
    assert ss2.winner == ss.winner
    print("  [OK] ScoreState round-trip")


def test_game_state_round_trip():
    score = ScoreState(
        score_near=10, score_far=9,
        serving_player="PLAYER_FAR", serve_side="LEFT",
        is_game_over=False, winner=None,
    )
    gs = GameState(
        score=score,
        phase="RALLY",
        rally_id=42,
        last_event={"type": "BOUNCE_DETECTED", "x": 10.0},
        device_health={"A": {"cpu_temp": 55.0}, "B": {"cpu_temp": 60.0}},
        timestamp=2000.0,
    )
    d = gs.to_dict()
    assert isinstance(d, dict)
    # Nested ScoreState must be serialized as a plain dict
    assert isinstance(d["score"], dict)
    assert "score_near" in d["score"]

    gs2 = GameState.from_dict(d)
    assert isinstance(gs2.score, ScoreState), "from_dict must reconstruct nested ScoreState"
    assert gs2.score.score_near == score.score_near
    assert gs2.score.score_far == score.score_far
    assert gs2.score.serving_player == score.serving_player
    assert gs2.score.serve_side == score.serve_side
    assert gs2.score.is_game_over == score.is_game_over
    assert gs2.score.winner == score.winner
    assert gs2.phase == gs.phase
    assert gs2.rally_id == gs.rally_id
    assert gs2.last_event == gs.last_event
    assert gs2.device_health == gs.device_health
    assert gs2.timestamp == gs.timestamp

    # Full JSON round-trip
    json_str = json.dumps(d)
    d_back = json.loads(json_str)
    gs3 = GameState.from_dict(d_back)
    assert gs3.score.score_near == score.score_near
    print("  [OK] GameState round-trip (nested ScoreState + JSON)")


def test_device_health_round_trip():
    dh = DeviceHealth(
        device_id="A", cpu_temp=55.0, gpu_temp=50.0,
        memory_pct=42.5, fps=29.8, connected=True,
        last_heartbeat=3000.0,
    )
    d = dh.to_dict()
    assert isinstance(d, dict)
    dh2 = DeviceHealth.from_dict(d)
    assert dh2.device_id == dh.device_id
    assert dh2.cpu_temp == dh.cpu_temp
    assert dh2.gpu_temp == dh.gpu_temp
    assert dh2.memory_pct == dh.memory_pct
    assert dh2.fps == dh.fps
    assert dh2.connected == dh.connected
    assert dh2.last_heartbeat == dh.last_heartbeat
    print("  [OK] DeviceHealth round-trip")


def test_validation_bad_confidence():
    try:
        BallDetection(
            x=0.0, y=0.0, pixel_x=0, pixel_y=0,
            velocity_x=0.0, velocity_y=0.0, apparent_size=1.0,
            confidence=1.5, timestamp=0.0, device_id="A",
        )
        assert False, "Should have raised AssertionError for confidence=1.5"
    except AssertionError as e:
        assert "confidence" in str(e)
    print("  [OK] BallDetection rejects confidence=1.5")


def test_validation_bad_fault_type():
    try:
        FaultEvent(
            fault_type="INVALID", faulting_player="PLAYER_NEAR",
            x=0.0, y=0.0, timestamp=0.0, confidence=0.8, device_id="A",
        )
        assert False, "Should have raised AssertionError for fault_type='INVALID'"
    except AssertionError as e:
        assert "fault_type" in str(e)
    print("  [OK] FaultEvent rejects fault_type='INVALID'")


def test_validation_bad_player_id():
    try:
        PlayerDetection(
            player_id="WRONG", x=0.0, y=0.0,
            bbox=(0, 0, 100, 200), foot_x=0.0, foot_y=0.0,
            in_nvz=False, timestamp=0.0, device_id="A",
        )
        assert False, "Should have raised AssertionError for player_id='WRONG'"
    except AssertionError as e:
        assert "player_id" in str(e)
    print("  [OK] PlayerDetection rejects player_id='WRONG'")


# ═══════════════════════════════════════════════════════════════════════════════
# EVENT TESTS
# ═══════════════════════════════════════════════════════════════════════════════

def test_event_create():
    ev = Event.create(
        event_type=BOUNCE_DETECTED,
        payload={"bounce": {"x": 10.0, "y": 22.0}},
        device_id="A",
        confidence=0.9,
        rally_id=1,
    )
    # event_id should be a valid UUID
    uuid.UUID(ev.event_id)  # raises ValueError if invalid
    assert isinstance(ev.timestamp, float)
    assert ev.event_type == BOUNCE_DETECTED
    assert ev.device_id == "A"
    assert ev.confidence == 0.9
    assert ev.rally_id == 1
    print("  [OK] Event.create() generates valid UUID and timestamp")


def test_event_json_round_trip():
    ev = Event.create(
        event_type=BOUNCE_DETECTED,
        payload={"bounce": {"x": 10.0, "y": 22.0, "zone": "LEFT_SERVICE"}},
        device_id="B",
        confidence=0.85,
        rally_id=3,
    )
    json_str = ev.to_json()
    ev2 = Event.from_json(json_str)
    assert ev2.event_id == ev.event_id
    assert ev2.event_type == ev.event_type
    assert ev2.timestamp == ev.timestamp
    assert ev2.device_id == ev.device_id
    assert ev2.confidence == ev.confidence
    assert ev2.payload == ev.payload
    assert ev2.rally_id == ev.rally_id
    print("  [OK] Event to_json/from_json round-trip")


def test_event_unique_ids():
    types = [BOUNCE_DETECTED, SERVE_FAULT, OOB_FAULT, GAME_START, SCORE_UPDATED]
    events = [
        Event.create(event_type=t, payload={}, device_id="SYSTEM")
        for t in types
    ]
    ids = [e.event_id for e in events]
    assert len(set(ids)) == 5, f"Expected 5 unique event_ids, got {len(set(ids))}"
    print("  [OK] 5 events have 5 unique event_ids")


def test_event_invalid_type():
    try:
        Event.create(
            event_type="INVALID_TYPE",
            payload={},
            device_id="SYSTEM",
        )
        assert False, "Should have raised AssertionError for event_type='INVALID_TYPE'"
    except AssertionError as e:
        assert "event_type" in str(e)
    print("  [OK] Event rejects event_type='INVALID_TYPE'")


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG TESTS
# ═══════════════════════════════════════════════════════════════════════════════

def test_config_values():
    assert cfg.camera.fps == 30, f"Expected camera.fps=30, got {cfg.camera.fps}"
    assert cfg.network.event_port == 5555, f"Expected network.event_port=5555, got {cfg.network.event_port}"
    assert cfg.rules.points_to_win == 11, f"Expected rules.points_to_win=11, got {cfg.rules.points_to_win}"
    print("  [OK] Config values: camera.fps=30, network.event_port=5555, rules.points_to_win=11")


def test_config_missing_key():
    try:
        _ = cfg.camera.nonexistent
        assert False, "Should have raised AttributeError for cfg.camera.nonexistent"
    except AttributeError as e:
        assert "nonexistent" in str(e)
    print("  [OK] Config raises AttributeError with clear message for missing key")


def test_config_device_role_type():
    assert isinstance(cfg.device.role, str), f"device.role should be str, got {type(cfg.device.role)}"
    print("  [OK] cfg.device.role is a string")


# ═══════════════════════════════════════════════════════════════════════════════
# RUN ALL
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("MODEL TESTS")
    print("=" * 60)
    test_ball_detection_round_trip()
    test_player_detection_round_trip()
    test_bounce_event_round_trip()
    test_fault_event_round_trip()
    test_court_model_round_trip()
    test_score_state_round_trip()
    test_game_state_round_trip()
    test_device_health_round_trip()
    test_validation_bad_confidence()
    test_validation_bad_fault_type()
    test_validation_bad_player_id()

    print()
    print("=" * 60)
    print("EVENT TESTS")
    print("=" * 60)
    test_event_create()
    test_event_json_round_trip()
    test_event_unique_ids()
    test_event_invalid_type()

    print()
    print("=" * 60)
    print("CONFIG TESTS")
    print("=" * 60)
    test_config_values()
    test_config_missing_key()
    test_config_device_role_type()

    print()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)

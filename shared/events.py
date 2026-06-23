"""
Event envelope and type constants for the pickleball auto-scoring system.

Every event in the system -- camera detection, rule decision, user action --
gets wrapped in this envelope before being sent anywhere. Used for all
communication between modules and across the ZeroMQ network between Jetsons.

This module has NO dependency on models.py. The payload dict contains
already-serialized data (the caller does model.to_dict() before passing
to Event.create()).
"""

import json
import time
import uuid
from dataclasses import dataclass

# ── Event type constants (plain strings, not enums) ───────────────────────────

# Detection
BOUNCE_DETECTED = "BOUNCE_DETECTED"
SERVE_INITIATED = "SERVE_INITIATED"
SERVE_LEGAL = "SERVE_LEGAL"
SERVE_FAULT = "SERVE_FAULT"

# Faults
OOB_FAULT = "OOB_FAULT"
DOUBLE_BOUNCE_FAULT = "DOUBLE_BOUNCE_FAULT"
NET_FAULT = "NET_FAULT"

# Decisions
RALLY_RESULT = "RALLY_RESULT"
SCORE_UPDATED = "SCORE_UPDATED"
SIDE_OUT = "SIDE_OUT"
GAME_WON = "GAME_WON"
PHASE_CHANGED = "PHASE_CHANGED"

# System
DEVICE_READY = "DEVICE_READY"
CALIBRATION_COMPLETE = "CALIBRATION_COMPLETE"
TRACKING_LOST = "TRACKING_LOST"
HEALTH_UPDATE = "HEALTH_UPDATE"
GAME_START = "GAME_START"
GAME_RESET = "GAME_RESET"
GAME_PAUSE = "GAME_PAUSE"
MANUAL_OVERRIDE = "MANUAL_OVERRIDE"

ALL_EVENT_TYPES = frozenset({
    # Detection
    BOUNCE_DETECTED, SERVE_INITIATED, SERVE_LEGAL, SERVE_FAULT,
    # Faults
    OOB_FAULT, DOUBLE_BOUNCE_FAULT, NET_FAULT,
    # Decisions
    RALLY_RESULT, SCORE_UPDATED, SIDE_OUT, GAME_WON, PHASE_CHANGED,
    # System
    DEVICE_READY, CALIBRATION_COMPLETE, TRACKING_LOST, HEALTH_UPDATE,
    GAME_START, GAME_RESET, GAME_PAUSE, MANUAL_OVERRIDE,
})

VALID_DEVICE_IDS = frozenset({"A", "B", "SYSTEM"})


# ── Event dataclass ───────────────────────────────────────────────────────────

@dataclass
class Event:
    """Standard event envelope.

    Every event in the system is wrapped in this structure before
    transmission over ZeroMQ or internal dispatch.
    """
    event_id: str
    event_type: str
    timestamp: float
    device_id: str
    confidence: float
    payload: dict
    rally_id: int

    def __post_init__(self) -> None:
        assert self.event_type in ALL_EVENT_TYPES, (
            f"event_type must be one of ALL_EVENT_TYPES, got '{self.event_type}'"
        )
        assert 0.0 <= self.confidence <= 1.0, (
            f"confidence must be 0-1, got {self.confidence}"
        )
        assert self.device_id in VALID_DEVICE_IDS, (
            f"device_id must be one of {VALID_DEVICE_IDS}, got '{self.device_id}'"
        )

    def to_json(self) -> str:
        """Serialize entire Event to a JSON string."""
        return json.dumps({
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "device_id": self.device_id,
            "confidence": self.confidence,
            "payload": self.payload,
            "rally_id": self.rally_id,
        })

    @classmethod
    def from_json(cls, json_string: str) -> "Event":
        """Reconstruct Event from a JSON string."""
        data = json.loads(json_string)
        return cls(
            event_id=str(data["event_id"]),
            event_type=str(data["event_type"]),
            timestamp=float(data["timestamp"]),
            device_id=str(data["device_id"]),
            confidence=float(data["confidence"]),
            payload=dict(data["payload"]),
            rally_id=int(data["rally_id"]),
        )

    @classmethod
    def create(
        cls,
        event_type: str,
        payload: dict,
        device_id: str,
        confidence: float = 1.0,
        rally_id: int = 0,
    ) -> "Event":
        """Factory method that auto-generates event_id and timestamp.

        This is the preferred way to create events.
        """
        return cls(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            timestamp=time.monotonic(),
            device_id=device_id,
            confidence=confidence,
            payload=payload,
            rally_id=rally_id,
        )

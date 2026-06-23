"""
Shared data models for the pickleball auto-scoring system.

This file defines all data structures used across both Jetson Nanos.
Every other module in the system imports from here. If you need a new
data shape, define it here first.

All classes use Python @dataclass with full type hints, to_dict()/from_dict()
serialization, and __post_init__ validation via assert statements.
"""

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── Module-level validation constants ──────────────────────────────────────────

VALID_ZONES = frozenset({
    "LEFT_SERVICE", "RIGHT_SERVICE",
    "NVZ_NEAR", "NVZ_FAR",
    "IN_BOUNDS", "OUT_OF_BOUNDS",
})

VALID_FAULT_TYPES = frozenset({
    "OOB", "DOUBLE_BOUNCE", "NET", "SERVE_FOOT", "SERVE_LANDING",
})

VALID_PLAYER_IDS = frozenset({
    "PLAYER_NEAR", "PLAYER_FAR",
})

VALID_DEVICE_IDS = frozenset({
    "A", "B", "SYSTEM",
})

VALID_SERVE_SIDES = frozenset({
    "RIGHT", "LEFT",
})


# ── BallDetection ─────────────────────────────────────────────────────────────

@dataclass
class BallDetection:
    """One ball detection from one frame.

    Court coordinates come from the homography transform.
    Velocity is computed from the previous frame.
    """
    x: float
    y: float
    pixel_x: int
    pixel_y: int
    velocity_x: float
    velocity_y: float
    apparent_size: float
    confidence: float
    timestamp: float
    device_id: str

    def __post_init__(self) -> None:
        assert isinstance(self.x, (int, float)), f"x must be numeric, got {type(self.x)}"
        assert isinstance(self.y, (int, float)), f"y must be numeric, got {type(self.y)}"
        assert isinstance(self.pixel_x, int), f"pixel_x must be int, got {type(self.pixel_x)}"
        assert isinstance(self.pixel_y, int), f"pixel_y must be int, got {type(self.pixel_y)}"
        assert isinstance(self.velocity_x, (int, float)), f"velocity_x must be numeric, got {type(self.velocity_x)}"
        assert isinstance(self.velocity_y, (int, float)), f"velocity_y must be numeric, got {type(self.velocity_y)}"
        assert isinstance(self.apparent_size, (int, float)), f"apparent_size must be numeric, got {type(self.apparent_size)}"
        assert 0.0 <= self.confidence <= 1.0, f"confidence must be 0-1, got {self.confidence}"
        assert isinstance(self.timestamp, (int, float)), f"timestamp must be numeric, got {type(self.timestamp)}"
        assert self.device_id in VALID_DEVICE_IDS, f"device_id must be one of {VALID_DEVICE_IDS}, got '{self.device_id}'"

    def to_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "pixel_x": self.pixel_x,
            "pixel_y": self.pixel_y,
            "velocity_x": self.velocity_x,
            "velocity_y": self.velocity_y,
            "apparent_size": self.apparent_size,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "device_id": self.device_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BallDetection":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            pixel_x=int(data["pixel_x"]),
            pixel_y=int(data["pixel_y"]),
            velocity_x=float(data["velocity_x"]),
            velocity_y=float(data["velocity_y"]),
            apparent_size=float(data["apparent_size"]),
            confidence=float(data["confidence"]),
            timestamp=float(data["timestamp"]),
            device_id=str(data["device_id"]),
        )


# ── PlayerDetection ───────────────────────────────────────────────────────────

@dataclass
class PlayerDetection:
    """One player from one frame.

    player_id is 'PLAYER_NEAR' or 'PLAYER_FAR'.
    Foot position is bottom-center of bbox transformed to court coords.
    """
    player_id: str
    x: float
    y: float
    bbox: Tuple[int, int, int, int]
    foot_x: float
    foot_y: float
    in_nvz: bool
    timestamp: float
    device_id: str

    def __post_init__(self) -> None:
        assert self.player_id in VALID_PLAYER_IDS, f"player_id must be one of {VALID_PLAYER_IDS}, got '{self.player_id}'"
        assert isinstance(self.x, (int, float)), f"x must be numeric, got {type(self.x)}"
        assert isinstance(self.y, (int, float)), f"y must be numeric, got {type(self.y)}"
        assert isinstance(self.bbox, (tuple, list)) and len(self.bbox) == 4, f"bbox must be a 4-tuple, got {self.bbox}"
        assert all(isinstance(v, int) for v in self.bbox), f"bbox values must be int, got {self.bbox}"
        assert isinstance(self.foot_x, (int, float)), f"foot_x must be numeric, got {type(self.foot_x)}"
        assert isinstance(self.foot_y, (int, float)), f"foot_y must be numeric, got {type(self.foot_y)}"
        assert isinstance(self.in_nvz, bool), f"in_nvz must be bool, got {type(self.in_nvz)}"
        assert isinstance(self.timestamp, (int, float)), f"timestamp must be numeric, got {type(self.timestamp)}"
        assert self.device_id in VALID_DEVICE_IDS, f"device_id must be one of {VALID_DEVICE_IDS}, got '{self.device_id}'"

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "x": self.x,
            "y": self.y,
            "bbox": list(self.bbox),
            "foot_x": self.foot_x,
            "foot_y": self.foot_y,
            "in_nvz": self.in_nvz,
            "timestamp": self.timestamp,
            "device_id": self.device_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PlayerDetection":
        return cls(
            player_id=str(data["player_id"]),
            x=float(data["x"]),
            y=float(data["y"]),
            bbox=tuple(int(v) for v in data["bbox"]),
            foot_x=float(data["foot_x"]),
            foot_y=float(data["foot_y"]),
            in_nvz=bool(data["in_nvz"]),
            timestamp=float(data["timestamp"]),
            device_id=str(data["device_id"]),
        )


# ── BounceEvent ───────────────────────────────────────────────────────────────

@dataclass
class BounceEvent:
    """A detected ball bounce.

    zone is the named court zone where the bounce occurred.
    """
    x: float
    y: float
    timestamp: float
    confidence: float
    device_id: str
    zone: str

    def __post_init__(self) -> None:
        assert isinstance(self.x, (int, float)), f"x must be numeric, got {type(self.x)}"
        assert isinstance(self.y, (int, float)), f"y must be numeric, got {type(self.y)}"
        assert isinstance(self.timestamp, (int, float)), f"timestamp must be numeric, got {type(self.timestamp)}"
        assert 0.0 <= self.confidence <= 1.0, f"confidence must be 0-1, got {self.confidence}"
        assert self.device_id in VALID_DEVICE_IDS, f"device_id must be one of {VALID_DEVICE_IDS}, got '{self.device_id}'"
        assert self.zone in VALID_ZONES, f"zone must be one of {VALID_ZONES}, got '{self.zone}'"

    def to_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "device_id": self.device_id,
            "zone": self.zone,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BounceEvent":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            timestamp=float(data["timestamp"]),
            confidence=float(data["confidence"]),
            device_id=str(data["device_id"]),
            zone=str(data["zone"]),
        )


# ── FaultEvent ────────────────────────────────────────────────────────────────

@dataclass
class FaultEvent:
    """A detected fault during play."""
    fault_type: str
    faulting_player: str
    x: float
    y: float
    timestamp: float
    confidence: float
    device_id: str

    def __post_init__(self) -> None:
        assert self.fault_type in VALID_FAULT_TYPES, f"fault_type must be one of {VALID_FAULT_TYPES}, got '{self.fault_type}'"
        assert isinstance(self.faulting_player, str), f"faulting_player must be str, got {type(self.faulting_player)}"
        assert isinstance(self.x, (int, float)), f"x must be numeric, got {type(self.x)}"
        assert isinstance(self.y, (int, float)), f"y must be numeric, got {type(self.y)}"
        assert isinstance(self.timestamp, (int, float)), f"timestamp must be numeric, got {type(self.timestamp)}"
        assert 0.0 <= self.confidence <= 1.0, f"confidence must be 0-1, got {self.confidence}"
        assert self.device_id in VALID_DEVICE_IDS, f"device_id must be one of {VALID_DEVICE_IDS}, got '{self.device_id}'"

    def to_dict(self) -> dict:
        return {
            "fault_type": self.fault_type,
            "faulting_player": self.faulting_player,
            "x": self.x,
            "y": self.y,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "device_id": self.device_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FaultEvent":
        return cls(
            fault_type=str(data["fault_type"]),
            faulting_player=str(data["faulting_player"]),
            x=float(data["x"]),
            y=float(data["y"]),
            timestamp=float(data["timestamp"]),
            confidence=float(data["confidence"]),
            device_id=str(data["device_id"]),
        )


# ── CourtModel ────────────────────────────────────────────────────────────────

@dataclass
class CourtModel:
    """The calibrated court.

    Homography transforms pixel coordinates to court feet.
    Zones are polygons in court coordinates.
    """
    homography: np.ndarray
    zones: Dict[str, List[Tuple[float, float]]]
    width: float
    length: float

    def __post_init__(self) -> None:
        assert isinstance(self.homography, np.ndarray), f"homography must be numpy.ndarray, got {type(self.homography)}"
        assert self.homography.shape == (3, 3), f"homography must be 3x3, got shape {self.homography.shape}"
        assert isinstance(self.zones, dict), f"zones must be dict, got {type(self.zones)}"
        assert isinstance(self.width, (int, float)), f"width must be numeric, got {type(self.width)}"
        assert isinstance(self.length, (int, float)), f"length must be numeric, got {type(self.length)}"

    def to_dict(self) -> dict:
        return {
            "homography": self.homography.tolist(),
            "zones": {k: [list(pt) for pt in v] for k, v in self.zones.items()},
            "width": self.width,
            "length": self.length,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CourtModel":
        return cls(
            homography=np.array(data["homography"]),
            zones={k: [tuple(pt) for pt in v] for k, v in data["zones"].items()},
            width=float(data["width"]),
            length=float(data["length"]),
        )


# ── ScoreState ────────────────────────────────────────────────────────────────

@dataclass
class ScoreState:
    """Current score and serve information."""
    score_near: int
    score_far: int
    serving_player: str
    serve_side: str
    is_game_over: bool
    winner: Optional[str]

    def __post_init__(self) -> None:
        assert isinstance(self.score_near, int) and self.score_near >= 0, f"score_near must be int >= 0, got {self.score_near}"
        assert isinstance(self.score_far, int) and self.score_far >= 0, f"score_far must be int >= 0, got {self.score_far}"
        assert self.serving_player in VALID_PLAYER_IDS, f"serving_player must be one of {VALID_PLAYER_IDS}, got '{self.serving_player}'"
        assert self.serve_side in VALID_SERVE_SIDES, f"serve_side must be one of {VALID_SERVE_SIDES}, got '{self.serve_side}'"
        assert isinstance(self.is_game_over, bool), f"is_game_over must be bool, got {type(self.is_game_over)}"
        assert self.winner is None or isinstance(self.winner, str), f"winner must be str or None, got {type(self.winner)}"

    def to_dict(self) -> dict:
        return {
            "score_near": self.score_near,
            "score_far": self.score_far,
            "serving_player": self.serving_player,
            "serve_side": self.serve_side,
            "is_game_over": self.is_game_over,
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScoreState":
        return cls(
            score_near=int(data["score_near"]),
            score_far=int(data["score_far"]),
            serving_player=str(data["serving_player"]),
            serve_side=str(data["serve_side"]),
            is_game_over=bool(data["is_game_over"]),
            winner=data.get("winner"),
        )


# ── GameState ─────────────────────────────────────────────────────────────────

@dataclass
class GameState:
    """The complete state of the game.

    This is what gets broadcast to Jetson-B and to the dashboard.
    """
    score: ScoreState
    phase: str
    rally_id: int
    last_event: Optional[dict]
    device_health: Dict[str, dict]
    timestamp: float

    def __post_init__(self) -> None:
        assert isinstance(self.score, ScoreState), f"score must be ScoreState, got {type(self.score)}"
        assert isinstance(self.phase, str), f"phase must be str, got {type(self.phase)}"
        assert isinstance(self.rally_id, int), f"rally_id must be int, got {type(self.rally_id)}"
        assert self.last_event is None or isinstance(self.last_event, dict), f"last_event must be dict or None, got {type(self.last_event)}"
        assert isinstance(self.device_health, dict), f"device_health must be dict, got {type(self.device_health)}"
        assert isinstance(self.timestamp, (int, float)), f"timestamp must be numeric, got {type(self.timestamp)}"

    def to_dict(self) -> dict:
        return {
            "score": self.score.to_dict(),
            "phase": self.phase,
            "rally_id": self.rally_id,
            "last_event": self.last_event,
            "device_health": self.device_health,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GameState":
        return cls(
            score=ScoreState.from_dict(data["score"]),
            phase=str(data["phase"]),
            rally_id=int(data["rally_id"]),
            last_event=data.get("last_event"),
            device_health=dict(data.get("device_health", {})),
            timestamp=float(data["timestamp"]),
        )


# ── DeviceHealth ──────────────────────────────────────────────────────────────

@dataclass
class DeviceHealth:
    """Health snapshot of one Jetson."""
    device_id: str
    cpu_temp: float
    gpu_temp: float
    memory_pct: float
    fps: float
    connected: bool
    last_heartbeat: float

    def __post_init__(self) -> None:
        assert self.device_id in VALID_DEVICE_IDS, f"device_id must be one of {VALID_DEVICE_IDS}, got '{self.device_id}'"
        assert isinstance(self.cpu_temp, (int, float)), f"cpu_temp must be numeric, got {type(self.cpu_temp)}"
        assert isinstance(self.gpu_temp, (int, float)), f"gpu_temp must be numeric, got {type(self.gpu_temp)}"
        assert 0.0 <= self.memory_pct <= 100.0, f"memory_pct must be 0-100, got {self.memory_pct}"
        assert isinstance(self.fps, (int, float)), f"fps must be numeric, got {type(self.fps)}"
        assert isinstance(self.connected, bool), f"connected must be bool, got {type(self.connected)}"
        assert isinstance(self.last_heartbeat, (int, float)), f"last_heartbeat must be numeric, got {type(self.last_heartbeat)}"

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "cpu_temp": self.cpu_temp,
            "gpu_temp": self.gpu_temp,
            "memory_pct": self.memory_pct,
            "fps": self.fps,
            "connected": self.connected,
            "last_heartbeat": self.last_heartbeat,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DeviceHealth":
        return cls(
            device_id=str(data["device_id"]),
            cpu_temp=float(data["cpu_temp"]),
            gpu_temp=float(data["gpu_temp"]),
            memory_pct=float(data["memory_pct"]),
            fps=float(data["fps"]),
            connected=bool(data["connected"]),
            last_heartbeat=float(data["last_heartbeat"]),
        )

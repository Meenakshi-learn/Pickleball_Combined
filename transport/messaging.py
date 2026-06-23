"""
transport/messaging.py — ZeroMQ Messaging Between Jetsons

RUNS ON: A + B (different roles)

All ZeroMQ communication between Jetson-A and Jetson-B. Module-level
functions (not a class). Sockets are passed as parameters — the module
itself holds no state.

TOPOLOGY:
  - B publishes events on event_port -> A subscribes
  - A publishes GameState on state_port -> B subscribes
  - Both send heartbeats on event_port

WIRE FORMAT:
  All messages are JSON strings. Events use Event.to_json() / Event.from_json().
  GameState uses GameState.to_dict() / GameState.from_dict() via json.dumps/loads.

DATA FLOW:
  GETS DATA FROM:
    - shared/events.py (Event serialization)
    - shared/models.py (GameState serialization)

  SENDS DATA TO:
    - engine/game_engine.py (events from B, on A)
    - engine/game_state.py (state broadcast to B, on A)
"""

try:
    import zmq
except ImportError:
    zmq = None  # Allow import on machines without pyzmq

import json

from shared.models import GameState
from shared.events import Event, DEVICE_READY

# ── Constants ────────────────────────────────────────────────────────────────

TOPIC_EVENT = b"EVENT"
TOPIC_STATE = b"STATE"
TOPIC_HEARTBEAT = b"HEARTBEAT"
RECV_TIMEOUT_MS = 10  # non-blocking receive timeout


def init_publisher(port: int) -> "zmq.Socket":
    """
    Create and bind a ZMQ PUB socket.

    Args:
        port: TCP port to bind on (e.g. 5555).

    Returns:
        Bound zmq.PUB socket ready for publishing.

    IMPLEMENTATION STEPS:
      1. Create zmq.Context() (or reuse default)
      2. Create PUB socket
      3. Bind to tcp://*:{port}
      4. Return socket
    """
    raise NotImplementedError("Create and bind ZMQ PUB socket")


def init_subscriber(ip: str, port: int, topic: str) -> "zmq.Socket":
    """
    Create and connect a ZMQ SUB socket with a topic filter.

    Args:
        ip: IP address to connect to (e.g. "192.168.1.11").
        port: TCP port to connect to.
        topic: Topic string to subscribe to (e.g. "EVENT").

    Returns:
        Connected zmq.SUB socket with topic filter set.

    IMPLEMENTATION STEPS:
      1. Create zmq.Context() (or reuse default)
      2. Create SUB socket
      3. Connect to tcp://{ip}:{port}
      4. Subscribe to topic (socket.setsockopt_string(zmq.SUBSCRIBE, topic))
      5. Set RCVTIMEO to RECV_TIMEOUT_MS for non-blocking receives
      6. Return socket
    """
    raise NotImplementedError("Create and connect ZMQ SUB socket")


def publish_event(socket: "zmq.Socket", event: Event) -> None:
    """
    Publish an Event on a PUB socket.

    Args:
        socket: ZMQ PUB socket from init_publisher().
        event: Event to publish.

    IMPLEMENTATION STEPS:
      1. Serialize: json_str = event.to_json()
      2. Send multipart: [TOPIC_EVENT, json_str.encode()]
    """
    raise NotImplementedError("Publish event as multipart ZMQ message")


def receive_events(socket: "zmq.Socket") -> list[Event]:
    """
    Receive all pending Events from a SUB socket (non-blocking).

    Args:
        socket: ZMQ SUB socket from init_subscriber().

    Returns:
        List of Event objects received. Empty list if none pending.

    IMPLEMENTATION STEPS:
      1. events = []
      2. Loop: try socket.recv_multipart(zmq.NOBLOCK)
      3. Parse: topic, payload = parts
      4. If topic == TOPIC_EVENT: events.append(Event.from_json(payload.decode()))
      5. On zmq.Again: break (no more messages)
      6. Return events
    """
    raise NotImplementedError("Non-blocking receive of pending events")


def publish_state(socket: "zmq.Socket", state: GameState) -> None:
    """
    Publish a GameState on a PUB socket.

    Args:
        socket: ZMQ PUB socket from init_publisher().
        state: GameState to broadcast.

    IMPLEMENTATION STEPS:
      1. Serialize: json_str = json.dumps(state.to_dict())
      2. Send multipart: [TOPIC_STATE, json_str.encode()]
    """
    raise NotImplementedError("Publish game state as multipart ZMQ message")


def receive_state(socket: "zmq.Socket") -> GameState | None:
    """
    Receive the latest GameState from a SUB socket (non-blocking).

    Args:
        socket: ZMQ SUB socket subscribed to TOPIC_STATE.

    Returns:
        GameState if one was received, else None.

    IMPLEMENTATION STEPS:
      1. Try socket.recv_multipart(zmq.NOBLOCK)
      2. Parse: topic, payload = parts
      3. If topic == TOPIC_STATE: return GameState.from_dict(json.loads(payload.decode()))
      4. On zmq.Again: return None
    """
    raise NotImplementedError("Non-blocking receive of game state")


def send_heartbeat(socket: "zmq.Socket", device_id: str) -> None:
    """
    Send a heartbeat message on a PUB socket.

    Args:
        socket: ZMQ PUB socket.
        device_id: "A" or "B".

    IMPLEMENTATION STEPS:
      1. Create payload: json.dumps({"device_id": device_id, "timestamp": time.monotonic()})
      2. Send multipart: [TOPIC_HEARTBEAT, payload.encode()]
    """
    raise NotImplementedError("Send heartbeat with device_id and timestamp")

"""
transport/clock_sync.py — Clock Synchronization Between Jetsons

RUNS ON: A (server) + B (client)

Computes the clock offset between Jetson-A and Jetson-B using a
simple NTP-like round-trip protocol over ZeroMQ. B adjusts its
timestamps by the computed offset before sending events to A.

PROTOCOL:
  1. B sends t1 = time.monotonic() to A
  2. A receives, records t2 = time.monotonic(), sends t2 back
  3. B receives at t3 = time.monotonic()
  4. offset = ((t2 - t1) + (t2 - t3)) / 2
  5. Repeat N rounds, take median offset

DATA FLOW:
  GETS DATA FROM:
    - shared/config.py (clock port)

  SENDS DATA TO:
    - main_b.py reads get_offset() to adjust timestamps before publishing
"""

try:
    import zmq
except ImportError:
    zmq = None  # Allow import on machines without pyzmq

import time
import threading
import statistics

# ── Module state ─────────────────────────────────────────────────────────────

_offset: float = 0.0
_offset_lock: threading.Lock = threading.Lock()


def start_server(port: int) -> threading.Thread:
    """
    Start the clock sync server on Jetson-A.

    Listens for clock sync requests from B and responds with A's timestamp.
    Runs in a daemon thread.

    Args:
        port: TCP port to bind the REP socket on.

    Returns:
        The started daemon Thread.

    IMPLEMENTATION STEPS:
      1. Create zmq.Context, REP socket, bind to tcp://*:{port}
      2. In a loop: recv request (t1 from B), record t2 = time.monotonic()
      3. Send t2 back as string
      4. Run in daemon thread
    """
    raise NotImplementedError("Start ZMQ REP server for clock sync")


def sync_clock(ip: str, port: int, rounds: int = 5) -> float:
    """
    Synchronize clock with Jetson-A and compute offset.

    Called by Jetson-B during boot to establish clock offset.

    Args:
        ip: IP address of Jetson-A.
        port: Clock sync port on A.
        rounds: Number of round-trip measurements (default 5).

    Returns:
        Computed clock offset in seconds.

    IMPLEMENTATION STEPS:
      1. Create zmq.Context, REQ socket, connect to tcp://{ip}:{port}
      2. For each round:
         a. t1 = time.monotonic()
         b. Send str(t1) to A
         c. Receive t2 = float(reply)
         d. t3 = time.monotonic()
         e. offset_i = ((t2 - t1) + (t2 - t3)) / 2
      3. Take median of all offset_i
      4. Acquire _offset_lock, store in global _offset
      5. Close socket
      6. Return the offset
    """
    raise NotImplementedError("NTP-like clock sync with A")


def get_offset() -> float:
    """
    Return the current clock offset.

    Returns:
        Offset in seconds. Add this to B's time.monotonic() to align with A.
        Returns 0.0 if sync has not been performed.
    """
    with _offset_lock:
        return _offset


def start_periodic_sync(ip: str, port: int, interval_sec: float = 60.0) -> threading.Thread:
    """
    Start periodic background clock resynchronization.

    Args:
        ip: IP address of Jetson-A.
        port: Clock sync port on A.
        interval_sec: Seconds between sync attempts (default 60).

    Returns:
        The started daemon Thread.

    IMPLEMENTATION STEPS:
      1. Create daemon thread that every interval_sec:
         a. Calls sync_clock(ip, port)
         b. Logs the new offset
      2. Start and return the thread
    """
    raise NotImplementedError("Periodic background clock sync")

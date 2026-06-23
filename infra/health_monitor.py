"""
infra/health_monitor.py — Device Health Monitoring

RUNS ON: A + B

Periodically collects system health metrics: CPU temperature, GPU
temperature, memory usage, and camera FPS. Produces DeviceHealth
snapshots for the game state and dashboard.

DATA FLOW:
  GETS DATA FROM:
    - System sensors (CPU/GPU temp via thermal zones or tegrastats)
    - psutil (memory usage)
    - vision/camera_capture.py (frame timestamps for FPS calculation)

  SENDS DATA TO:
    - engine/game_state.py (DeviceHealth via update_health, on A)
    - transport/messaging.py (health in heartbeat, on B)
"""

import threading
import time
import collections

from shared.models import DeviceHealth
from shared.config import cfg

# ── Constants ────────────────────────────────────────────────────────────────

DEFAULT_INTERVAL_SEC = 2.0


class HealthMonitor:
    """Periodic system health collector.

    Runs a background thread that collects metrics at a configurable
    interval. Call get_health() to get the latest snapshot.
    """

    def __init__(self, device_id: str) -> None:
        """
        Initialize health monitor.

        Args:
            device_id: "A" or "B" — which Jetson this monitor runs on.
        """
        self._device_id: str = device_id
        self._health: DeviceHealth | None = None
        self._running: bool = False
        self._thread: threading.Thread | None = None
        self._fps_timestamps: collections.deque | None = None

    def start_monitoring(self, interval_sec: float = DEFAULT_INTERVAL_SEC) -> None:
        """
        Start the background health monitoring thread.

        Args:
            interval_sec: Seconds between health checks (default 2.0).

        IMPLEMENTATION STEPS:
          1. self._running = True
          2. Create daemon thread that every interval_sec:
             a. Read CPU temp from /sys/devices/virtual/thermal/thermal_zone*/temp
                (divide by 1000 for Celsius). Fallback to 0.0 on non-Jetson.
             b. Read GPU temp similarly. Fallback to 0.0.
             c. Get memory usage via psutil.virtual_memory().percent
             d. Compute FPS from self._fps_timestamps (if set):
                count timestamps within last 1.0 second
             e. Create DeviceHealth(device_id, cpu_temp, gpu_temp, memory_pct,
                fps, connected=True, last_heartbeat=time.monotonic())
             f. Store in self._health
          3. Start the thread
        """
        raise NotImplementedError("Start background health monitoring thread")

    def get_health(self) -> DeviceHealth | None:
        """
        Return the latest health snapshot.

        Returns:
            DeviceHealth if monitoring has collected at least one sample,
            else None.
        """
        return self._health

    def set_fps_source(self, timestamps: collections.deque) -> None:
        """
        Set the frame timestamp deque for FPS calculation.

        Args:
            timestamps: Deque of monotonic timestamps from CameraCapture.
                        The monitor reads this (thread-safe deque) to compute FPS.
        """
        self._fps_timestamps = timestamps

    def stop(self) -> None:
        """
        Stop the background monitoring thread.

        IMPLEMENTATION STEPS:
          1. self._running = False
          2. If self._thread: self._thread.join(timeout=3.0)
        """
        raise NotImplementedError("Stop monitoring thread")

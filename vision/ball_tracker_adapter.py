import collections
import time
import numpy as np

from shared.models import BallDetection
from shared.config import cfg
from existing.ball_tracking import detect_ball

BALL_CONFIDENCE_THRESHOLD = cfg.thresholds.ball_conf
TRAJECTORY_MAXLEN = 15


class BallTrackerAdapter:

    def __init__(self, calibrator, device_id: str) -> None:
        self._calibrator = calibrator
        self._device_id = device_id
        self._trajectory = collections.deque(maxlen=TRAJECTORY_MAXLEN)
        self._prev_detection = None
        self._last_seen_time = 0.0

    def process_frame(self, frame: np.ndarray, timestamp: float):

        result = detect_ball(frame)

        if result is None:
            return None

        pixel_x, pixel_y, size, conf = result

        if conf < BALL_CONFIDENCE_THRESHOLD:
            return None

        # Convert to court coords
        try:
            cx, cy = self._calibrator.pixel_to_court(pixel_x, pixel_y)
        except:
            cx, cy = 0.0, 0.0

        # Velocity calculation
        vx, vy = 0.0, 0.0

        if len(self._trajectory) >= 2:
            prev = self._trajectory[-2]
            dt = timestamp - prev.timestamp

            if dt > 0:
                vx = (cx - prev.x) / dt
                vy = (cy - prev.y) / dt

        detection = BallDetection(
            x=cx,
            y=cy,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            velocity_x=vx,
            velocity_y=vy,
            apparent_size=size,
            confidence=conf,
            timestamp=timestamp,
            device_id=self._device_id
        )

        self._trajectory.append(detection)
        self._prev_detection = detection
        self._last_seen_time = timestamp

        return detection

    def get_trajectory(self):
        return list(self._trajectory)

    def get_last_detection(self):
        return self._prev_detection

    def get_time_since_last_seen(self):
        if self._last_seen_time > 0:
            return time.monotonic() - self._last_seen_time
        return float('inf')

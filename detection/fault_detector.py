import math
import collections

from shared.models import BallDetection, BounceEvent, FaultEvent
from shared.config import cfg

# ── Constants ────────────────────────────────────────────────────────────────

NET_VELOCITY_THRESHOLD = 5.0
NET_PREVIOUS_VELOCITY_MIN = 15.0
NET_Y_THRESHOLD = 1.0


class FaultDetector:
    def __init__(self, calibrator: "CourtCalibrator", device_id: str) -> None:
        self._calibrator = calibrator
        self._device_id: str = device_id
        self._prev_velocity: float = 0.0
        self._prev_velocities: collections.deque = collections.deque(maxlen=5)

    def process_frame(
        self,
        ball: BallDetection | None,
        bounce: BounceEvent | None,
        bounce_count: int
    ) -> FaultEvent | None:

        # ── 1. NET FAULT (highest priority) ───────────────────────────────
        result = self.check_net(ball)
        if result:
            return result

        # ── 2. OUT OF BOUNDS ──────────────────────────────────────────────
        result = self.check_oob(bounce)
        if result:
            return result

        # ── 3. DOUBLE BOUNCE ──────────────────────────────────────────────
        result = self.check_double_bounce(bounce_count)
        if result:
            return result

        return None

    # ─────────────────────────────────────────────────────────────────────

    def check_oob(self, bounce: BounceEvent | None) -> FaultEvent | None:
        if bounce is None:
            return None

        in_bounds = self._calibrator.is_in_zone(
            bounce.x, bounce.y, "IN_BOUNDS"
        )

        if not in_bounds:
            return FaultEvent(
                fault_type="OOB",
                faulting_player="",
                x=bounce.x,
                y=bounce.y,
                timestamp=bounce.timestamp,
                confidence=bounce.confidence,
                device_id=self._device_id,
            )

        return None

    # ─────────────────────────────────────────────────────────────────────

    def check_double_bounce(self, bounce_count: int) -> FaultEvent | None:
        if bounce_count >= 2:
            return FaultEvent(
                fault_type="DOUBLE_BOUNCE",
                faulting_player="",
                x=0.0,
                y=0.0,
                timestamp=0.0,
                confidence=1.0,
                device_id=self._device_id,
            )
        return None

    # ─────────────────────────────────────────────────────────────────────

    def check_net(self, ball: BallDetection | None) -> FaultEvent | None:
        if ball is None:
            return None

        speed = math.sqrt(ball.velocity_x**2 + ball.velocity_y**2)

        max_prev_velocity = (
            max(self._prev_velocities) if self._prev_velocities else 0.0
        )

        # Net fault condition
        if (
            speed < NET_VELOCITY_THRESHOLD
            and abs(ball.y) < NET_Y_THRESHOLD
            and max_prev_velocity > NET_PREVIOUS_VELOCITY_MIN
        ):
            return FaultEvent(
                fault_type="NET",
                faulting_player="",
                x=ball.x,
                y=ball.y,
                timestamp=ball.timestamp,
                confidence=1.0,
                device_id=self._device_id,
            )

        # Update velocity history
        self._prev_velocities.append(speed)

        return None

    # ─────────────────────────────────────────────────────────────────────

    def reset(self) -> None:
        self._prev_velocity = 0.0
        self._prev_velocities.clear()

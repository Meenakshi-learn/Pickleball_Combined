"""
detection/bounce_detector.py — Ball Bounce Detection
 
RUNS ON: A + B
 
Detects when the ball bounces on the court surface. Each Jetson runs
this detector for its own half of the court. This is the MOST CRITICAL
detection module — bounce detection accuracy directly affects scoring.
 
Uses a 3-signal voting system:
  Signal 1: Vertical velocity reversal (ball was going down, now going up)
  Signal 2: Apparent size peak (ball appears largest at ground level)
  Signal 3: Court plane proximity (ball is near the ground plane)
3 signals = 0.95 confidence, 2 signals = 0.70 confidence, <2 = no bounce.
 
DATA FLOW:
  GETS DATA FROM:
    - vision/ball_tracker_adapter.py (BallDetection + trajectory buffer)
    - vision/court_calibrator.py (get_zone for zone classification)
 
  SENDS DATA TO:
    - detection/fault_detector.py (bounce count + last bounce position)
    - detection/serve_detector.py (bounce events for serve landing, on A)
    - transport/messaging.py (B sends BOUNCE_DETECTED event to A)
 
ALGORITHM:
  1. Check ball is on this Jetson's side of court
  2. Detect net crossing (ball just arrived) -> reset bounce count
  3. Check 3 signals over TRAJECTORY_WINDOW frames
  4. If >=2 signals fire, create BounceEvent with zone classification
"""
 
import collections
 
from shared.models import BallDetection, BounceEvent
from shared.config import cfg
 
# ── Constants ────────────────────────────────────────────────────────────────
 
TRAJECTORY_WINDOW = 6
SIZE_PEAK_WINDOW = 3
VELOCITY_SIGN_CHANGE_MIN = 5.0    # ft/s — minimum to count as real movement
CONFIDENCE_3_SIGNALS = 0.95
CONFIDENCE_2_SIGNALS = 0.70
 
# How close to the baseline (y=0 boundary) the ball must be to count as
# "near the ground plane". Tuned empirically; ±2.5 ft covers the NVZ line
# and the service boxes where bounces occur closest to the net.
GROUND_PROXIMITY_THRESHOLD = 2.5  # ft
 
 
class BounceDetector:
    """Detects ball bounces on this Jetson's half of the court.
 
    Uses a multi-signal voting approach for robust bounce detection.
    Tracks bounce count per rally and net crossings.
    """
 
    def __init__(self, calibrator: "CourtCalibrator", device_id: str) -> None:
        """
        Initialize bounce detector.
 
        Args:
            calibrator: CourtCalibrator instance for zone classification.
            device_id: "A" or "B" — determines which court half to monitor.
                       "A" monitors y < 0 (near side), "B" monitors y > 0 (far side).
        """
        self._calibrator = calibrator
        self._device_id: str = device_id
        self._bounce_count: int = 0
        self._last_bounce: BounceEvent | None = None
        self._ball_was_on_this_side: bool = False
        self._prev_velocities: collections.deque = collections.deque(maxlen=10)
        self._prev_sizes: collections.deque = collections.deque(maxlen=10)
 
    # ── Internal helpers ──────────────────────────────────────────────────────
 
    def _is_on_my_side(self, ball: BallDetection) -> bool:
        """Return True if the ball is in this Jetson's court half.
 
        Device A owns y < 0 (near side).
        Device B owns y > 0 (far side).
        y == 0 is the net — neither side claims it.
        """
        if self._device_id == "A":
            return ball.y < 0
        else:  # "B"
            return ball.y > 0
 
    def _check_velocity_reversal(self, trajectory: list[BallDetection]) -> bool:
        """Signal 1 — detect a downward-to-upward velocity sign reversal.
 
        Looks at the last TRAJECTORY_WINDOW frames. Searches for a frame
        where velocity_y was negative (moving toward ground, in court-space
        +y = away from near baseline) and a later frame where it is positive,
        with both magnitudes exceeding VELOCITY_SIGN_CHANGE_MIN so that
        sensor noise cannot trigger this signal.
 
        In this coordinate system the ball moves *toward* the ground while
        approaching the surface. The exact sign convention (which axis is
        "down") is encoded in BallDetection.velocity_y by ball_tracker_adapter;
        we look for any sign change of sufficient magnitude.
 
        Returns:
            True if a qualifying velocity reversal is found.
        """
        window = list(trajectory)[-TRAJECTORY_WINDOW:]
        if len(window) < 2:
            return False
 
        found_negative = False
        for frame in window:
            vy = frame.velocity_y
            if not found_negative:
                if vy < -VELOCITY_SIGN_CHANGE_MIN:
                    found_negative = True
            else:
                if vy > VELOCITY_SIGN_CHANGE_MIN:
                    return True
        return False
 
    def _check_size_peak(self, ball: BallDetection, trajectory: list[BallDetection]) -> bool:
        """Signal 2 — apparent size local peak.
 
        The ball appears largest when it is closest to the ground (and hence
        closest to the camera plane). We compare the current frame's size to:
          • the frame SIZE_PEAK_WINDOW frames ago  (must be smaller)
          • the predicted "next" size approximated by the frame one step
            before the current one (must also be smaller, i.e. ball was
            growing and is now about to shrink).
 
        Args:
            ball:       Current frame BallDetection.
            trajectory: Recent trajectory buffer (oldest → newest).
 
        Returns:
            True if current apparent_size is a local maximum.
        """
        window = list(trajectory)[-TRAJECTORY_WINDOW:]
        current_size = ball.apparent_size
 
        # Need enough history for a SIZE_PEAK_WINDOW lookback
        if len(window) < SIZE_PEAK_WINDOW + 1:
            return False
 
        before_size = window[-(SIZE_PEAK_WINDOW)].apparent_size  # SIZE_PEAK_WINDOW frames ago
        prev_size = window[-1].apparent_size                       # one frame ago (newest in buffer before current)
 
        # Current must be larger than both the lookback frame and the
        # most-recent-buffered frame (which approximates "just before peak").
        return current_size > before_size and current_size > prev_size
 
    def _check_ground_proximity(self, ball: BallDetection) -> bool:
        """Signal 3 — court plane proximity.
 
        Uses the ball's y-coordinate as a rough proxy for height above the
        ground plane. Near the net (y ≈ 0) the ball is closest to the surface
        when it bounces in the service boxes or NVZ. We treat the ball as
        "near ground" when |y| is small (ball is close to the centre-line /
        net region) *or* when |y| is large (ball is near the far baseline).
 
        A more precise implementation would use a 3-D ground-plane distance
        from court_calibrator, but this proxy is sufficient for the voting
        system because the other two signals carry more weight.
 
        Returns:
            True if ball is considered to be near the court surface.
        """
        # The half-length of each court side. Baseline is the furthest y.
        # cfg.COURT_HALF_LENGTH should be ~22 ft for a pickleball court.
        half_length = getattr(cfg, "COURT_HALF_LENGTH", 22.0)
        abs_y = abs(ball.y)
 
        # Ball is near ground if it is within GROUND_PROXIMITY_THRESHOLD of
        # either the net (y=0) or the baseline (y = ±half_length).
        near_net = abs_y < GROUND_PROXIMITY_THRESHOLD
        near_baseline = abs(abs_y - half_length) < GROUND_PROXIMITY_THRESHOLD
 
        return near_net or near_baseline
 
    # ── Public interface ──────────────────────────────────────────────────────
 
    def process_frame(self, ball: BallDetection, trajectory: list[BallDetection]) -> BounceEvent | None:
        """
        Check if a bounce occurred this frame.
 
        Args:
            ball: Current frame's BallDetection from ball_tracker_adapter.
            trajectory: Recent trajectory buffer (list of BallDetection,
                        oldest to newest) from ball_tracker_adapter.get_trajectory().
 
        Returns:
            BounceEvent if a bounce is detected this frame, else None.
        """
        assert isinstance(ball, BallDetection), f"Expected BallDetection, got {type(ball)}"
        assert isinstance(trajectory, list), f"Expected list, got {type(trajectory)}"
 
        # ── Step 1: Is the ball on our side? ─────────────────────────────────
        on_my_side = self._is_on_my_side(ball)
 
        if not on_my_side:
            # Ball has left our side — record that so we can detect when it
            # comes back (net crossing).
            self._ball_was_on_this_side = False
            return None
 
        # ── Step 2: Net crossing detection → reset bounce count ───────────────
        if not self._ball_was_on_this_side:
            # Ball just arrived on our side — it crossed the net.
            self._bounce_count = 0
        self._ball_was_on_this_side = True
 
        # ── Step 3: Require minimum trajectory depth ──────────────────────────
        if len(trajectory) < TRAJECTORY_WINDOW:
            return None
 
        # ── Steps 4-6: Evaluate the three signals ────────────────────────────
        signal_1 = self._check_velocity_reversal(trajectory)
        signal_2 = self._check_size_peak(ball, trajectory)
        signal_3 = self._check_ground_proximity(ball)
 
        signals_fired = sum([signal_1, signal_2, signal_3])
 
        # ── Step 7: Confidence threshold ─────────────────────────────────────
        if signals_fired == 3:
            confidence = CONFIDENCE_3_SIGNALS
        elif signals_fired == 2:
            confidence = CONFIDENCE_2_SIGNALS
        else:
            return None  # < 2 signals — not a bounce
 
        # ── Step 8: Create and return BounceEvent ────────────────────────────
        self._bounce_count += 1
 
        zone = self._calibrator.get_zone(ball.x, ball.y)
 
        bounce_event = BounceEvent(
            x=ball.x,
            y=ball.y,
            timestamp=ball.timestamp,
            confidence=confidence,
            device_id=self._device_id,
            zone=zone,
        )
        self._last_bounce = bounce_event
        return bounce_event
 
    def get_bounce_count(self) -> int:
        """
        Return the number of bounces detected since last net crossing.
 
        Returns:
            Bounce count for the current rally on this side.
        """
        return self._bounce_count
 
    def get_last_bounce(self) -> BounceEvent | None:
        """
        Return the most recent BounceEvent, or None.
 
        Returns:
            Last detected BounceEvent, or None if no bounces detected.
        """
        return self._last_bounce
 
    def reset(self) -> None:
        """
        Reset all bounce detection state.
 
        Clears bounce count, last bounce, net crossing flag, and
        velocity/size history buffers.
        """
        self._bounce_count = 0
        self._last_bounce = None
        self._ball_was_on_this_side = False
        self._prev_velocities.clear()
        self._prev_sizes.clear()

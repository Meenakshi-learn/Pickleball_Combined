from shared.models import BallDetection, PlayerDetection, BounceEvent
from shared.events import Event, SERVE_INITIATED, SERVE_LEGAL, SERVE_FAULT
from shared.config import cfg

SERVE_VELOCITY_THRESHOLD = 10.0
STATIONARY_VELOCITY_MAX = 5.0
BASELINE_Y = 22.0

_STATE_IDLE = "IDLE"
_STATE_WATCHING = "WATCHING"
_STATE_CONTACT_DETECTED = "CONTACT_DETECTED"
_STATE_WAITING_LANDING = "WAITING_LANDING"


class ServeDetector:
    def __init__(self) -> None:
        self._state: str = _STATE_IDLE
        self._foot_legal: bool = True
        self._contact_timestamp: float = 0.0
        self._serving_player: str = ""
        self._serve_side: str = ""
        self._correct_service_box: str = ""

    # ─────────────────────────────────────────────────────────────────────

    def process_frame(
        self,
        ball: BallDetection | None,
        server: PlayerDetection | None
    ) -> Event | None:

        if ball is None or server is None:
            return None

        speed = (ball.velocity_x**2 + ball.velocity_y**2) ** 0.5

        # ── STATE: IDLE / WATCHING ────────────────────────────────────────
        if self._state in [_STATE_IDLE, _STATE_WATCHING]:

            # Check if ball is near server and stationary
            near_server = (
                server.x_min <= ball.x <= server.x_max and
                server.y_min <= ball.y <= server.y_max
            )

            if near_server and speed < STATIONARY_VELOCITY_MAX:
                self._state = _STATE_WATCHING

            # Detect serve contact (sudden acceleration)
            if speed > SERVE_VELOCITY_THRESHOLD:
                self._contact_timestamp = ball.timestamp

                # Foot legality check
                if self._serving_player == "PLAYER_NEAR":
                    self._foot_legal = server.foot_y < -BASELINE_Y
                else:
                    self._foot_legal = server.foot_y > BASELINE_Y

                self._state = _STATE_CONTACT_DETECTED

                return Event.create(
                    SERVE_INITIATED,
                    timestamp=ball.timestamp,
                    payload={
                        "serving_player": self._serving_player,
                        "serve_side": self._serve_side,
                        "foot_legal": self._foot_legal,
                    }
                )

        # ── STATE: CONTACT DETECTED ───────────────────────────────────────
        elif self._state == _STATE_CONTACT_DETECTED:
            self._state = _STATE_WAITING_LANDING
            return None

        # ── STATE: WAITING LANDING ────────────────────────────────────────
        elif self._state == _STATE_WAITING_LANDING:
            return None

        return None

    # ─────────────────────────────────────────────────────────────────────

    def process_landing(self, bounce: BounceEvent) -> Event:
        assert isinstance(bounce, BounceEvent)

        landing_legal = bounce.zone == self._correct_service_box

        nvz_legal = bounce.zone not in ["NVZ_NEAR", "NVZ_FAR"]

        all_legal = self._foot_legal and landing_legal and nvz_legal

        if all_legal:
            event = Event.create(
                SERVE_LEGAL,
                timestamp=bounce.timestamp,
                payload={
                    "zone": bounce.zone,
                    "serving_player": self._serving_player,
                }
            )
        else:
            faults = []
            if not self._foot_legal:
                faults.append("FOOT_FAULT")
            if not landing_legal:
                faults.append("WRONG_SERVICE_BOX")
            if not nvz_legal:
                faults.append("NVZ_FAULT")

            event = Event.create(
                SERVE_FAULT,
                timestamp=bounce.timestamp,
                payload={
                    "faults": faults,
                    "zone": bounce.zone,
                }
            )

        self._state = _STATE_IDLE
        return event

    # ─────────────────────────────────────────────────────────────────────

    def get_correct_service_box(
        self,
        serve_side: str,
        serving_player: str
    ) -> str:

        if serving_player == "PLAYER_NEAR":
            if serve_side == "RIGHT":
                return "LEFT_SERVICE"
            else:
                return "RIGHT_SERVICE"

        else:  # PLAYER_FAR
            if serve_side == "RIGHT":
                return "RIGHT_SERVICE"
            else:
                return "LEFT_SERVICE"

    # ─────────────────────────────────────────────────────────────────────

    def set_serve_info(self, serving_player: str, serve_side: str) -> None:
        self._serving_player = serving_player
        self._serve_side = serve_side
        self._correct_service_box = self.get_correct_service_box(
            serve_side, serving_player
        )
        self._state = _STATE_IDLE

    # ─────────────────────────────────────────────────────────────────────

    def reset(self) -> None:
        self._state = _STATE_IDLE
        self._foot_legal = True
        self._contact_timestamp = 0.0
        self._serving_player = ""
        self._serve_side = ""
        self._correct_service_box = ""

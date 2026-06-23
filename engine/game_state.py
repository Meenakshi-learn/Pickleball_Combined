"""
engine/game_state.py — Game State Manager

RUNS ON: A only

Single source of truth for the game. Holds score, serve info, phase,
device health, and event history. Notifies registered listeners on
every state change (used by web_server.py for WebSocket push).

DATA FLOW:
  GETS DATA FROM:
    - engine/game_engine.py (score updates, phase changes, serve rotation)
    - infra/health_monitor.py (DeviceHealth snapshots)

  SENDS DATA TO:
    - web/web_server.py (WebSocket push via listener callback)
    - transport/messaging.py (broadcast to B via listener callback)
    - infra/logger.py (state snapshots)
"""

import time

from shared.models import ScoreState, GameState, DeviceHealth
from shared.events import Event


class GameStateManager:
    """Centralized game state with listener-based change notification.

    All state mutations go through this class. On every change, all
    registered listener callbacks are invoked with the new GameState.
    """

    def __init__(self) -> None:
        """
        Initialize game state to defaults.

        Score starts at 0-0, PLAYER_NEAR serving from RIGHT.
        Phase is "IDLE". No events, no health data, no listeners.
        """
        self._score: ScoreState = ScoreState(
            score_near=0,
            score_far=0,
            serving_player="PLAYER_NEAR",
            serve_side="RIGHT",
            is_game_over=False,
            winner=None,
        )
        self._phase: str = "IDLE"
        self._rally_id: int = 0
        self._last_event: dict | None = None
        self._device_health: dict[str, dict] = {}
        self._event_history: list[dict] = []
        self._listeners: list[callable] = []

    # ── State mutation methods ────────────────────────────────────────────────

    def update_score(self, score: ScoreState) -> None:
        """
        Replace the current score state and notify listeners.

        Args:
            score: New ScoreState to store.
        """
        assert isinstance(score, ScoreState), f"Expected ScoreState, got {type(score)}"
        self._score = score
        self._notify()

    def update_phase(self, phase: str) -> None:
        """
        Update the game phase and notify listeners.

        Args:
            phase: New phase string (e.g. "IDLE", "AWAITING_SERVE", "RALLY_ACTIVE").
        """
        assert isinstance(phase, str), f"Expected str, got {type(phase)}"
        self._phase = phase
        self._notify()

    def update_serve(self, serving_player: str, serve_side: str) -> None:
        """
        Update who is serving and from which side, then notify listeners.

        Args:
            serving_player: "PLAYER_NEAR" or "PLAYER_FAR".
            serve_side: "RIGHT" or "LEFT".
        """
        assert serving_player in {"PLAYER_NEAR", "PLAYER_FAR"}, \
            f"Invalid serving_player: '{serving_player}'"
        assert serve_side in {"RIGHT", "LEFT"}, \
            f"Invalid serve_side: '{serve_side}'"

        # Rebuild ScoreState with updated serve info, preserving everything else
        self._score = ScoreState(
            score_near=self._score.score_near,
            score_far=self._score.score_far,
            serving_player=serving_player,
            serve_side=serve_side,
            is_game_over=self._score.is_game_over,
            winner=self._score.winner,
        )
        self._notify()

    def update_health(self, device_id: str, health: DeviceHealth) -> None:
        """
        Update health data for a device and notify listeners.

        Args:
            device_id: "A" or "B".
            health: DeviceHealth snapshot.
        """
        assert device_id in {"A", "B"}, f"Invalid device_id: '{device_id}'"
        assert isinstance(health, DeviceHealth), \
            f"Expected DeviceHealth, got {type(health)}"

        self._device_health[device_id] = health.to_dict()
        self._notify()

    def add_event(self, event: Event) -> None:
        """
        Record an event in history.

        Args:
            event: Event to record. Stores event.payload in history list
                   and as last_event.
        """
        assert isinstance(event, Event), f"Expected Event, got {type(event)}"

        payload = event.payload
        self._event_history.append(payload)
        self._last_event = payload
        # add_event does NOT call _notify — game_engine calls update_score /
        # update_phase after adding the event, which triggers the notification.
        # If a standalone notification is ever needed, call _notify() here.

    def get_state(self) -> GameState:
        """
        Build and return the complete GameState snapshot.

        Returns:
            GameState dataclass with current score, phase, rally_id,
            last_event, device_health, and timestamp.
        """
        return GameState(
            score=self._score,
            phase=self._phase,
            rally_id=self._rally_id,
            last_event=self._last_event,
            device_health=self._device_health,
            timestamp=time.time(),
        )

    def add_listener(self, callback: callable) -> None:
        """
        Register a callback to be invoked on every state change.

        Args:
            callback: Function that accepts a single GameState argument.
                      Called synchronously on every mutation.
        """
        self._listeners.append(callback)

    def _notify(self) -> None:
        """
        Invoke all registered listeners with the current state.
        """
        state = self.get_state()
        for listener in self._listeners:
            try:
                listener(state)
            except Exception as e:
                # Listeners must never crash the state manager.
                # game_engine / logger will see the exception via their own
                # error handling; we log and continue here.
                print(f"[GameStateManager] Listener error: {e}")

    def get_event_history(self) -> list[dict]:
        """
        Return a copy of the event history.

        Returns:
            List of event payload dicts, in chronological order.
        """
        return self._event_history.copy()

    def increment_rally_id(self) -> None:
        """
        Increment rally counter.

        Called by game_engine at the start of each new rally so that
        every event in a rally shares the same rally_id, and the next
        rally gets a fresh one.
        """
        self._rally_id += 1

    def reset(self) -> None:
        """
        Reset game state to initial defaults.

        Score 0-0, PLAYER_NEAR serving RIGHT, phase IDLE, clear history.
        Listeners are preserved — they re-register at startup and should
        not be cleared between games.
        """
        self._score = ScoreState(
            score_near=0,
            score_far=0,
            serving_player="PLAYER_NEAR",
            serve_side="RIGHT",
            is_game_over=False,
            winner=None,
        )
        self._phase = "IDLE"
        self._rally_id = 0
        self._last_event = None
        self._device_health = {}
        self._event_history = []
        self._notify()

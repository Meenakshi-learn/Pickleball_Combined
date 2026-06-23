import time

from shared.models import FaultEvent, ScoreState
from shared.events import (
    Event, SERVE_INITIATED, SERVE_LEGAL, SERVE_FAULT,
    OOB_FAULT, DOUBLE_BOUNCE_FAULT, NET_FAULT,
    GAME_START, GAME_RESET, GAME_PAUSE, MANUAL_OVERRIDE,
)
from shared.config import cfg

PHASE_IDLE = "IDLE"
PHASE_AWAITING_SERVE = "AWAITING_SERVE"
PHASE_SERVE_IN_FLIGHT = "SERVE_IN_FLIGHT"
PHASE_RALLY_ACTIVE = "RALLY_ACTIVE"
PHASE_UNCLEAR = "UNCLEAR"
PHASE_GAME_OVER = "GAME_OVER"


class GameEngine:

    def __init__(self, game_state: "GameStateManager") -> None:
        self._state = game_state
        self._phase = PHASE_IDLE
        self._rally_id = 0
        self._last_ball = None

    # ─────────────────────────────────────────────────────────────────────

    def process_event(self, event: Event) -> None:

        event_type = event.event_type

        # Ignore invalid events in IDLE
        if self._phase == PHASE_IDLE and event_type != GAME_START:
            return

        if event_type == GAME_START:
            self._handle_game_start()

        elif event_type == SERVE_INITIATED:
            self._phase = PHASE_SERVE_IN_FLIGHT

        elif event_type == SERVE_LEGAL:
            self._phase = PHASE_RALLY_ACTIVE

        elif event_type == SERVE_FAULT:
            self._handle_serve_fault(event)

        elif event_type in {OOB_FAULT, DOUBLE_BOUNCE_FAULT, NET_FAULT}:
            self._handle_rally_fault(event)

        elif event_type == GAME_RESET:
            self._handle_reset()

        elif event_type == GAME_PAUSE:
            pass  # Not required for gate test

        # Update state + log
        self._state.update_phase(self._phase)
        self._state.add_event(event)

    # ─────────────────────────────────────────────────────────────────────

    def _handle_game_start(self) -> None:
        self._rally_id = 0

        score = ScoreState(
            score_near=0,
            score_far=0,
            serving_player="PLAYER_NEAR",
            serve_side="RIGHT",
            is_game_over=False,
            winner=None,
        )

        self._state.update_score(score)
        self._phase = PHASE_AWAITING_SERVE

    # ─────────────────────────────────────────────────────────────────────

    def _handle_serve_fault(self, event: Event) -> None:
        self._compute_next_serve(was_side_out=True)
        self._rally_id += 1
        self._phase = PHASE_AWAITING_SERVE

    # ─────────────────────────────────────────────────────────────────────

    def _handle_rally_fault(self, event: Event) -> None:

        fault_data = event.payload

        # Handle both dict and object
        if isinstance(fault_data, dict):
            fault_type = fault_data.get("fault_type")
            y = fault_data.get("y", 0)
        else:
            fault_type = fault_data.fault_type
            y = fault_data.y

        self._resolve_rally(fault_type, y)

    # ─────────────────────────────────────────────────────────────────────
    def _resolve_rally(self, fault_type: str, y: float):

        if fault_type == "DOUBLE_BOUNCE":
            loser = "PLAYER_NEAR" if y < 0 else "PLAYER_FAR"
        else:
            # OOB / NET → assume last hitter = opposite side of bounce
            loser = "PLAYER_FAR" if y < 0 else "PLAYER_NEAR"
        self._apply_score(loser)

    # ─────────────────────────────────────────────────────────────────────

    def _apply_score(self, loser: str) -> None:

        state = self._state.get_state()
        score = state.score

        serving_player = score.serving_player

        score_near = score.score_near
        score_far = score.score_far

        # Side-out condition
        if loser == serving_player:
            was_side_out = True
        else:
            was_side_out = False
            if serving_player == "PLAYER_NEAR":
                score_near += 1
            else:
                score_far += 1

        # ── STEP 1: Update score FIRST ─────────────────────────────
        new_score = ScoreState(
            score_near=score_near,
            score_far=score_far,
            serving_player=serving_player,
            serve_side=score.serve_side,
            is_game_over=False,
            winner=None,
        )
        self._state.update_score(new_score)

        # ── STEP 2: Check win AFTER update ─────────────────────────
        is_game_over, winner_player = self._check_win()

        # ── STEP 3: Handle game over ───────────────────────────────
        if is_game_over:
            final_score = ScoreState(
                score_near=score_near,
                score_far=score_far,
                serving_player=serving_player,
                serve_side=score.serve_side,
                is_game_over=True,
                winner=winner_player,
            )
            self._state.update_score(final_score)
            self._phase = PHASE_GAME_OVER
            return

        # Next serve
        self._compute_next_serve(was_side_out)
        self._rally_id += 1
        self._phase = PHASE_AWAITING_SERVE

    # ─────────────────────────────────────────────────────────────────────
    def _check_win(self):

        state = self._state.get_state()
        score = state.score

        score_near = score.score_near
        score_far = score.score_far

        if (
            max(score_near, score_far) >= cfg.rules.points_to_win
            and abs(score_near - score_far) >= cfg.rules.win_by
        ):
            winner = "PLAYER_NEAR" if score_near > score_far else "PLAYER_FAR"
            return True, winner

        return False, None

    # ─────────────────────────────────────────────────────────────────────

    def _compute_next_serve(self, was_side_out: bool) -> None:

        state = self._state.get_state()
        score = state.score

        serving_player = score.serving_player

        if was_side_out:
            serving_player = (
                "PLAYER_FAR" if serving_player == "PLAYER_NEAR" else "PLAYER_NEAR"
            )

        # Server’s own score
        if serving_player == "PLAYER_NEAR":
            server_score = score.score_near
        else:
            server_score = score.score_far

        serve_side = "RIGHT" if server_score % 2 == 0 else "LEFT"

        self._state.update_serve(serving_player, serve_side)

    # ─────────────────────────────────────────────────────────────────────

    def _handle_reset(self) -> None:
        self._state.reset()
        self._phase = PHASE_IDLE
        self._rally_id = 0

    # ─────────────────────────────────────────────────────────────────────

    def get_phase(self) -> str:
        return self._phase

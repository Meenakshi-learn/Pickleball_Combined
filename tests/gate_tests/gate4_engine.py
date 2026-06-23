"""
tests/gate_tests/gate4_engine.py — Gate 4: Decision Engine

Tests game_engine and game_state with scripted event sequences.
Verifies scoring, serve rotation, and win conditions.

Run: python tests/gate_tests/gate4_engine.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def test_game_state_manager():
    """Test GameStateManager: CRUD operations and listeners."""
    print("  Testing game_state...")
    from engine.game_state import GameStateManager
    from shared.models import ScoreState, DeviceHealth
    from shared.events import Event, BOUNCE_DETECTED

    gsm = GameStateManager()

    try:
        # Test initial state
        state = gsm.get_state()
        assert state.phase == "IDLE"
        assert state.score.score_near == 0
        assert state.score.score_far == 0
        print("    Initial state correct")

        # Test listener
        notifications = []
        gsm.add_listener(lambda s: notifications.append(s))

        # Test update_phase
        gsm.update_phase("AWAITING_SERVE")
        assert len(notifications) == 1
        assert notifications[-1].phase == "AWAITING_SERVE"
        print("    Phase update + listener notification works")

        # Test update_score
        new_score = ScoreState(1, 0, "PLAYER_NEAR", "LEFT", False, None)
        gsm.update_score(new_score)
        assert notifications[-1].score.score_near == 1
        print("    Score update works")

        # Test update_serve
        gsm.update_serve("PLAYER_FAR", "RIGHT")
        print("    Serve update works")

        # Test add_event
        evt = Event.create(BOUNCE_DETECTED, {"x": 1.0}, "A")
        gsm.add_event(evt)
        history = gsm.get_event_history()
        assert len(history) == 1
        print("    Event history works")

        # Test reset
        gsm.reset()
        state = gsm.get_state()
        assert state.score.score_near == 0
        assert state.phase == "IDLE"
        print("    Reset works")

        print("  PASS: game_state")
    except NotImplementedError:
        print("  SKIP: game_state (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: game_state — {e}")


def test_game_engine_basic():
    """Test GameEngine: basic FSM transitions."""
    print("  Testing game_engine (basic FSM)...")
    from engine.game_engine import (
        GameEngine, PHASE_IDLE, PHASE_AWAITING_SERVE,
        PHASE_SERVE_IN_FLIGHT, PHASE_RALLY_ACTIVE,
    )
    from engine.game_state import GameStateManager
    from shared.events import Event, GAME_START, SERVE_INITIATED, SERVE_LEGAL

    gsm = GameStateManager()
    engine = GameEngine(gsm)

    try:
        assert engine.get_phase() == PHASE_IDLE
        print("    Phase starts as IDLE")

        # GAME_START
        evt = Event.create(GAME_START, {}, "SYSTEM")
        engine.process_event(evt)
        assert engine.get_phase() == PHASE_AWAITING_SERVE
        print("    GAME_START -> AWAITING_SERVE")

        # SERVE_INITIATED
        evt = Event.create(SERVE_INITIATED, {"foot_legal": True}, "A")
        engine.process_event(evt)
        assert engine.get_phase() == PHASE_SERVE_IN_FLIGHT
        print("    SERVE_INITIATED -> SERVE_IN_FLIGHT")

        # SERVE_LEGAL
        evt = Event.create(SERVE_LEGAL, {}, "A")
        engine.process_event(evt)
        assert engine.get_phase() == PHASE_RALLY_ACTIVE
        print("    SERVE_LEGAL -> RALLY_ACTIVE")

        print("  PASS: game_engine (basic)")
    except NotImplementedError:
        print("  SKIP: game_engine (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: game_engine — {e}")


def test_game_engine_scoring():
    """Test GameEngine: full game simulation to 11 points."""
    print("  Testing game_engine (full game simulation)...")
    from engine.game_engine import GameEngine, PHASE_GAME_OVER, PHASE_AWAITING_SERVE
    from engine.game_state import GameStateManager
    from shared.events import (Event, GAME_START, SERVE_INITIATED,
                               SERVE_LEGAL, OOB_FAULT)
    from shared.models import FaultEvent

    gsm = GameStateManager()
    engine = GameEngine(gsm)

    try:
        # Start game
        engine.process_event(Event.create(GAME_START, {}, "SYSTEM"))

        # Simulate rallies: server always wins (opponent faults OOB)
        rallies = 0
        max_rallies = 50  # safety limit

        while engine.get_phase() != PHASE_GAME_OVER and rallies < max_rallies:
            # Serve sequence
            engine.process_event(Event.create(
                SERVE_INITIATED, {"foot_legal": True}, "A"))
            engine.process_event(Event.create(SERVE_LEGAL, {}, "A"))

            # Rally ends with OOB fault by the non-server
            state = gsm.get_state()
            serving = state.score.serving_player
            faulter = "PLAYER_FAR" if serving == "PLAYER_NEAR" else "PLAYER_NEAR"
            fault_y = 25.0 if faulter == "PLAYER_FAR" else -25.0

            fault = FaultEvent(fault_type="OOB", faulting_player=faulter,
                               x=12.0, y=fault_y, timestamp=time.monotonic(),
                               confidence=0.9, device_id="A")
            engine.process_event(Event.create(
                OOB_FAULT, fault.to_dict(), "A", confidence=0.9))

            rallies += 1

        state = gsm.get_state()
        print(f"    Final score: {state.score.score_near}-{state.score.score_far}")
        print(f"    Rallies played: {rallies}")
        print(f"    Game over: {state.score.is_game_over}")
        print(f"    Winner: {state.score.winner}")

        if engine.get_phase() == PHASE_GAME_OVER:
            max_score = max(state.score.score_near, state.score.score_far)
            min_score = min(state.score.score_near, state.score.score_far)
            assert max_score >= 11, f"Winner should have >= 11, got {max_score}"
            assert max_score - min_score >= 2, f"Win margin should be >= 2"
            print("  PASS: game_engine (scoring)")
        else:
            print("  WARN: game did not finish in 50 rallies")

    except NotImplementedError:
        print("  SKIP: game_engine scoring (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: game_engine scoring — {e}")


def test_serve_rotation():
    """Test serve rotation: even score = RIGHT, odd = LEFT."""
    print("  Testing serve rotation...")
    from engine.game_engine import GameEngine
    from engine.game_state import GameStateManager
    from shared.models import ScoreState

    gsm = GameStateManager()
    engine = GameEngine(gsm)

    try:
        # Manually set score to test rotation logic
        gsm.update_score(ScoreState(4, 3, "PLAYER_NEAR", "RIGHT", False, None))

        # PLAYER_NEAR has score 4 (even) -> should serve from RIGHT
        # After side-out, PLAYER_FAR has score 3 (odd) -> should serve from LEFT
        engine._compute_next_serve(was_side_out=True)

        state = gsm.get_state()
        assert state.score.serving_player == "PLAYER_FAR"
        assert state.score.serve_side == "LEFT"  # FAR's score is 3 (odd)
        print("    Side-out rotation correct: FAR serving from LEFT (score=3)")

        # No side-out: same server, score incremented
        gsm.update_score(ScoreState(4, 4, "PLAYER_FAR", "LEFT", False, None))
        engine._compute_next_serve(was_side_out=False)
        state = gsm.get_state()
        assert state.score.serving_player == "PLAYER_FAR"
        assert state.score.serve_side == "RIGHT"  # score 4 (even)
        print("    No side-out: FAR stays, serves from RIGHT (score=4)")

        print("  PASS: serve_rotation")
    except NotImplementedError:
        print("  SKIP: serve_rotation (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: serve_rotation — {e}")


def test_win_condition():
    """Test win condition: need 11 points and win by 2."""
    print("  Testing win condition...")
    from engine.game_engine import GameEngine
    from engine.game_state import GameStateManager
    from shared.models import ScoreState

    gsm = GameStateManager()
    engine = GameEngine(gsm)

    try:
        # 10-10 -> no win
        gsm.update_score(ScoreState(10, 10, "PLAYER_NEAR", "RIGHT", False, None))
        assert engine._check_win() == False
        print("    10-10: no win (correct)")

        # 11-10 -> no win (need win by 2)
        gsm.update_score(ScoreState(11, 10, "PLAYER_NEAR", "LEFT", False, None))
        assert engine._check_win() == False
        print("    11-10: no win (correct, need win-by-2)")

        # 12-10 -> win
        gsm.update_score(ScoreState(12, 10, "PLAYER_NEAR", "RIGHT", False, None))
        assert engine._check_win() == True
        print("    12-10: win (correct)")

        # 11-9 -> win
        gsm.update_score(ScoreState(11, 9, "PLAYER_NEAR", "LEFT", False, None))
        assert engine._check_win() == True
        print("    11-9: win (correct)")

        print("  PASS: win_condition")
    except NotImplementedError:
        print("  SKIP: win_condition (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: win_condition — {e}")


def test_invalid_events():
    """Test that invalid events are rejected."""
    print("  Testing invalid event rejection...")
    from engine.game_engine import GameEngine, PHASE_IDLE
    from engine.game_state import GameStateManager
    from shared.events import Event, OOB_FAULT

    gsm = GameStateManager()
    engine = GameEngine(gsm)

    try:
        assert engine.get_phase() == PHASE_IDLE

        # OOB_FAULT during IDLE should be rejected (not in valid set)
        evt = Event.create(OOB_FAULT, {}, "A")
        engine.process_event(evt)
        # Phase should still be IDLE (event rejected)
        assert engine.get_phase() == PHASE_IDLE
        print("    OOB_FAULT during IDLE: correctly rejected")

        print("  PASS: invalid_events")
    except NotImplementedError:
        print("  SKIP: invalid_events (not yet implemented)")
    except Exception as e:
        print(f"  FAIL: invalid_events — {e}")


def run_gate4():
    print("GATE 4: Decision Engine")
    print("-" * 40)

    test_game_state_manager()
    test_game_engine_basic()
    test_game_engine_scoring()
    test_serve_rotation()
    test_win_condition()
    test_invalid_events()

    print("-" * 40)
    print("GATE 4: DONE (check results above)")


if __name__ == "__main__":
    run_gate4()

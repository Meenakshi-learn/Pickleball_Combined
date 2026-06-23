"""
infra/logger.py — Match Event Logger

RUNS ON: A only

Logs all game events and state snapshots to a JSON-lines file for
post-match review and debugging. Each line is a self-contained JSON
object with a timestamp.

DATA FLOW:
  GETS DATA FROM:
    - engine/game_state.py (state snapshots)
    - engine/game_engine.py (events via game_state)

  SENDS DATA TO:
    - Log file on disk at cfg.logging.dir/<timestamp>_match.jsonl
"""

import json
import os
import time
from datetime import datetime

from shared.models import GameState
from shared.events import Event
from shared.config import cfg

# ── Constants ────────────────────────────────────────────────────────────────

LOG_DIR = cfg.logging.dir


class MatchLogger:
    """JSON-lines match logger.

    Creates a new log file per match. Each entry is a JSON object on
    its own line, with a monotonic timestamp and entry type.
    """

    def __init__(self) -> None:
        """
        Initialize logger state.

        The log file is not opened until init_log() is called.
        """
        self._file = None
        self._filepath: str = ""
        self._event_count: int = 0

    def init_log(self) -> None:
        """
        Create the log directory and open a new log file.

        IMPLEMENTATION STEPS:
          1. os.makedirs(LOG_DIR, exist_ok=True)
          2. Generate filename: {timestamp}_match.jsonl
             timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
          3. self._filepath = os.path.join(LOG_DIR, filename)
          4. self._file = open(self._filepath, "w")
          5. Write header entry: {"type": "MATCH_START", "timestamp": time.monotonic()}
        """
        raise NotImplementedError("Create log directory and open log file")

    def log_event(self, event: Event) -> None:
        """
        Log a game event.

        Args:
            event: Event to log.

        IMPLEMENTATION STEPS:
          1. entry = {"type": "EVENT", "event_type": event.event_type,
             "payload": event.payload, "timestamp": event.timestamp,
             "device_id": event.device_id, "confidence": event.confidence}
          2. self._file.write(json.dumps(entry) + "\\n")
          3. self._file.flush()
          4. self._event_count += 1
        """
        raise NotImplementedError("Write event entry to log file")

    def log_state(self, state: GameState) -> None:
        """
        Log a game state snapshot.

        Args:
            state: GameState to log.

        IMPLEMENTATION STEPS:
          1. entry = {"type": "STATE", "state": state.to_dict(),
             "timestamp": time.monotonic()}
          2. self._file.write(json.dumps(entry) + "\\n")
          3. self._file.flush()
        """
        raise NotImplementedError("Write state snapshot to log file")

    def finalize(self) -> None:
        """
        Write summary and close the log file.

        IMPLEMENTATION STEPS:
          1. Write footer: {"type": "MATCH_END", "event_count": self._event_count,
             "timestamp": time.monotonic()}
          2. self._file.close()
        """
        raise NotImplementedError("Write footer and close log file")

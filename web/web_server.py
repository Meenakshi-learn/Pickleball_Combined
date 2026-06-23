"""
web/web_server.py — Dashboard Web Server

RUNS ON: A only

FastAPI server providing:
  - WebSocket at /ws for real-time state push to the browser dashboard
  - REST GET /api/state and /api/events for polling
  - REST POST endpoints for manual overrides, game control
  - Static file serving for the web frontend (index.html, app.js, style.css)

DATA FLOW:
  GETS DATA FROM:
    - engine/game_state.py (state change listener callback)
    - Dashboard user (HTTP POST requests for overrides)

  SENDS DATA TO:
    - Browser dashboard (WebSocket push + REST responses)
    - engine/game_engine.py (override events via callback)
"""

import threading
import json
import asyncio

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
import uvicorn

from shared.models import GameState
from shared.events import Event, MANUAL_OVERRIDE, GAME_START, GAME_RESET, GAME_PAUSE
from shared.config import cfg

# ── Module state ─────────────────────────────────────────────────────────────

_connected_clients: set = set()
_game_engine_ref = None
_game_state_ref = None
_app: FastAPI = FastAPI(title="Pickleball Dashboard")


def start_server(port: int, game_state: "GameStateManager", game_engine: "GameEngine") -> threading.Thread:
    """
    Start the web server in a background thread.

    Registers a listener on game_state for WebSocket push. Serves the
    dashboard frontend and API endpoints.

    Args:
        port: HTTP port to listen on (default from cfg.web.port).
        game_state: GameStateManager instance to read state from.
        game_engine: GameEngine instance to send override events to.

    Returns:
        The started daemon Thread running uvicorn.

    IMPLEMENTATION STEPS:
      1. Store game_engine and game_state references in module globals
      2. Register _on_state_change as a listener on game_state
      3. Mount static files from web/web_frontend/ directory
      4. Start uvicorn in a daemon thread: uvicorn.run(_app, host="0.0.0.0", port=port)
      5. Return the thread
    """
    raise NotImplementedError("Start FastAPI server with WebSocket and REST endpoints")


def _on_state_change(state: GameState) -> None:
    """
    Listener callback invoked by GameStateManager on every state change.

    Pushes the new state to all connected WebSocket clients.

    Args:
        state: Updated GameState snapshot.

    IMPLEMENTATION STEPS:
      1. Serialize state to JSON: json.dumps(state.to_dict())
      2. For each client in _connected_clients:
         asyncio send the JSON string (handle disconnected clients)
    """
    raise NotImplementedError("Push state update to all WebSocket clients")


# ── WebSocket endpoint ───────────────────────────────────────────────────────

@_app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """
    WebSocket endpoint for real-time dashboard updates.

    On connect: add to _connected_clients, send current state.
    On disconnect: remove from _connected_clients.

    IMPLEMENTATION STEPS:
      1. await websocket.accept()
      2. Add to _connected_clients
      3. Send current state: await websocket.send_text(json.dumps(state.to_dict()))
      4. Loop: await websocket.receive_text() (keep connection alive)
      5. On WebSocketDisconnect: remove from _connected_clients
    """
    raise NotImplementedError("WebSocket connection lifecycle")


# ── REST endpoints ───────────────────────────────────────────────────────────

@_app.get("/api/state")
async def get_state() -> dict:
    """
    Return current game state as JSON.

    Returns:
        GameState dict with score, phase, serve info, health.
    """
    raise NotImplementedError("Return current game state")


@_app.get("/api/events")
async def get_events() -> list:
    """
    Return event history as JSON array.

    Returns:
        List of event payload dicts.
    """
    raise NotImplementedError("Return event history")


@_app.post("/api/override/point")
async def override_point(body: dict) -> dict:
    """
    Award a point to a player via manual override.

    Args:
        body: {"player": "PLAYER_NEAR" or "PLAYER_FAR"}

    Returns:
        {"status": "ok"} on success.

    IMPLEMENTATION STEPS:
      1. Extract player from body
      2. Create MANUAL_OVERRIDE event with player in payload
      3. Send to game_engine via process_event()
      4. Return {"status": "ok"}
    """
    raise NotImplementedError("Process manual point override")


@_app.post("/api/override/undo")
async def override_undo() -> dict:
    """
    Undo the last scoring action.

    Returns:
        {"status": "ok"} on success.
    """
    raise NotImplementedError("Undo last score change")


@_app.post("/api/game/start")
async def game_start() -> dict:
    """
    Start a new game.

    Returns:
        {"status": "ok"} on success.
    """
    raise NotImplementedError("Send GAME_START event to engine")


@_app.post("/api/game/reset")
async def game_reset() -> dict:
    """
    Reset the current game.

    Returns:
        {"status": "ok"} on success.
    """
    raise NotImplementedError("Send GAME_RESET event to engine")


@_app.post("/api/game/pause")
async def game_pause() -> dict:
    """
    Pause or resume the current game.

    Returns:
        {"status": "ok"} on success.
    """
    raise NotImplementedError("Send GAME_PAUSE event to engine")

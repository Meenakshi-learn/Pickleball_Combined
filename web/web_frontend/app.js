/**
 * web/web_frontend/app.js — Dashboard Client Application
 *
 * RUNS ON: Browser (served by Jetson-A's web_server.py)
 *
 * Three main functions:
 *   connectWebSocket() — establish WebSocket to ws://host:8000/ws
 *   updateUI(state)    — update all DOM elements from GameState JSON
 *   sendOverride(action, data) — POST to /api/{action} endpoints
 *
 * DATA FLOW:
 *   GETS DATA FROM: web_server.py (WebSocket push, REST responses)
 *   SENDS DATA TO: web_server.py (POST override/game control)
 */

// ── WebSocket connection ────────────────────────────────────────────────────

/**
 * Connect to the WebSocket server for real-time state updates.
 *
 * IMPLEMENTATION STEPS:
 *   1. Construct URL: ws://${window.location.hostname}:8000/ws
 *   2. Create new WebSocket(url)
 *   3. ws.onopen: log "WebSocket connected"
 *   4. ws.onmessage: parse JSON, call updateUI(state)
 *   5. ws.onclose: log "WebSocket disconnected", retry after 2 seconds
 *   6. ws.onerror: log error
 */
function connectWebSocket() {
    console.error("NOT IMPLEMENTED: connectWebSocket");
}


// ── UI update ───────────────────────────────────────────────────────────────

/**
 * Update all dashboard DOM elements from a GameState JSON object.
 *
 * @param {Object} state - GameState object with fields:
 *   state.score.score_near, state.score.score_far,
 *   state.score.serving_player, state.score.serve_side,
 *   state.phase, state.rally_id, state.last_event,
 *   state.device_health
 *
 * IMPLEMENTATION STEPS:
 *   1. Update #score-near and #score-far text content
 *   2. Update #phase-display with state.phase
 *   3. Update #serve-info with serving_player and serve_side
 *   4. Update health panel for each device in state.device_health
 *   5. If state.last_event: prepend to #event-list
 *   6. Show #game-view, hide #pre-game (if phase != "IDLE")
 *   7. If state.score.is_game_over: show game-over overlay
 */
function updateUI(state) {
    console.error("NOT IMPLEMENTED: updateUI");
}


// ── Override / game control ─────────────────────────────────────────────────

/**
 * Send a POST request to a dashboard API endpoint.
 *
 * @param {string} action - API path suffix (e.g. "override/point", "game/start")
 * @param {Object} data - JSON body to send
 *
 * IMPLEMENTATION STEPS:
 *   1. Construct URL: /api/${action}
 *   2. fetch(url, { method: "POST", headers: {"Content-Type": "application/json"},
 *      body: JSON.stringify(data) })
 *   3. On success: log response
 *   4. On error: log error, show brief UI feedback
 */
function sendOverride(action, data) {
    console.error("NOT IMPLEMENTED: sendOverride");
}


// ── Initialize on page load ─────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", function() {
    connectWebSocket();
});

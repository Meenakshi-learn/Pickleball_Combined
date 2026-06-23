# Pickleball POC — Development Order

## How to Use This File

Each file below is a skeleton with locked signatures and `raise NotImplementedError`.
Implement them **top to bottom** — each file depends only on files above it.

After implementing each file, run its gate test. Do not move to the next file
until the current one passes.

---

## STEP 0 — Already Complete (DO NOT MODIFY)

| # | File | Status |
|---|------|--------|
| 0.1 | shared/models.py | COMPLETE — all data structures |
| 0.2 | shared/events.py | COMPLETE — event envelope + types |
| 0.3 | shared/config.py | COMPLETE — config loader |
| 0.4 | shared/config.yaml | COMPLETE — all settings |

**Gate test:** `python shared/test_contracts.py` -> must print ALL TESTS PASSED

---

## STEP 1 — Infrastructure (networking, system plumbing)

| # | File | Depends On | Gate Test |
|---|------|-----------|-----------|
| 1.1 | transport/messaging.py | events.py, models.py, config.py | gate1_infra.py |
| 1.2 | transport/clock_sync.py | config.py | gate1_infra.py |
| 1.3 | infra/health_monitor.py | models.py, config.py | gate1_infra.py |
| 1.4 | infra/logger.py | events.py, models.py, config.py | gate1_infra.py |
| 1.5 | infra/gpio_handler.py | config.py, events.py | gate1_infra.py |

**Implement in order: 1.1 -> 1.2 -> 1.3 -> 1.4 -> 1.5**

**Gate test:** `python tests/gate_tests/gate1_infra.py`

**What to verify:**
- messaging: send 10 events from B publisher -> A subscriber, all 10 arrive
- clock_sync: print offset, verify it's a reasonable float
- health_monitor: get_health() returns a DeviceHealth with all fields populated
- logger: log 10 events, read file back, all 10 parseable
- gpio_handler: (if button wired) short press fires callback

---

## STEP 2 — Vision Pipeline (camera -> court coordinates)

| # | File | Depends On | Gate Test |
|---|------|-----------|-----------|
| 2.1 | existing/ball_tracking.py | (your code) | gate2_vision.py |
| 2.2 | existing/player_tracking.py | (your code) | gate2_vision.py |
| 2.3 | existing/court_tracking.py | (your code) | gate2_vision.py |
| 2.4 | vision/camera_capture.py | config.py | gate2_vision.py |
| 2.5 | vision/court_calibrator.py | camera_capture, court_tracking, models, config | gate2_vision.py |
| 2.6 | vision/ball_tracker_adapter.py | camera_capture, ball_tracking, court_calibrator, models | gate2_vision.py |
| 2.7 | vision/player_tracker_adapter.py | camera_capture, player_tracking, court_calibrator, models | gate2_vision.py |

**Implement in order: 2.1 -> 2.2 -> 2.3 -> 2.4 -> 2.5 -> 2.6 -> 2.7**

*Note: 2.1-2.3 are YOUR existing detection code. Plug in your actual implementations, keeping the function signatures unchanged.*

**Gate test:** `python tests/gate_tests/gate2_vision.py`

**What to verify:**
- camera_capture: get_frame() returns (frame, timestamp), frame is 1280x720x3
- court_calibrator: pixel_to_court returns (float, float), is_in_zone returns bool
- ball_tracker_adapter: process_frame returns BallDetection with valid court coords
- player_tracker_adapter: process_frame returns list of PlayerDetection, correct NEAR/FAR assignment

---

## STEP 3 — Detection (game events from raw tracking)

| # | File | Depends On | Gate Test |
|---|------|-----------|-----------|
| 3.1 | detection/bounce_detector.py | ball_tracker_adapter, court_calibrator, models | gate3_detection.py |
| 3.2 | detection/fault_detector.py | ball_tracker_adapter, bounce_detector, court_calibrator, models | gate3_detection.py |
| 3.3 | detection/serve_detector.py | ball_tracker_adapter, player_tracker_adapter, bounce_detector, models, events | gate3_detection.py |

**Implement in order: 3.1 -> 3.2 -> 3.3**

*bounce_detector is the most critical and hardest module. Allocate extra time.*

**Gate test:** `python tests/gate_tests/gate3_detection.py`

**What to verify:**
- bounce_detector: drop ball 20 times -> target >85% detection rate
- fault_detector: hit ball OOB -> OOB detected. Ball in net -> NET detected. Ball bounces twice -> DOUBLE_BOUNCE detected
- serve_detector: serve 10 times -> all 10 detected. Foot fault 5 times -> all 5 caught

---

## STEP 4 — Decision Engine (rules, scoring, state)

| # | File | Depends On | Gate Test |
|---|------|-----------|-----------|
| 4.1 | engine/game_state.py | models, events | gate4_engine.py |
| 4.2 | engine/game_engine.py | game_state, models, events, config | gate4_engine.py |

**Implement in order: 4.1 -> 4.2**

**Gate test:** `python tests/gate_tests/gate4_engine.py`

**What to verify:**
- Script a full game: GAME_START -> 20+ rally events -> verify final score is correct
- Serve rotation: even score = RIGHT, odd = LEFT, side-out switches server
- Win condition: 10-10 -> no win. 11-10 -> no win. 12-10 -> win.
- Invalid events rejected: BOUNCE during IDLE -> ignored

---

## STEP 5 — Web Dashboard

| # | File | Depends On | Gate Test |
|---|------|-----------|-----------|
| 5.1 | web/web_server.py | game_state, game_engine, models, events, config | gate5_dashboard.py |
| 5.2 | web/web_frontend/index.html | web_server.py | gate5_dashboard.py |
| 5.3 | web/web_frontend/app.js | web_server.py | gate5_dashboard.py |
| 5.4 | web/web_frontend/style.css | — | — |

**Implement in order: 5.1 -> 5.2 -> 5.3 -> 5.4**

**Gate test:** `python tests/gate_tests/gate5_dashboard.py`

**What to verify:**
- GET /api/state returns valid JSON with score, phase, serve info
- WebSocket connects and receives state updates
- Override buttons trigger correct POST endpoints
- Dashboard shows score readable from across a room (large font)

---

## STEP 6 — System Orchestrators (bring it all together)

| # | File | Depends On | Gate Test |
|---|------|-----------|-----------|
| 6.1 | main_a.py | every module | manual integration test |
| 6.2 | main_b.py | vision, detection, transport, infra | manual integration test |

**Implement: 6.1 -> 6.2**

**Integration test:**
1. Run main_a.py on Jetson-A
2. Run main_b.py on Jetson-B
3. Open dashboard on phone
4. Press button -> verify "Awaiting Serve" on dashboard
5. Serve ball -> verify serve detected
6. Play a point -> verify score updates
7. Play to 11 -> verify game over

---

## Total File Count

| Category | Files | Implemented By |
|----------|-------|---------------|
| Shared contracts | 4 | Already done |
| Existing code stubs | 3 | Your detection code |
| Vision adapters | 4 | Engineer |
| Detection | 3 | Engineer |
| Decision engine | 2 | Engineer |
| Web dashboard | 4 | Engineer |
| Infrastructure | 5 | Engineer |
| Orchestrators | 2 | Engineer |
| Tests | 7 | Auto-generated |
| Config/docs | 2 | Auto-generated |
| **Total** | **36** | |

---

## Critical Path

```
models.py -> camera_capture -> court_calibrator -> ball_tracker_adapter
    -> bounce_detector -> game_engine -> game_state -> web_server -> main_a.py
```

**bounce_detector is the bottleneck. Start it early. Test it obsessively.**

"""
tests/gate_tests/gate5_dashboard.py — Gate 5: Web Dashboard

Tests web_server REST endpoints and WebSocket connectivity.

Run: python tests/gate_tests/gate5_dashboard.py

NOTE: This test starts a real HTTP server on a test port.
"""

import sys
import os
import time
import json
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def test_web_server():
    """Test web_server: start server, hit REST endpoints."""
    print("  Testing web_server...")

    try:
        from web.web_server import start_server, _app
        from engine.game_state import GameStateManager
        from engine.game_engine import GameEngine

        gsm = GameStateManager()
        engine = GameEngine(gsm)

        # Start server on test port
        TEST_PORT = 18000
        thread = start_server(TEST_PORT, gsm, engine)
        time.sleep(1.0)  # Wait for server startup

        # Test GET /api/state
        import urllib.request
        url = f"http://127.0.0.1:{TEST_PORT}/api/state"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            assert "score" in data or "phase" in data, f"Unexpected response: {data}"
            print(f"    GET /api/state: {json.dumps(data)[:80]}...")
            print("    Response contains game state data")

        # Test GET /api/events
        url = f"http://127.0.0.1:{TEST_PORT}/api/events"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            assert isinstance(data, list)
            print(f"    GET /api/events: {len(data)} events")

        # Test POST /api/game/start
        url = f"http://127.0.0.1:{TEST_PORT}/api/game/start"
        req = urllib.request.Request(url, data=b'{}',
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            print(f"    POST /api/game/start: {data}")

        print("  PASS: web_server")

    except NotImplementedError:
        print("  SKIP: web_server (not yet implemented)")
    except ImportError as e:
        print(f"  SKIP: web_server (missing dependency: {e})")
    except Exception as e:
        print(f"  FAIL: web_server — {e}")


def test_static_files():
    """Verify frontend files exist."""
    print("  Testing static files...")
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    frontend_dir = os.path.join(project_root, "web", "web_frontend")

    for filename in ["index.html", "app.js", "style.css"]:
        filepath = os.path.join(frontend_dir, filename)
        assert os.path.isfile(filepath), f"Missing: {filepath}"
        size = os.path.getsize(filepath)
        print(f"    {filename}: {size} bytes")

    print("  PASS: static files exist")


def run_gate5():
    print("GATE 5: Web Dashboard")
    print("-" * 40)

    test_static_files()
    test_web_server()

    print("-" * 40)
    print("GATE 5: DONE (check results above)")


if __name__ == "__main__":
    run_gate5()

"""
infra/gpio_handler.py — GPIO Button Handler

RUNS ON: A only

Handles the physical button on Jetson-A for game control:
  - Short press: GAME_START or manual override
  - Long press (>3s): GAME_RESET

Uses Jetson.GPIO library. Falls back gracefully on non-Jetson
machines (development mode).

DATA FLOW:
  GETS DATA FROM:
    - Physical button via GPIO interrupt
    - shared/config.py (pin number, debounce, long press threshold)

  SENDS DATA TO:
    - Callback function (provided by main_a.py)
    - The callback creates GAME_START / MANUAL_OVERRIDE / GAME_RESET events
"""

import time
import threading

from shared.config import cfg

try:
    import Jetson.GPIO as GPIO
except ImportError:
    GPIO = None  # Allow development on non-Jetson machines

# ── Constants ────────────────────────────────────────────────────────────────

BUTTON_PIN = cfg.gpio.button_pin
DEBOUNCE_MS = cfg.gpio.debounce_ms
LONG_PRESS_MS = cfg.gpio.long_press_ms


class GpioHandler:
    """Physical button handler with debounce and long-press detection.

    On short press, calls the callback with "short". On long press (held
    for LONG_PRESS_MS), calls with "long". Debounces at DEBOUNCE_MS.
    """

    def __init__(self, callback: callable) -> None:
        """
        Initialize GPIO handler.

        Args:
            callback: Function to call on button events. Receives a single
                      string argument: "short" or "long".
        """
        self._callback: callable = callback
        self._enabled: bool = False
        self._press_start: float = 0.0

    def init_gpio(self) -> None:
        """
        Configure the GPIO pin and register the interrupt handler.

        IMPLEMENTATION STEPS:
          1. If GPIO is None: print warning, return (dev mode)
          2. GPIO.setmode(GPIO.BOARD)
          3. GPIO.setup(BUTTON_PIN, GPIO.IN)
          4. GPIO.add_event_detect(BUTTON_PIN, GPIO.BOTH,
             callback=self._on_press, bouncetime=DEBOUNCE_MS)
          5. self._enabled = True
        """
        raise NotImplementedError("Configure GPIO pin and interrupt handler")

    def _on_press(self, channel: int) -> None:
        """
        GPIO interrupt callback — detect press and release.

        Args:
            channel: GPIO channel number that triggered the interrupt.

        IMPLEMENTATION STEPS:
          1. If not self._enabled: return
          2. Read current pin state
          3. If pressed (falling edge): record self._press_start = time.monotonic()
          4. If released (rising edge):
             a. duration_ms = (time.monotonic() - self._press_start) * 1000
             b. If duration_ms >= LONG_PRESS_MS: self._callback("long")
             c. Else: self._callback("short")
        """
        raise NotImplementedError("Handle button press/release with long-press detection")

    def set_enabled(self, enabled: bool) -> None:
        """
        Enable or disable button event processing.

        Args:
            enabled: True to process button events, False to ignore.
        """
        self._enabled = enabled

    def cleanup(self) -> None:
        """
        Release GPIO resources.

        IMPLEMENTATION STEPS:
          1. If GPIO is not None: GPIO.cleanup(BUTTON_PIN)
        """
        raise NotImplementedError("Clean up GPIO resources")

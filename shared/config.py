"""
Configuration loader for the pickleball auto-scoring system.

Loads all system settings from a YAML file and exposes them as a
dot-notation accessible singleton. Both Jetsons use the same config.yaml
structure but with different device.role values.

Usage:
    from shared.config import cfg
    print(cfg.camera.fps)        # 30
    print(cfg.network.event_port) # 5555
"""

import os
import sys

import yaml


class ConfigNode:
    """Wraps a dict to allow dot-notation access.

    Nested dicts are automatically wrapped in ConfigNode instances.
    Missing keys raise AttributeError with a clear message.
    """

    def __init__(self, data: dict, path: str = "cfg") -> None:
        self._data = data
        self._path = path

    def __getattr__(self, name: str):
        if name.startswith("_"):
            return super().__getattribute__(name)
        if name not in self._data:
            raise AttributeError(
                f"Config key '{name}' not found at path '{self._path}.{name}'. "
                f"Available keys: {list(self._data.keys())}"
            )
        value = self._data[name]
        if isinstance(value, dict):
            return ConfigNode(value, path=f"{self._path}.{name}")
        return value

    def __repr__(self) -> str:
        return f"ConfigNode({self._data!r})"

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def keys(self):
        return self._data.keys()


REQUIRED_SECTIONS = frozenset({
    "device", "camera", "network", "gpio",
    "court", "thresholds", "rules", "web", "logging",
})


def load_config(path: str) -> ConfigNode:
    """Read a YAML config file and return a ConfigNode.

    Validates that all required top-level sections exist.
    Individual keys are validated on access (AttributeError on missing).
    """
    with open(path, "r") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping at the top level")

    missing = REQUIRED_SECTIONS - set(data.keys())
    if missing:
        raise KeyError(
            f"Config file {path} is missing required top-level sections: {sorted(missing)}"
        )

    return ConfigNode(data)


def _find_config_path() -> str:
    """Locate the config file in priority order:

    1. PICKLEBALL_CONFIG environment variable
    2. shared/config.yaml relative to this file's directory
    3. ./config.yaml in the current working directory
    """
    # 1. Environment variable
    env_path = os.environ.get("PICKLEBALL_CONFIG")
    if env_path and os.path.isfile(env_path):
        return env_path

    # 2. Relative to this file's directory
    this_dir = os.path.dirname(os.path.abspath(__file__))
    sibling_path = os.path.join(this_dir, "config.yaml")
    if os.path.isfile(sibling_path):
        return sibling_path

    # 3. Current working directory
    cwd_path = os.path.join(os.getcwd(), "config.yaml")
    if os.path.isfile(cwd_path):
        return cwd_path

    raise FileNotFoundError(
        "Could not find config.yaml. Searched:\n"
        f"  1. PICKLEBALL_CONFIG env var: {env_path!r}\n"
        f"  2. {sibling_path}\n"
        f"  3. {cwd_path}\n"
        "Set the PICKLEBALL_CONFIG environment variable or place config.yaml "
        "in the shared/ directory."
    )


# ── Module-level singleton ────────────────────────────────────────────────────

cfg = load_config(_find_config_path())

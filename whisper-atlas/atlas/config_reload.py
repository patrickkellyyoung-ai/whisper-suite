"""Safe runtime configuration reload (ATLAS-006).

Hot-reloadable fields (applied live):   log_level, max_queue
Restart-required fields (never live):   port, backend

A reload is all-or-nothing with respect to restart-required fields: if any of
them changed, the reload returns restart_required=True and the active state is
left exactly as it was, including hot fields that were also edited in the same
reload. The caller restarts to pick up the full new config.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping

HOT_FIELDS = ("log_level", "max_queue")
RESTART_FIELDS = ("port", "backend")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

_DEFAULTS: dict[str, Any] = {
    "log_level": "INFO",
    "max_queue": 64,
    "port": 8000,
    "backend": "cpu",
}


@dataclass
class ReloadResult:
    restart_required: bool
    applied: dict[str, Any] = field(default_factory=dict)
    pending_restart: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _validate(key: str, value: Any) -> None:
    if key == "log_level":
        if value not in LOG_LEVELS:
            raise ValueError(f"log_level must be one of {LOG_LEVELS}")
    elif key == "max_queue":
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError("max_queue must be a positive integer")
    elif key == "port":
        if not isinstance(value, int) or isinstance(value, bool) or not (0 < value < 65536):
            raise ValueError("port must be an integer in 1..65535")
    elif key == "backend":
        if not isinstance(value, str) or not value:
            raise ValueError("backend must be a non-empty string")


class RuntimeConfig:
    """Holds the active configuration and applies reloads safely."""

    def __init__(self, initial: Mapping[str, Any] | None = None) -> None:
        self._active: dict[str, Any] = deepcopy(_DEFAULTS)
        if initial:
            for k, v in initial.items():
                if k not in _DEFAULTS:
                    raise KeyError(f"unknown config field: {k}")
                _validate(k, v)
                self._active[k] = v

    @property
    def active(self) -> dict[str, Any]:
        return deepcopy(self._active)

    def get(self, key: str) -> Any:
        return self._active[key]

    def reload(self, new_config: Mapping[str, Any]) -> ReloadResult:
        """Apply new_config. Restart-required changes block all mutation."""
        unknown = set(new_config) - set(_DEFAULTS)
        if unknown:
            return ReloadResult(restart_required=False,
                                error=f"unknown config fields: {sorted(unknown)}")

        # Validate every submitted value before touching state.
        try:
            for k, v in new_config.items():
                _validate(k, v)
        except ValueError as exc:
            return ReloadResult(restart_required=False, error=str(exc))

        changed = {k: v for k, v in new_config.items() if self._active[k] != v}
        restart_changes = {k: v for k, v in changed.items() if k in RESTART_FIELDS}
        hot_changes = {k: v for k, v in changed.items() if k in HOT_FIELDS}

        if restart_changes:
            # Unsafe change present: do not mutate anything.
            return ReloadResult(restart_required=True, applied={}, pending_restart=restart_changes)

        for k, v in hot_changes.items():
            self._active[k] = v
        return ReloadResult(restart_required=False, applied=hot_changes, pending_restart={})

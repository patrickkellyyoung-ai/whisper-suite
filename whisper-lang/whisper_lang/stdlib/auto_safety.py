"""Opt-in execution guards, not a sandbox: kill checks occur between actions."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

from dataclasses import dataclass
import inspect
import logging
from pathlib import Path
import threading
import time
from typing import Callable, TypeVar

LOG = logging.getLogger(__name__)
T = TypeVar("T")


class SafetyError(RuntimeError):
    pass


class ApprovalDenied(SafetyError):
    pass


class Stopped(SafetyError):
    pass


class KillSwitch:
    def __init__(self, marker: str | Path | None = None):
        self.marker = Path(marker) if marker is not None else None
        self._event = threading.Event()

    def stop(self):
        self._event.set()

    def check(self):
        if self._event.is_set():
            raise Stopped("automation kill switch is active")
        if self.marker is not None:
            try:
                self.marker.stat()
            except FileNotFoundError:
                return
            raise Stopped("automation kill-switch marker exists")


@dataclass(frozen=True)
class AuditEvent:
    name: str
    outcome: str
    timestamp: float


@dataclass(frozen=True)
class DryRun:
    name: str
    executed: bool = False


def terminal_approval(name: str) -> bool:
    """Explicit interactive approver; non-interactive sessions fail closed."""
    if not sys.stdin.isatty():
        raise ApprovalDenied("interactive approval requires a terminal")
    try:
        return input(f"Execute {name!r}? Type yes to approve: ").strip().lower() == "yes"
    except EOFError as exc:
        raise ApprovalDenied("approval input ended") from exc


class SafetyGuard:
    def __init__(self, *, dry_run: bool = True, approve: Callable[[str], bool] | None = None,
                 kill_switch: KillSwitch | None = None):
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be boolean")
        if approve is not None and not callable(approve):
            raise TypeError("approve must be callable")
        self.dry_run, self.approve = dry_run, approve
        self.kill_switch = kill_switch if kill_switch is not None else KillSwitch()
        self._lock = threading.Lock()
        self._events: list[AuditEvent] = []

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def _record(self, name: str, outcome: str):
        with self._lock:
            self._events.append(AuditEvent(name, outcome, time.time()))
        LOG.info("Automation action %r: %s", name, outcome)

    def _check(self, name: str):
        try:
            self.kill_switch.check()
        except Stopped:
            self._record(name, "stopped")
            raise

    def execute(self, name: str, action: Callable[[], T], *, destructive: bool = True) -> T | DryRun:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("action requires a nonempty name")
        if (not callable(action) or inspect.iscoroutinefunction(action)
                or inspect.iscoroutinefunction(getattr(action, "__call__", None))):
            raise TypeError("action must be a synchronous callable")
        if type(destructive) is not bool:
            raise ValueError("destructive must be boolean")
        self._check(name)
        if self.dry_run:
            self._record(name, "dry-run")
            return DryRun(name)
        if destructive:
            if self.approve is None:
                self._record(name, "denied")
                raise ApprovalDenied("destructive execution requires an explicit approver")
            approved = False
            try:
                decision = self.approve(name)
                if type(decision) is not bool:
                    raise SafetyError("approver must return an actual boolean")
                approved = decision
            finally:
                if not approved:
                    self._record(name, "denied")
            if not approved:
                raise ApprovalDenied("action was not approved")
        self._check(name)
        self._record(name, "started")
        completed = False
        try:
            result = action()
            completed = True
            return result
        finally:
            self._record(name, "completed" if completed else "failed")


EXPORTS = {"SafetyGuard": SafetyGuard, "KillSwitch": KillSwitch, "terminal_approval": terminal_approval}


def main():
    calls = []
    guard = SafetyGuard()
    result = guard.execute("example", lambda: calls.append(1))
    assert isinstance(result, DryRun) and not result.executed and calls == []
    guard.kill_switch.stop()
    try:
        guard.execute("blocked", lambda: calls.append(2))
    except Stopped:
        assert calls == []
    else:
        raise AssertionError("kill switch did not stop execution")
    print("WHISP-592 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""APEX-145: Human pause & manual takeover API for Whisper APEX.

Autonomy stops the moment a human says so. This module is the latch:

  RUNNING --pause--> PAUSED --takeover--> MANUAL --resume--> RUNNING
  RUNNING -----------takeover------------^        PAUSED --resume--> RUNNING

Generation loops consult the controller between steps: ``assert_running``
raises while paused or under manual takeover, and ``run_step`` refuses to
execute the step at all. Every transition is audit-logged with actor,
reason, and a monotonic sequence number, and the HTTP-shaped ``handle``
surface maps each transition/onlooker route to a status code a server
adapter can mount unchanged (409 for an illegal transition, 400 for a
missing actor, 404/405 for unknown routes - never a bare exception).

State is in-memory with explicit snapshot/restore for the durability
layer; thread-safe under one lock.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

STATE_RUNNING = "RUNNING"
STATE_PAUSED = "PAUSED"
STATE_MANUAL = "MANUAL"


class TakeoverError(RuntimeError):
    """Illegal transition or execution attempted while not RUNNING."""


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    timestamp: float
    actor: str
    action: str
    from_state: str
    to_state: str
    reason: str = ""

    def to_dict(self) -> Dict:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "actor": self.actor,
            "action": self.action,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "reason": self.reason,
        }


@dataclass
class TakeoverController:
    """Pause/takeover latch with audit trail and request gating."""

    def __init__(self, now_fn: Callable[[], float] = time.monotonic):
        self._now = now_fn
        self._lock = threading.RLock()
        self._state = STATE_RUNNING
        self._holder: Optional[str] = None  # human holding MANUAL, or pauser
        self._log: List[AuditEntry] = []
        self._seq = 0

    # -- introspection ---------------------------------------------------------
    @property
    def state(self) -> str:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._state == STATE_RUNNING

    @property
    def holder(self) -> Optional[str]:
        return self._holder

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "holder": self._holder,
                "is_running": self._state == STATE_RUNNING,
                "audit_count": len(self._log),
            }

    def audit_log(self) -> List[AuditEntry]:
        with self._lock:
            return list(self._log)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "holder": self._holder,
                "seq": self._seq,
                "log": [entry.to_dict() for entry in self._log],
            }

    def restore(self, data: Dict[str, Any]) -> None:
        """Restore a snapshot produced by :meth:`snapshot`."""
        with self._lock:
            self._state = str(data.get("state", STATE_RUNNING))
            if self._state not in (STATE_RUNNING, STATE_PAUSED, STATE_MANUAL):
                raise ValueError(f"unknown takeover state in snapshot: {self._state!r}")
            self._holder = data.get("holder")
            self._seq = int(data.get("seq", 0))
            self._log = [
                AuditEntry(
                    seq=int(e["seq"]), timestamp=float(e["timestamp"]), actor=str(e["actor"]),
                    action=str(e["action"]), from_state=str(e["from_state"]),
                    to_state=str(e["to_state"]), reason=str(e.get("reason", "")),
                )
                for e in data.get("log", [])
            ]

    # -- transitions -------------------------------------------------------------
    def _transition(self, actor: str, action: str, to_state: str, reason: str) -> AuditEntry:
        if not actor or not str(actor).strip():
            raise ValueError("actor is required for every takeover transition")
        entry = AuditEntry(
            seq=self._seq + 1,
            timestamp=float(self._now()),
            actor=str(actor),
            action=action,
            from_state=self._state,
            to_state=to_state,
            reason=reason or "",
        )
        self._seq += 1
        self._state = to_state
        self._holder = str(actor) if to_state != STATE_RUNNING else None
        self._log.append(entry)
        return entry

    def pause(self, actor: str, reason: str = "") -> AuditEntry:
        with self._lock:
            if self._state != STATE_RUNNING:
                raise TakeoverError(f"cannot pause from {self._state}")
            return self._transition(actor, "pause", STATE_PAUSED, reason)

    def takeover(self, actor: str, reason: str = "") -> AuditEntry:
        with self._lock:
            if self._state == STATE_MANUAL:
                raise TakeoverError(f"already under manual takeover by {self._holder!r}")
            return self._transition(actor, "takeover", STATE_MANUAL, reason)

    def resume(self, actor: str, reason: str = "") -> AuditEntry:
        with self._lock:
            if self._state == STATE_RUNNING:
                raise TakeoverError("cannot resume: already RUNNING")
            return self._transition(actor, "resume", STATE_RUNNING, reason)

    # -- execution gating ----------------------------------------------------------
    def assert_running(self) -> None:
        """Raise unless RUNNING - call between generation steps."""
        with self._lock:
            if self._state != STATE_RUNNING:
                raise TakeoverError(
                    f"execution blocked: state is {self._state} (holder={self._holder!r})"
                )

    def run_step(self, fn: Callable[[], Any]) -> Tuple[bool, Any]:
        """Run ``fn`` iff RUNNING. Returns (executed, result_or_None)."""
        with self._lock:
            if self._state != STATE_RUNNING:
                return (False, None)
        return (True, fn())


def handle(controller: TakeoverController, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
    """Framework-free API surface: (status_code, payload) for one request.

    Routes: POST /pause, POST /takeover, POST /resume, GET /status.
    """
    body = body or {}
    verb = str(method).upper()
    if path == "/status":
        if verb != "GET":
            return 405, {"error": "method not allowed", "allowed": ["GET"]}
        return 200, controller.status()
    routes = {
        "/pause": controller.pause,
        "/takeover": controller.takeover,
        "/resume": controller.resume,
    }
    if path not in routes:
        return 404, {"error": f"unknown route: {path}"}
    if verb != "POST":
        return 405, {"error": "method not allowed", "allowed": ["POST"]}
    actor = body.get("actor")
    if not actor or not str(actor).strip():
        return 400, {"error": "actor is required"}
    try:
        entry = routes[path](str(actor), str(body.get("reason", "")))
    except TakeoverError as exc:
        return 409, {"error": str(exc), "state": controller.state}
    return 200, {"entry": entry.to_dict(), "status": controller.status()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    clock = [1000.0]
    ctl = TakeoverController(now_fn=lambda: clock[0])
    check("starts RUNNING", ctl.state == STATE_RUNNING and ctl.is_running)
    ran = []
    executed, _ = ctl.run_step(lambda: ran.append(1))
    check("step executes while RUNNING", executed and ran == [1])

    ctl.pause("kelly", "review needed")
    check("pause halts execution", ctl.state == STATE_PAUSED)
    executed, _ = ctl.run_step(lambda: ran.append(2))
    check("step blocked while PAUSED", not executed and ran == [1])

    ctl.takeover("kelly")
    check("takeover from PAUSED enters MANUAL", ctl.state == STATE_MANUAL and ctl.holder == "kelly")

    code, payload = handle(ctl, "POST", "/resume", {"actor": "kelly"})
    check("API resume returns 200 + audit entry", code == 200 and payload["entry"]["action"] == "resume")
    check("resume returns to RUNNING", ctl.state == STATE_RUNNING)
    check("audit log records every transition", [e.action for e in ctl.audit_log()] == ["pause", "takeover", "resume"])

    code, _ = handle(ctl, "POST", "/bogus", {"actor": "x"})
    check("unknown route is 404", code == 404)
    code, _ = handle(ctl, "POST", "/pause", {})
    check("missing actor is 400", code == 400)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"APEX145_TAKEOVER_FAIL {failed}/{len(checks)}")
        return 1
    print(f"APEX145_TAKEOVER_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

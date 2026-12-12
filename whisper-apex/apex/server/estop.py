"""APEX-143: global emergency stop and one-way safety latch.

The emergency stop is the last line of defence for an autonomous agent.  Its
whole value comes from three properties, and this module implements exactly
those:

* **One-way.**  ``trip()`` latches the stop.  Nothing unlatches it implicitly:
  no timeout, no retry, no task completion, no process restart.  Only an
  explicit ``reset()`` carrying the operator's reset key clears it.
* **Fail-closed.**  The latch is global and blocks every guarded action while
  it is set.  Unreadable or corrupt persisted state is treated as *tripped*,
  never as clear, so a damaged file can never silently re-enable the agent.
* **Durable.**  When a path is given the latch state is written atomically and
  reloaded on construction, so a restart does not resurrect a stopped agent.

Operators interact through ``EmergencyStop`` directly from agent code and
through ``EstopAPI`` from a server: ``EstopAPI.handle(method, path, body)`` is
a transport-free request handler, so the same routes work behind any HTTP
framework without this module depending on one.

Scopes are recorded for audit only.  A stop is always global: scoping a stop
down would defeat the point of a stop.
"""
from __future__ import annotations

import hmac
import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable

from apex.contracts import ApexError, utc_now


class EstopError(ApexError):
    """Configuration or state error on the emergency stop."""

    def __init__(self, code: str, message: str, *, cause: str | None = None):
        super().__init__(code, message, recoverable=False, cause=cause)


class EstopLatched(EstopError):
    """Raised when a guarded action is attempted while the stop is engaged."""

    def __init__(self, message: str, *, action: str | None = None):
        super().__init__("ESTOP_LATCHED", message, cause=action)
        self.action = action or ""


def _fingerprint(key: str) -> str:
    return sha256(key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EstopEvent:
    """One immutable line of the emergency-stop audit trail."""

    seq: int
    kind: str  # trip | trip_repeat | reset | reset_denied | denied | corrupt_state
    at: str
    actor: str = ""
    reason: str = ""
    scope: str = "global"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "kind": self.kind, "at": self.at,
                "actor": self.actor, "reason": self.reason,
                "scope": self.scope, "detail": self.detail}


@dataclass(frozen=True)
class EstopState:
    """Snapshot of the latch as of one instant."""

    tripped: bool
    reason: str = ""
    actor: str = ""
    scope: str = "global"
    tripped_at: str = ""
    reset_at: str = ""
    trips: int = 0
    resets: int = 0
    seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"tripped": self.tripped, "reason": self.reason,
                "actor": self.actor, "scope": self.scope,
                "tripped_at": self.tripped_at, "reset_at": self.reset_at,
                "trips": self.trips, "resets": self.resets, "seq": self.seq}


class EmergencyStop:
    """Global one-way emergency stop latch.

    ``reset_key`` is mandatory: an emergency stop that anyone can clear is not
    an emergency stop.  Only the digest of the key is held in memory.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        reset_key: str,
        max_events: int = 200,
        on_trip: Callable[[EstopState], None] | None = None,
    ):
        if not isinstance(reset_key, str) or not reset_key.strip():
            raise EstopError("ESTOP_CONFIG", "reset_key is required to construct an emergency stop")
        if not isinstance(max_events, int) or max_events < 1:
            raise EstopError("ESTOP_CONFIG", "max_events must be a positive integer")

        self.path = Path(path) if path is not None else None
        self.max_events = max_events
        self._key_digest = _fingerprint(reset_key)
        self._lock = threading.RLock()
        self._tripped = False
        self._reason = ""
        self._actor = ""
        self._scope = "global"
        self._tripped_at = ""
        self._reset_at = ""
        self._trips = 0
        self._resets = 0
        self._seq = 0
        self._events: list[EstopEvent] = []
        self._subscribers: list[Callable[[EstopState], None]] = []
        self._stopped = threading.Event()
        if on_trip is not None:
            self._subscribers.append(on_trip)
        self._load()

    # -- state ------------------------------------------------------------------
    @property
    def tripped(self) -> bool:
        with self._lock:
            return self._tripped

    def state(self) -> EstopState:
        with self._lock:
            return EstopState(
                tripped=self._tripped, reason=self._reason, actor=self._actor,
                scope=self._scope, tripped_at=self._tripped_at,
                reset_at=self._reset_at, trips=self._trips,
                resets=self._resets, seq=self._seq)

    def events(self, *, limit: int | None = None) -> list[EstopEvent]:
        with self._lock:
            if limit is None:
                return list(self._events)
            return list(self._events[-limit:])

    # -- transitions --------------------------------------------------------------
    def trip(self, reason: str, *, actor: str = "", scope: str = "global") -> EstopState:
        """Engage the latch.  Idempotent: repeated trips never re-notify."""

        reason = (reason or "").strip()
        if not reason:
            raise EstopError("ESTOP_CONFIG", "trip() requires a reason")
        notify: list[Callable[[EstopState], None]] = []
        with self._lock:
            already = self._tripped
            self._record("trip_repeat" if already else "trip", actor=actor,
                         reason=reason, scope=scope)
            if already:
                return self.state()
            self._tripped = True
            self._reason = reason
            self._actor = actor
            self._scope = scope or "global"
            self._tripped_at = utc_now()
            self._trips += 1
            self._stopped.set()
            self._persist()
            notify = list(self._subscribers)
            snapshot = self.state()

        for callback in notify:
            self._notify(callback, snapshot)
        return snapshot

    def reset(self, *, actor: str, authorization: str) -> EstopState:
        """Clear the latch.  Requires the operator's reset key and a named actor."""

        actor = (actor or "").strip()
        if not actor:
            raise EstopError("ESTOP_CONFIG", "reset() requires the actor performing the reset")
        if not isinstance(authorization, str) or not authorization:
            with self._lock:
                self._record("reset_denied", actor=actor, detail="missing authorization")
            raise EstopError("ESTOP_RESET_DENIED", "reset requires an authorization key")

        if not hmac.compare_digest(_fingerprint(authorization), self._key_digest):
            with self._lock:
                self._record("reset_denied", actor=actor, detail="wrong authorization key")
            raise EstopError("ESTOP_RESET_DENIED", "reset authorization key rejected")

        with self._lock:
            if not self._tripped:
                return self.state()
            self._tripped = False
            self._reset_at = utc_now()
            self._resets += 1
            self._record("reset", actor=actor, reason=self._reason)
            self._stopped.clear()
            self._persist()
            return self.state()

    # -- enforcement -----------------------------------------------------------------
    def guard(self, action: str = "", *, actor: str = "") -> None:
        """Raise ``EstopLatched`` if the stop is engaged; otherwise return None."""

        with self._lock:
            if not self._tripped:
                return
            self._record("denied", actor=actor, reason=self._reason, detail=action)
            raise EstopLatched(
                f"emergency stop latched: {self._reason}", action=action)

    def ensure_clear(self, action: str = "", *, actor: str = "") -> EstopState:
        """Guard plus snapshot, so callers get the state they were allowed under."""

        with self._lock:
            self.guard(action, actor=actor)
            return self.state()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the stop is engaged (or *timeout* elapses)."""

        return self._stopped.wait(timeout)

    def subscribe(self, callback: Callable[[EstopState], None]) -> Callable[[], None]:
        """Register a trip callback; returns a function that unsubscribes it."""

        if not callable(callback):
            raise EstopError("ESTOP_CONFIG", "subscriber must be callable")
        with self._lock:
            self._subscribers.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return unsubscribe

    def _notify(self, callback: Callable[[EstopState], None], snapshot: EstopState) -> None:
        # A broken subscriber must never prevent the stop from being enforced.
        try:
            callback(snapshot)
        except Exception as exc:  # noqa: BLE001 - isolation is the requirement
            with self._lock:
                self._record("trip", actor="system", reason=self._reason,
                             detail=f"subscriber failed: {type(exc).__name__}: {exc}")

    # -- persistence --------------------------------------------------------------
    def _payload(self) -> dict[str, Any]:
        return {
            "version": 1,
            "tripped": self._tripped,
            "reason": self._reason,
            "actor": self._actor,
            "scope": self._scope,
            "tripped_at": self._tripped_at,
            "reset_at": self._reset_at,
            "trips": self._trips,
            "resets": self._resets,
            "seq": self._seq,
            "events": [event.to_dict() for event in self._events],
        }

    def _persist(self) -> None:
        if self.path is None:
            return
        target = self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=target.name + ".",
                                   suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self._payload(), handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        except OSError as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise EstopError("ESTOP_PERSIST",
                             f"could not persist emergency stop state to {target}",
                             cause=str(exc)) from exc

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("state file is not a JSON object")
        except (OSError, ValueError) as exc:
            # Fail closed: damaged state means we cannot prove the agent was clear.
            self._tripped = True
            self._reason = "persisted stop state unreadable; failing closed"
            self._actor = "system"
            self._tripped_at = utc_now()
            self._trips = 1
            self._stopped.set()
            self._record("corrupt_state", actor="system", reason=self._reason,
                         detail=str(exc))
            return

        self._tripped = bool(raw.get("tripped", True))
        self._reason = str(raw.get("reason") or "")
        self._actor = str(raw.get("actor") or "")
        self._scope = str(raw.get("scope") or "global")
        self._tripped_at = str(raw.get("tripped_at") or "")
        self._reset_at = str(raw.get("reset_at") or "")
        self._trips = int(raw.get("trips") or 0)
        self._resets = int(raw.get("resets") or 0)
        self._seq = int(raw.get("seq") or 0)
        for item in raw.get("events") or []:
            if isinstance(item, dict):
                self._events.append(EstopEvent(
                    seq=int(item.get("seq") or 0),
                    kind=str(item.get("kind") or ""),
                    at=str(item.get("at") or ""),
                    actor=str(item.get("actor") or ""),
                    reason=str(item.get("reason") or ""),
                    scope=str(item.get("scope") or "global"),
                    detail=str(item.get("detail") or "")))
        if self._tripped:
            self._stopped.set()

    # -- audit ----------------------------------------------------------------
    def _record(self, kind: str, *, actor: str = "", reason: str = "",
                scope: str = "global", detail: str = "") -> None:
        self._seq += 1
        self._events.append(EstopEvent(
            seq=self._seq, kind=kind, at=utc_now(), actor=actor,
            reason=reason, scope=scope, detail=detail))
        if len(self._events) > self.max_events:
            del self._events[: len(self._events) - self.max_events]


class EstopAPI:
    """Transport-free request handler for the emergency-stop routes.

    ``handle`` returns ``(status_code, payload)``.  Wire it into any HTTP
    framework, or call it directly from a control surface or a test.
    """

    def __init__(self, estop: EmergencyStop):
        self.estop = estop

    def handle(self, method: str, path: str, body: dict[str, Any] | None = None
               ) -> tuple[int, dict[str, Any]]:
        method = (method or "").upper()
        route = (path or "").split("?", 1)[0].rstrip("/") or "/"
        body = body if isinstance(body, dict) else {}

        if route in ("/estop", "/estop/status") and method == "GET":
            return 200, {"state": self.estop.state().to_dict()}

        if route in ("/estop/events",) and method == "GET":
            return 200, {"events": [e.to_dict() for e in self.estop.events()]}

        if route == "/estop/trip" and method == "POST":
            try:
                state = self.estop.trip(
                    str(body.get("reason") or ""),
                    actor=str(body.get("actor") or "operator"),
                    scope=str(body.get("scope") or "global"))
            except EstopError as exc:
                return 400, {"error": exc.code, "message": exc.message}
            return 200, {"state": state.to_dict()}

        if route == "/estop/reset" and method == "POST":
            try:
                state = self.estop.reset(
                    actor=str(body.get("actor") or ""),
                    authorization=str(body.get("authorization") or ""))
            except EstopError as exc:
                code = 403 if exc.code == "ESTOP_RESET_DENIED" else 400
                return code, {"error": exc.code, "message": exc.message}
            return 200, {"state": state.to_dict()}

        if route in ("/estop", "/estop/status", "/estop/trip", "/estop/reset", "/estop/events"):
            return 405, {"error": "ESTOP_METHOD", "message": f"{method} not allowed on {route}"}
        return 404, {"error": "ESTOP_NOT_FOUND", "message": f"no route {route}"}


def main() -> int:
    """Smoke the latch end to end without touching the filesystem."""

    estop = EmergencyStop(reset_key="demo-key")
    api = EstopAPI(estop)
    code, _ = api.handle("GET", "/estop")
    assert code == 200
    estop.guard("demo.noop")
    code, body = api.handle("POST", "/estop/trip", {"reason": "selftest", "actor": "selftest"})
    assert code == 200 and body["state"]["tripped"] is True
    try:
        estop.guard("demo.work")
    except EstopLatched:
        pass
    else:  # pragma: no cover - the latch must refuse work
        raise SystemExit("estop failed to block work")
    code, _ = api.handle("POST", "/estop/reset",
                         {"actor": "selftest", "authorization": "wrong"})
    assert code == 403
    code, body = api.handle("POST", "/estop/reset",
                            {"actor": "selftest", "authorization": "demo-key"})
    assert code == 200 and body["state"]["tripped"] is False
    estop.guard("demo.work")
    print("APEX_143_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

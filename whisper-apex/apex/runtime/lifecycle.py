"""APEX-001: core agent lifecycle state machine with SQLite persistence.

Implements the Day-0 ``AgentState`` contract (``apex/contracts.py``) as a
validated state machine persisted in SQLite: creating an agent lands it in
CREATED, every transition is checked against the legal-transition table,
applied atomically, and appended to a per-agent history log. Terminal
states (COMPLETED, CANCELLED) accept no exits. Illegal moves raise
``InvalidTransitionError`` (an ``ApexError``) and leave storage untouched.
Reopening the store on the same DB file restores agents and history
exactly — persistence is the source of truth, not memory.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from apex.contracts import AgentState, ApexError, utc_now

# Legal transitions: from-state -> allowed to-states.
TRANSITIONS: dict[AgentState, frozenset[AgentState]] = {
    AgentState.CREATED: frozenset({AgentState.READY, AgentState.CANCELLED}),
    AgentState.READY: frozenset({AgentState.PLANNING, AgentState.CANCELLED}),
    AgentState.PLANNING: frozenset({AgentState.EXECUTING, AgentState.PAUSED,
                                     AgentState.FAILED, AgentState.CANCELLED}),
    AgentState.EXECUTING: frozenset({AgentState.WAITING, AgentState.PAUSED,
                                      AgentState.COMPLETED, AgentState.FAILED,
                                      AgentState.CANCELLED}),
    AgentState.WAITING: frozenset({AgentState.EXECUTING, AgentState.PAUSED,
                                    AgentState.FAILED, AgentState.CANCELLED}),
    AgentState.PAUSED: frozenset({AgentState.READY, AgentState.PLANNING,
                                   AgentState.EXECUTING, AgentState.FAILED,
                                   AgentState.CANCELLED}),
    AgentState.FAILED: frozenset({AgentState.READY, AgentState.CANCELLED}),
    AgentState.COMPLETED: frozenset(),
    AgentState.CANCELLED: frozenset(),
}
TERMINAL = frozenset({AgentState.COMPLETED, AgentState.CANCELLED})


class InvalidTransitionError(ApexError):
    def __init__(self, from_state: AgentState, to_state: AgentState, agent_id: str = ""):
        super().__init__(
            code="INVALID_TRANSITION",
            message=f"agent {agent_id or '?'}: {from_state.value} -> {to_state.value} is not a legal transition",
            recoverable=True,
            cause=f"allowed: {sorted(s.value for s in TRANSITIONS[from_state])}",
        )
        self.from_state, self.to_state = from_state, to_state


class AgentNotFoundError(ApexError):
    def __init__(self, agent_id: str):
        super().__init__(code="AGENT_NOT_FOUND", message=f"no agent with id {agent_id!r}")
        self.agent_id = agent_id


@dataclass
class AgentRecord:
    agent_id: str
    name: str
    state: AgentState
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    version: int = 1


@dataclass(frozen=True)
class TransitionRecord:
    agent_id: str
    from_state: AgentState
    to_state: AgentState
    reason: str
    at: str


def is_legal(from_state: AgentState, to_state: AgentState) -> bool:
    return to_state in TRANSITIONS.get(AgentState(from_state), frozenset())


class AgentLifecycleStore:
    """SQLite-backed agent state machine (one file = one swarm runtime)."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        with self._lock:
            self._con.executescript(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    state TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL REFERENCES agents(agent_id),
                    from_state TEXT NOT NULL,
                    to_state TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_transitions_agent
                    ON transitions(agent_id, id);
                """)
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self) -> "AgentLifecycleStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- CRUD ------------------------------------------------------------------
    def create_agent(self, name: str, metadata: dict[str, Any] | None = None,
                     agent_id: str | None = None) -> AgentRecord:
        if not name or not str(name).strip():
            raise ValueError("agent name must be non-empty")
        now = utc_now()
        aid = agent_id or uuid.uuid4().hex
        with self._lock:
            self._con.execute(
                "INSERT INTO agents (agent_id, name, state, metadata_json, created_at, updated_at, version)"
                " VALUES (?, ?, ?, ?, ?, ?, 1)",
                (aid, str(name), AgentState.CREATED.value,
                 json.dumps(metadata or {}), now, now))
            self._con.execute(
                "INSERT INTO transitions (agent_id, from_state, to_state, reason, at)"
                " VALUES (?, ?, ?, ?, ?)",
                (aid, AgentState.CREATED.value, AgentState.CREATED.value, "created", now))
            self._con.commit()
        return self.get_agent(aid)

    def _row_to_record(self, row: sqlite3.Row) -> AgentRecord:
        return AgentRecord(
            agent_id=row["agent_id"], name=row["name"],
            state=AgentState(row["state"]),
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"], updated_at=row["updated_at"],
            version=int(row["version"]))

    def get_agent(self, agent_id: str) -> AgentRecord:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM agents WHERE agent_id = ?", (agent_id,)).fetchone()
        if row is None:
            raise AgentNotFoundError(agent_id)
        return self._row_to_record(row)

    def list_agents(self, state: AgentState | None = None) -> list[AgentRecord]:
        with self._lock:
            if state is None:
                rows = self._con.execute("SELECT * FROM agents ORDER BY created_at, agent_id").fetchall()
            else:
                rows = self._con.execute(
                    "SELECT * FROM agents WHERE state = ? ORDER BY created_at, agent_id",
                    (AgentState(state).value,)).fetchall()
        return [self._row_to_record(r) for r in rows]

    def history(self, agent_id: str) -> list[TransitionRecord]:
        self.get_agent(agent_id)  # raises for unknown agents
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM transitions WHERE agent_id = ? ORDER BY id",
                (agent_id,)).fetchall()
        return [TransitionRecord(r["agent_id"], AgentState(r["from_state"]),
                                 AgentState(r["to_state"]), r["reason"], r["at"])
                for r in rows]

    # -- transitions -------------------------------------------------------------
    def transition(self, agent_id: str, to_state: AgentState | str,
                   reason: str = "") -> AgentRecord:
        target = AgentState(to_state)
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM agents WHERE agent_id = ?", (agent_id,)).fetchone()
            if row is None:
                raise AgentNotFoundError(agent_id)
            current = AgentState(row["state"])
            if not is_legal(current, target):
                raise InvalidTransitionError(current, target, agent_id)
            now = utc_now()
            self._con.execute(
                "UPDATE agents SET state = ?, updated_at = ?, version = version + 1"
                " WHERE agent_id = ?", (target.value, now, agent_id))
            self._con.execute(
                "INSERT INTO transitions (agent_id, from_state, to_state, reason, at)"
                " VALUES (?, ?, ?, ?, ?)",
                (agent_id, current.value, target.value, str(reason), now))
            self._con.commit()
        return self.get_agent(agent_id)

    # Convenience verbs over the same validated machine.
    def mark_ready(self, agent_id: str, reason: str = "") -> AgentRecord:
        return self.transition(agent_id, AgentState.READY, reason or "ready")

    def start_planning(self, agent_id: str, reason: str = "") -> AgentRecord:
        return self.transition(agent_id, AgentState.PLANNING, reason or "planning")

    def start_execution(self, agent_id: str, reason: str = "") -> AgentRecord:
        return self.transition(agent_id, AgentState.EXECUTING, reason or "executing")

    def complete(self, agent_id: str, reason: str = "") -> AgentRecord:
        return self.transition(agent_id, AgentState.COMPLETED, reason or "completed")

    def fail(self, agent_id: str, reason: str = "") -> AgentRecord:
        return self.transition(agent_id, AgentState.FAILED, reason or "failed")

    def cancel(self, agent_id: str, reason: str = "") -> AgentRecord:
        return self.transition(agent_id, AgentState.CANCELLED, reason or "cancelled")

    def pause(self, agent_id: str, reason: str = "") -> AgentRecord:
        return self.transition(agent_id, AgentState.PAUSED, reason or "paused")

    def wait(self, agent_id: str, reason: str = "") -> AgentRecord:
        return self.transition(agent_id, AgentState.WAITING, reason or "waiting")

    def retry(self, agent_id: str, reason: str = "") -> AgentRecord:
        """FAILED -> READY (the only exit from FAILED besides CANCELLED)."""
        return self.transition(agent_id, AgentState.READY, reason or "retry")

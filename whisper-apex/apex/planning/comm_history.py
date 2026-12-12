"""APEX-090: persistent agent communication journal.

Persists every handoff, message, and decision of multi-agent tasks in
SQLite for full post-mortem replay. Events are append-only, ordered by an
autoincrement sequence (insertion order — never wall-clock ties), and
linked by optional causation ids so a replay can reconstruct both the
global timeline and any single decision's ancestry. ``replay`` summarizes
a task: participants, per-kind counts, handoff edges, decisions, and the
full ordered event list.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from apex.contracts import ChatMessage, utc_now

KINDS = ("handoff", "message", "decision", "tool_call", "error", "note")


@dataclass
class JournalEvent:
    seq: int
    task_id: str
    agent_id: str
    kind: str
    at: str
    recipient: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    causation_id: int | None = None


@dataclass
class TaskReplay:
    task_id: str
    events: list[JournalEvent]
    participants: list[str]
    decisions: list[JournalEvent]
    handoffs: list[JournalEvent]
    first_at: str | None
    last_at: str | None

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for e in self.events:
            counts[e.kind] = counts.get(e.kind, 0) + 1
        return {"task_id": self.task_id, "events": len(self.events),
                "participants": self.participants, "kind_counts": counts,
                "handoffs": [(h.agent_id, h.recipient) for h in self.handoffs],
                "decisions": [d.payload.get("decision", "") for d in self.decisions],
                "first_at": self.first_at, "last_at": self.last_at}


class CommunicationJournal:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        with self._lock:
            self._con.execute(
                "CREATE TABLE IF NOT EXISTS comm_events ("
                " seq INTEGER PRIMARY KEY AUTOINCREMENT,"
                " task_id TEXT NOT NULL, agent_id TEXT NOT NULL, kind TEXT NOT NULL,"
                " recipient TEXT, payload_json TEXT NOT NULL,"
                " causation_id INTEGER, at TEXT NOT NULL)")
            self._con.execute(
                "CREATE INDEX IF NOT EXISTS idx_comm_task ON comm_events(task_id, seq)")
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- recording ---------------------------------------------------------------
    def record(self, task_id: str, agent_id: str, kind: str, *,
               recipient: str | None = None, payload: dict[str, Any] | None = None,
               causation_id: int | None = None) -> JournalEvent:
        if kind not in KINDS:
            raise ValueError(f"unknown event kind {kind!r}; expected one of {KINDS}")
        if not task_id or not agent_id:
            raise ValueError("task_id and agent_id are required")
        payload = dict(payload or {})
        json.dumps(payload)  # fail fast on non-serializable payloads
        with self._lock:
            cur = self._con.execute(
                "INSERT INTO comm_events (task_id, agent_id, kind, recipient,"
                " payload_json, causation_id, at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (task_id, agent_id, kind, recipient, json.dumps(payload),
                 causation_id, utc_now()))
            self._con.commit()
            seq = cur.lastrowid
        return self._get(seq)

    def record_message(self, task_id: str, agent_id: str, message: ChatMessage,
                       recipient: str | None = None,
                       causation_id: int | None = None) -> JournalEvent:
        return self.record(task_id, agent_id, "message", recipient=recipient,
                           payload={"role": message.role, "content": message.content,
                                    "name": message.name,
                                    "tool_call_id": message.tool_call_id},
                           causation_id=causation_id)

    def record_handoff(self, task_id: str, from_agent: str, to_agent: str,
                       payload: dict[str, Any] | None = None,
                       causation_id: int | None = None) -> JournalEvent:
        return self.record(task_id, from_agent, "handoff", recipient=to_agent,
                           payload=payload or {}, causation_id=causation_id)

    def record_decision(self, task_id: str, agent_id: str, decision: str,
                        rationale: str = "", causation_id: int | None = None) -> JournalEvent:
        return self.record(task_id, agent_id, "decision",
                           payload={"decision": str(decision), "rationale": str(rationale)},
                           causation_id=causation_id)

    # -- replay / queries ------------------------------------------------------------
    def _get(self, seq: int) -> JournalEvent:
        row = self._con.execute("SELECT * FROM comm_events WHERE seq = ?", (seq,)).fetchone()
        return self._row(row)

    @staticmethod
    def _row(row: sqlite3.Row) -> JournalEvent:
        return JournalEvent(seq=int(row["seq"]), task_id=row["task_id"],
                            agent_id=row["agent_id"], kind=row["kind"],
                            at=row["at"], recipient=row["recipient"],
                            payload=json.loads(row["payload_json"]),
                            causation_id=row["causation_id"])

    def timeline(self, task_id: str) -> list[JournalEvent]:
        """Full ordered event timeline for one task (insertion order)."""
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM comm_events WHERE task_id = ? ORDER BY seq",
                (task_id,)).fetchall()
        return [self._row(r) for r in rows]

    def events_by_agent(self, task_id: str, agent_id: str) -> list[JournalEvent]:
        return [e for e in self.timeline(task_id) if e.agent_id == agent_id]

    def search(self, task_id: str, text: str) -> list[JournalEvent]:
        needle = str(text).lower()
        return [e for e in self.timeline(task_id)
                if needle in json.dumps(e.payload).lower()]

    def replay(self, task_id: str) -> TaskReplay:
        events = self.timeline(task_id)
        participants = sorted({e.agent_id for e in events}
                              | {e.recipient for e in events if e.recipient})
        return TaskReplay(
            task_id=task_id, events=events, participants=participants,
            decisions=[e for e in events if e.kind == "decision"],
            handoffs=[e for e in events if e.kind == "handoff"],
            first_at=events[0].at if events else None,
            last_at=events[-1].at if events else None)

    def ancestry(self, seq: int) -> list[JournalEvent]:
        """Causation chain for an event, oldest first (itself last)."""
        chain = []
        current = self._get(seq)
        seen = set()
        while current is not None and current.seq not in seen:
            seen.add(current.seq)
            chain.append(current)
            current = self._get(current.causation_id) if current.causation_id else None
        return list(reversed(chain))

    def export_json(self, task_id: str) -> str:
        events = self.timeline(task_id)
        return json.dumps([{"seq": e.seq, "task_id": e.task_id, "agent_id": e.agent_id,
                            "kind": e.kind, "recipient": e.recipient, "payload": e.payload,
                            "causation_id": e.causation_id, "at": e.at} for e in events], indent=2)

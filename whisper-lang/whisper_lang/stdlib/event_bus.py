"""Durable SQLite pub/sub across local scripts, with explicit high-water ACKs.

Poll does not acknowledge: delivery is at least once until ACK. Each logical
subscriber needs its own name; sharing a name is not a competing-worker lease.
Events are retained until the database is removed by its owner.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any


def _name(value: str):
    if not isinstance(value, str) or not value.strip() or len(value) > 256 or "\0" in value:
        raise ValueError("topic and subscriber names must be nonempty, at most 256 characters, without NUL")


@dataclass(frozen=True)
class Event:
    id: int
    topic: str
    payload: Any
    created_at: float


class EventBus:
    def __init__(self, path: str | Path, *, max_payload_bytes: int = 1024 * 1024):
        if type(max_payload_bytes) is not int or max_payload_bytes < 1:
            raise ValueError("max_payload_bytes must be a positive integer")
        self.max_payload_bytes = max_payload_bytes
        self._lock = threading.RLock()
        self._closed = False
        self._db = sqlite3.connect(str(path), timeout=10, check_same_thread=False)
        try:
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS whisper_events(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL, payload TEXT NOT NULL, created_at REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS whisper_events_topic ON whisper_events(topic,id);
                CREATE TABLE IF NOT EXISTS whisper_subscribers(
                    name TEXT NOT NULL, topic TEXT NOT NULL, cursor INTEGER NOT NULL,
                    PRIMARY KEY(name,topic));
            """)
        except sqlite3.Error:
            self._db.close()
            raise

    def _open(self):
        if self._closed:
            raise RuntimeError("event bus is closed")

    def publish(self, topic: str, payload: Any) -> int:
        _name(topic)
        encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False)
        if len(encoded.encode("utf-8")) > self.max_payload_bytes:
            raise ValueError("event payload exceeds byte limit")
        with self._lock, self._db:
            self._open()
            cursor = self._db.execute("INSERT INTO whisper_events(topic,payload,created_at) VALUES(?,?,?)",
                                      (topic, encoded, time.time()))
            return cursor.lastrowid

    def subscribe(self, name: str, topic: str, *, replay: bool = False) -> Subscription:
        _name(name)
        _name(topic)
        if type(replay) is not bool:
            raise ValueError("replay must be boolean")
        with self._lock, self._db:
            self._open()
            self._db.execute("BEGIN IMMEDIATE")
            initial = 0 if replay else self._db.execute("SELECT COALESCE(MAX(id),0) FROM whisper_events").fetchone()[0]
            self._db.execute("INSERT OR IGNORE INTO whisper_subscribers(name,topic,cursor) VALUES(?,?,?)",
                             (name, topic, initial))
        return Subscription(self, name, topic)

    def close(self):
        with self._lock:
            if not self._closed:
                self._db.close()
                self._closed = True

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_):
        self.close()


@dataclass(frozen=True)
class Subscription:
    bus: EventBus
    name: str
    topic: str

    def poll(self, *, limit: int = 100) -> tuple[Event, ...]:
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("poll limit must be 1..10000")
        bus = self.bus
        with bus._lock:
            bus._open()
            rows = bus._db.execute("""
                SELECT e.* FROM whisper_events e
                JOIN whisper_subscribers s ON s.topic=e.topic
                WHERE s.name=? AND s.topic=? AND e.id>s.cursor
                ORDER BY e.id LIMIT ?
            """, (self.name, self.topic, limit)).fetchall()
        return tuple(Event(row["id"], row["topic"], json.loads(row["payload"]), row["created_at"])
                     for row in rows)

    def ack(self, event_id: int):
        """Acknowledge this event and all earlier events on this subscription."""
        if type(event_id) is not int or not 0 < event_id < 2**63:
            raise ValueError("event_id must be a positive 64-bit integer")
        bus = self.bus
        with bus._lock, bus._db:
            bus._open()
            row = bus._db.execute("SELECT topic FROM whisper_events WHERE id=?", (event_id,)).fetchone()
            if row is None or row["topic"] != self.topic:
                raise ValueError("ACK must reference an existing event in this topic")
            result = bus._db.execute(
                "UPDATE whisper_subscribers SET cursor=MAX(cursor,?) WHERE name=? AND topic=?",
                (event_id, self.name, self.topic))
            if result.rowcount != 1:
                raise RuntimeError("subscription does not exist")


EXPORTS = {"EventBus": EventBus}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database")
    parser.add_argument("topic")
    parser.add_argument("--publish", help="JSON payload")
    parser.add_argument("--subscriber")
    args = parser.parse_args()
    if (args.publish is None) == (args.subscriber is None):
        parser.error("choose exactly one of --publish or --subscriber")
    with EventBus(args.database) as bus:
        if args.publish is not None:
            print(bus.publish(args.topic, json.loads(args.publish)))
        else:
            print(json.dumps([asdict(event) for event in bus.subscribe(args.subscriber, args.topic, replay=True).poll()]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

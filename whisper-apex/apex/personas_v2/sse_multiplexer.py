"""Per-persona streaming SSE multiplexer with speaker tags for Whisper APEX v2.0 Studio.

Multiple personas can stream tokens concurrently; every emitted Server-Sent
Event carries the speaker identity (``speaker_id`` / ``speaker_name``) and a
monotonically increasing event id, so a browser client can render each token
under the right persona bubble without any cross-talk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import threading
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional

TOKEN = "APEX2-018_OK"


class SSEMultiplexerError(ValueError):
    """Raised for invalid multiplexer operations."""


@dataclass
class SSEEvent:
    seq: int
    event: str
    data: Dict[str, Any]
    ts: float = field(default_factory=time.time)

    def to_sse(self) -> str:
        payload = dict(self.data)
        payload.setdefault("seq", self.seq)
        return (
            f"id: {self.seq}\n"
            f"event: {self.event}\n"
            f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "event": self.event,
            "data": dict(self.data),
            "ts": self.ts,
        }


class SSEMultiplexer:
    """Thread-safe per-persona SSE stream multiplexer with speaker tags."""

    def __init__(self, heartbeat_seconds: float = 15.0) -> None:
        if heartbeat_seconds <= 0:
            raise SSEMultiplexerError("heartbeat_seconds must be > 0")
        self.heartbeat_seconds = float(heartbeat_seconds)
        self._lock = threading.RLock()
        self._personas: Dict[str, str] = {}
        self._open: set[str] = set()
        self._seq = 0
        self._pending: List[SSEEvent] = []
        self._stats: Dict[str, Dict[str, int]] = {}
        self._last_activity = time.time()

    # ---- persona registration ------------------------------------------
    def add_persona(self, persona_id: str, display_name: Optional[str] = None) -> None:
        pid = str(persona_id or "").strip()
        if not pid:
            raise SSEMultiplexerError("persona_id must be non-empty")
        with self._lock:
            if pid in self._personas:
                raise SSEMultiplexerError(f"persona {pid!r} already registered")
            self._personas[pid] = str(display_name or pid)
            self._stats.setdefault(pid, {"chunks": 0, "chars": 0, "events": 0})

    def register_cast(self, personas: Iterable[Any]) -> None:
        """Register personas from dicts or objects with persona_id/display_name."""
        for p in personas:
            if isinstance(p, dict):
                pid = p.get("persona_id")
                name = p.get("display_name") or p.get("name") or pid
            else:
                pid = getattr(p, "persona_id", None)
                name = getattr(p, "display_name", None) or getattr(p, "name", None) or pid
            self.add_persona(pid, name)

    def remove_persona(self, persona_id: str) -> None:
        pid = str(persona_id or "").strip()
        with self._lock:
            if pid not in self._personas:
                raise SSEMultiplexerError(f"unknown persona {persona_id!r}")
            if pid in self._open:
                raise SSEMultiplexerError(f"cannot remove {pid!r} while still streaming")
            del self._personas[pid]

    def personas(self) -> List[Dict[str, str]]:
        with self._lock:
            return [
                {"persona_id": pid, "display_name": name,
                 "active": pid in self._open}
                for pid, name in self._personas.items()
            ]

    def _require(self, persona_id: str) -> str:
        pid = str(persona_id or "").strip()
        if not pid:
            raise SSEMultiplexerError("persona_id must be non-empty")
        if pid not in self._personas:
            raise SSEMultiplexerError(f"persona {persona_id!r} is not registered")
        return pid

    # ---- event creation ------------------------------------------------
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _make_event(self, event: str, persona_id: str, **fields: Any) -> SSEEvent:
        name = self._personas[persona_id]
        self._stats[persona_id]["events"] += 1
        return SSEEvent(
            seq=self._next_seq(),
            event=event,
            data={"speaker_id": persona_id, "speaker_name": name, **fields},
        )

    def _enqueue(self, ev: SSEEvent) -> SSEEvent:
        self._pending.append(ev)
        self._last_activity = time.time()
        return ev

    # ---- streaming lifecycle ------------------------------------------
    def begin(self, persona_id: str, message_id: Optional[str] = None) -> SSEEvent:
        pid = self._require(persona_id)
        with self._lock:
            if pid in self._open:
                raise SSEMultiplexerError(f"{pid!r} is already streaming")
            self._open.add(pid)
            ev = self._make_event(
                "speaker_start", pid, message_id=message_id or f"{pid}-{self._seq + 1}"
            )
            return self._enqueue(ev)

    def push(self, persona_id: str, text: str) -> SSEEvent:
        """Emit one delta chunk for a persona; begins the stream if needed."""
        pid = self._require(persona_id)
        if text is None:
            raise SSEMultiplexerError("text must not be None")
        with self._lock:
            events: List[SSEEvent] = []
            if pid not in self._open:
                self._open.add(pid)
                self._pending.append(
                    self._make_event("speaker_start", pid,
                                     message_id=f"{pid}-{self._seq + 1}")
                )
            chunk = str(text)
            ev = self._make_event("delta", pid, text=chunk)
            self._stats[pid]["chunks"] += 1
            self._stats[pid]["chars"] += len(chunk)
            return self._enqueue(ev)

    def push_many(self, persona_id: str, chunks: Iterable[str]) -> List[SSEEvent]:
        pid = self._require(persona_id)
        out: List[SSEEvent] = []
        for chunk in chunks:
            ev = self.push(pid, chunk)
            out.append(ev)
        return out

    def finish(
        self,
        persona_id: str,
        final_text: Optional[str] = None,
        error: Optional[str] = None,
    ) -> SSEEvent:
        pid = self._require(persona_id)
        with self._lock:
            if pid not in self._open:
                raise SSEMultiplexerError(f"{pid!r} is not currently streaming")
            if final_text:
                self._pending.append(self._make_event("delta", pid, text=str(final_text)))
                self._stats[pid]["chunks"] += 1
                self._stats[pid]["chars"] += len(str(final_text))
            self._open.discard(pid)
            if error:
                ev = self._make_event("speaker_error", pid, error=str(error))
            else:
                ev = self._make_event("speaker_end", pid, complete=True)
            return self._enqueue(ev)

    def cancel(self, persona_id: str, reason: str = "cancelled") -> SSEEvent:
        return self.finish(persona_id, error=reason)

    def heartbeat(self) -> SSEEvent:
        with self._lock:
            seq = self._next_seq()
            ev = SSEEvent(seq=seq, event="heartbeat", data={"seq": seq})
            self._last_activity = time.time()
            return self._enqueue(ev)

    # ---- draining & encoding ------------------------------------------
    def drain(self) -> List[SSEEvent]:
        with self._lock:
            events = list(self._pending)
            self._pending.clear()
            return events

    @staticmethod
    def encode_event(ev: SSEEvent) -> str:
        return ev.to_sse()

    @staticmethod
    def encode(events: Iterable[SSEEvent]) -> str:
        return "".join(ev.to_sse() for ev in events)

    def drain_sse(self) -> str:
        return self.encode(self.drain())

    def sse_headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }

    # ---- round-robin interleaving helper -------------------------------
    def interleave(
        self,
        streams: Dict[str, Iterable[str]],
        include_heartbeats_every: int = 0,
    ) -> Iterator[str]:
        """Multiplex several token iterables into one tagged SSE stream.

        Chunks are emitted round-robin across still-active personas so one
        long response never starves the others. Every SSE frame carries the
        persona's speaker tag.
        """
        if not streams:
            raise SSEMultiplexerError("streams must not be empty")
        with self._lock:
            for pid in streams:
                if pid not in self._personas:
                    raise SSEMultiplexerError(f"persona {pid!r} is not registered")
        iterators: Dict[str, Iterator[str]] = {
            pid: iter(chunks) for pid, chunks in streams.items()
        }
        active = list(streams.keys())
        for pid in active:
            with self._lock:
                if pid not in self._open:
                    self._open.add(pid)
                    self._pending.append(
                        self._make_event("speaker_start", pid,
                                         message_id=f"{pid}-{self._seq + 1}")
                    )
            for frame in self._yield_pending():
                yield frame

        emitted = 0
        errors: Dict[str, str] = {}
        while active:
            next_round: List[str] = []
            for pid in active:
                try:
                    chunk = next(iterators[pid])
                except StopIteration:
                    with self._lock:
                        self._open.discard(pid)
                        self._pending.append(
                            self._make_event("speaker_end", pid, complete=True)
                        )
                    for frame in self._yield_pending():
                        yield frame
                    continue
                except Exception as exc:  # stream raised mid-generation
                    errors[pid] = f"{type(exc).__name__}: {exc}"
                    with self._lock:
                        self._open.discard(pid)
                        self._pending.append(
                            self._make_event("speaker_error", pid, error=errors[pid])
                        )
                    for frame in self._yield_pending():
                        yield frame
                    continue
                self.push(pid, chunk)
                for frame in self._yield_pending():
                    yield frame
                emitted += 1
                next_round.append(pid)
                if include_heartbeats_every and emitted % include_heartbeats_every == 0:
                    self.heartbeat()
                    for frame in self._yield_pending():
                        yield frame
            active = next_round

        # Heartbeats contain no speaker tag; clear them from the queue as emitted.

    def _yield_pending(self) -> List[str]:
        return [ev.to_sse() for ev in self.drain()]

    # ---- stats & reset -------------------------------------------------
    def active_streams(self) -> List[str]:
        with self._lock:
            return sorted(self._open)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "seq": self._seq,
                "pending": len(self._pending),
                "active_streams": sorted(self._open),
                "personas": {
                    pid: dict(counters) for pid, counters in self._stats.items()
                },
            }

    def reset(self) -> None:
        with self._lock:
            if self._open:
                raise SSEMultiplexerError("cannot reset while streams are active")
            self._pending.clear()
            self._seq = 0
            for pid in self._stats:
                self._stats[pid] = {"chunks": 0, "chars": 0, "events": 0}


def parse_sse(text: str) -> List[Dict[str, Any]]:
    """Parse SSE text produced by :class:`SSEMultiplexer` back into event dicts."""
    events: List[Dict[str, Any]] = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        ev_name = None
        ev_id = None
        data_lines: List[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("id:"):
                ev_id = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if not data_lines:
            continue
        payload = json.loads("\n".join(data_lines))
        events.append({"event": ev_name, "id": ev_id, "data": payload})
    return events


def main() -> int:
    mux = SSEMultiplexer()
    mux.add_persona("ada", "Ada")
    mux.add_persona("rex", "Rex")
    mux.add_persona("tess", "Tess")

    # Push interleaved chunks from multiple speakers
    e1 = mux.begin("ada")
    assert e1.event == "speaker_start" and e1.data["speaker_name"] == "Ada"
    mux.push("ada", "Schema ")
    mux.push("rex", "Looks ")
    mux.push("ada", "first.")
    mux.push("tess", "Tests ")
    mux.finish("ada")
    mux.push("rex", "good.")
    mux.finish("rex")
    mux.finish("tess")

    text = mux.drain_sse()
    parsed = parse_sse(text)
    assert len(parsed) >= 10
    ids = [int(p["id"]) for p in parsed]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    # reconstruct each speaker's text without cross-talk
    by_speaker: Dict[str, str] = {}
    for p in parsed:
        if p["event"] == "delta":
            by_speaker[p["data"]["speaker_id"]] = by_speaker.get(
                p["data"]["speaker_id"], "") + p["data"]["text"]
    assert by_speaker == {"ada": "Schema first.", "rex": "Looks good.", "tess": "Tests "}
    assert mux.active_streams() == []
    assert "text/event-stream" in mux.sse_headers()["Content-Type"]

    # Round-robin interleave helper with a generator stream
    frames = list(mux.interleave({"ada": iter(["A1", "A2"]), "rex": iter(["B1"])}))
    joined = "".join(frames)
    assert "Ada" in joined and '"speaker_id": "rex"' in joined or '"speaker_id":"rex"' in joined or "Rex" in joined
    events = parse_sse(joined)
    deltas = [(p["data"]["speaker_id"], p["data"]["text"]) for p in events if p["event"] == "delta"]
    assert deltas == [("ada", "A1"), ("rex", "B1"), ("ada", "A2")]

    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

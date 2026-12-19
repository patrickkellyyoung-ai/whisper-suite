"""Live same-turn crosstalk context accumulator for Whisper APEX v2.0 Studio.

Accumulates intra-turn persona-to-persona messages so each speaker sees the
full crosstalk context before responding. Thread-safe, bounded history,
deterministic ordering.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence


class CrosstalkError(Exception):
    """Raised when crosstalk loop operations are used out of order or invalidly."""


@dataclass(frozen=True)
class CrosstalkMessage:
    """A single crosstalk utterance within a turn."""
    turn_id: str
    seq: int
    persona_id: str
    display_name: str
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnReport:
    """Report produced at end of a crosstalk turn."""
    turn_id: str
    speakers: List[str]
    mentions: Dict[str, int]
    event_id: str
    memory_writes: List[str]
    transcript_lines: List[str] = field(default_factory=list)

    def transcript(self) -> str:
        return "\n".join(self.transcript_lines)


class CrosstalkAccumulator:
    """Accumulates same-turn crosstalk context across personas.

    Each turn gets a turn_id. Within a turn, messages are appended in
    sequence order. The accumulator provides a snapshot of all prior
    crosstalk in the current turn for the next speaker.
    """

    def __init__(self, personas: Sequence[str]) -> None:
        if not personas:
            raise CrosstalkError("personas must not be empty")
        self._personas = set(personas)
        self._lock = threading.RLock()
        self._turn_open = False
        self._turn_id: Optional[str] = None
        self._messages: List[CrosstalkMessage] = []
        self._seq = 0
        self._initial_user_message: Optional[str] = None

    @property
    def turn_open(self) -> bool:
        with self._lock:
            return self._turn_open

    def begin_turn(self, user_message: str, turn_id: Optional[str] = None) -> None:
        """Begin a new crosstalk turn with an initial user message."""
        with self._lock:
            if self._turn_open:
                raise CrosstalkError("A turn is already open; call end_turn() first")
            self._turn_open = True
            self._turn_id = turn_id or uuid.uuid4().hex[:12]
            self._messages = []
            self._seq = 0
            self._initial_user_message = user_message

    def context_for(self, persona_id: str) -> str:
        """Get the crosstalk context visible to a given persona.

        Includes the initial user message plus all prior messages from
        *other* personas in this turn (not the persona's own messages).
        """
        with self._lock:
            if not self._turn_open:
                raise CrosstalkError("No open turn; call begin_turn() first")
            if persona_id not in self._personas:
                raise CrosstalkError(f"Unknown persona: {persona_id}")

            lines: List[str] = []
            if self._initial_user_message is not None:
                lines.append(f"User: {self._initial_user_message}")
            for m in self._messages:
                if m.persona_id != persona_id:
                    lines.append(f"{m.display_name}: {m.content}")
            return "\n".join(lines)

    def add(self, persona_id: str, content: str) -> CrosstalkMessage:
        """Append a crosstalk message from a persona to the current turn."""
        with self._lock:
            if not self._turn_open:
                raise CrosstalkError("No open turn; call begin_turn() first")
            if persona_id not in self._personas:
                raise CrosstalkError(f"Unknown persona: {persona_id}")
            if not content or not content.strip():
                raise CrosstalkError("Message content must not be empty")

            self._seq += 1
            msg = CrosstalkMessage(
                turn_id=str(self._turn_id),
                seq=self._seq,
                persona_id=persona_id,
                display_name=persona_id,
                content=content.strip(),
            )
            self._messages.append(msg)
            return msg

    def end_turn(self) -> TurnReport:
        """Close the current turn and return a report."""
        with self._lock:
            if not self._turn_open:
                raise CrosstalkError("No open turn to end")

            # Extract @mentions from all messages in this turn
            mentions: Dict[str, int] = {}
            for m in self._messages:
                for mentioned in re.findall(r"@(\w+)", m.content):
                    if mentioned in self._personas:
                        mentions[mentioned] = mentions.get(mentioned, 0) + 1

            speakers = [m.persona_id for m in self._messages]
            transcript_lines: List[str] = []
            if self._initial_user_message is not None:
                transcript_lines.append(f"User: {self._initial_user_message}")
            for m in self._messages:
                transcript_lines.append(f"{m.display_name}: {m.content}")

            report = TurnReport(
                turn_id=str(self._turn_id),
                speakers=speakers,
                mentions=mentions,
                event_id=uuid.uuid4().hex[:12],
                memory_writes=list(speakers),
                transcript_lines=transcript_lines,
            )

            self._turn_open = False
            self._turn_id = None
            self._messages = []
            self._seq = 0
            self._initial_user_message = None
            return report


class CrosstalkLoop:
    """Orchestrates a full crosstalk turn: select speakers, accumulate context,
    call responders, publish events, and write isolated memory."""

    def __init__(
        self,
        personas: Sequence[Any],
        responder: Optional[Callable[[str, str], str]] = None,
        bus: Optional[Any] = None,
        memory: Optional[Any] = None,
        max_speakers: int = 1,
    ) -> None:
        if not personas:
            raise CrosstalkError("personas must not be empty")
        self._personas = list(personas)
        self._responder = responder
        self._bus = bus
        self._memory = memory
        self._max_speakers = max(1, int(max_speakers))
        self._lock = threading.RLock()
        self._accumulator = CrosstalkAccumulator(
            [p.persona_id if hasattr(p, "persona_id") else str(p) for p in self._personas]
        )
        self._recent_speakers: List[str] = []

    @property
    def accumulator(self) -> CrosstalkAccumulator:
        return self._accumulator

    def recent_speakers(self) -> List[str]:
        with self._lock:
            return list(self._recent_speakers)

    def run_turn(
        self,
        user_message: str,
        turn_id: Optional[str] = None,
        speaker_ids: Optional[Sequence[str]] = None,
    ) -> TurnReport:
        """Run a complete crosstalk turn.

        1. begin_turn with the user message
        2. Select speakers (from speaker_ids if given, else by topic/freshness)
        3. For each speaker: build context, call responder, add message
        4. Publish event to bus if provided
        5. Write isolated memory if provided
        6. end_turn and return report
        """
        with self._lock:
            self._accumulator.begin_turn(user_message, turn_id)

            try:
                # Determine speakers
                if speaker_ids is not None:
                    speakers = list(speaker_ids)
                else:
                    speakers = self._select_speakers(user_message)

                seen_contexts: Dict[str, str] = {}
                for speaker in speakers[: self._max_speakers]:
                    context = self._accumulator.context_for(speaker)
                    seen_contexts[speaker] = context

                    if self._responder is not None:
                        reply = self._responder(speaker, context)
                    else:
                        reply = f"{speaker} acknowledges."

                    self._accumulator.add(speaker, reply)

                # Publish event
                event_id = None
                if self._bus is not None:
                    event = self._bus.publish(
                        topic="crosstalk.turn_complete",
                        sender="crosstalk_loop",
                        payload={
                            "turn_id": str(self._accumulator._turn_id),
                            "speakers": speakers,
                            "contexts": seen_contexts,
                        },
                    )
                    event_id = event.id

                # Write isolated memory (only for speakers who actually spoke)
                memory_writes: List[str] = []
                if self._memory is not None:
                    for speaker in speakers[: self._max_speakers]:
                        ctx = seen_contexts.get(speaker, "")
                        self._memory.add_memory(
                            persona_id=speaker,
                            content=f"turn {self._accumulator._turn_id}: {ctx}",
                            importance=0.5,
                        )
                        memory_writes.append(speaker)

                report = self._accumulator.end_turn()
                report.event_id = event_id or report.event_id
                report.memory_writes = memory_writes
                self._recent_speakers = speakers[: self._max_speakers]
                return report
            except Exception:
                # Ensure no half-open turn is left behind
                if self._accumulator.turn_open:
                    try:
                        self._accumulator.end_turn()
                    except CrosstalkError:
                        pass
                raise

    def _select_speakers(self, message: str) -> List[str]:
        """Simple topic-based speaker selection."""
        msg_tokens = set(re.findall(r"[a-z0-9_]+", message.lower()))
        scored = []
        for p in self._personas:
            pid = p.persona_id if hasattr(p, "persona_id") else str(p)
            topics = getattr(p, "topics", ()) or ()
            topic_tokens = {t.lower() for t in topics}
            overlap = len(msg_tokens & topic_tokens)
            # Freshness: prefer non-recent speakers
            freshness = 0.0
            if pid not in self._recent_speakers:
                freshness = 1.0
            score = float(overlap) * 2.0 + freshness * 1.5
            scored.append((score, pid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [pid for _, pid in scored]


def main() -> int:
    # 1. Basic turn lifecycle
    acc = CrosstalkAccumulator(["arch", "sec", "ux"])
    acc.begin_turn("how do we secure the database?", turn_id="t1")
    assert acc.context_for("arch") == "User: how do we secure the database?"
    acc.add("arch", "Postgres with row-level security @sec")
    ctx = acc.context_for("sec")
    assert "arch: Postgres with row-level security @sec" in ctx
    assert ctx.startswith("User: how do we secure the database?")
    report = acc.end_turn()
    assert report.mentions == {"sec": 1}
    assert report.speakers == ["arch"]
    assert "arch: Postgres" in report.transcript()
    assert not acc.turn_open

    # 2. Validation
    acc2 = CrosstalkAccumulator(["arch", "sec"])
    for bad_call in (
        lambda: acc2.add("arch", "early"),
        lambda: acc2.end_turn(),
        lambda: acc2.context_for("arch"),
    ):
        try:
            bad_call()
            raise AssertionError("expected CrosstalkError")
        except CrosstalkError:
            pass
    acc2.begin_turn("hello")
    for bad_call in (
        lambda: acc2.begin_turn("again"),
        lambda: acc2.add("ghost", "boo"),
        lambda: acc2.add("arch", "  "),
        lambda: acc2.context_for("ghost"),
    ):
        try:
            bad_call()
            raise AssertionError("expected CrosstalkError")
        except CrosstalkError:
            pass
    acc2.end_turn()
    try:
        CrosstalkAccumulator([])
        raise AssertionError("expected CrosstalkError")
    except CrosstalkError:
        pass

    # 3. Loop with responder + bus + memory
    from apex.personas_v2.event_bus import GossipEventBus
    from apex.personas_v2.memory_store import PersonaMemoryStore
    import tempfile

    bus = GossipEventBus()
    seen: List[Any] = []
    bus.subscribe("observer", "crosstalk.*", lambda e: seen.append(e))

    def responder(speaker: str, context: str) -> str:
        if speaker == "arch":
            return "Schema first; @sec please check the auth path."
        return f"{speaker} checks the context and concurs."

    loop = CrosstalkLoop(
        [
            type("P", (), {"persona_id": "arch", "topics": ("architecture", "database")})(),
            type("P", (), {"persona_id": "sec", "topics": ("security", "auth")})(),
            type("P", (), {"persona_id": "ux", "topics": ("design", "layout")})(),
        ],
        responder=responder,
        bus=bus,
        max_speakers=3,
    )
    report = loop.run_turn("review the database schema and security", turn_id="turn-9")
    assert report.speakers[0] == "arch"
    assert "sec" in report.speakers
    assert report.event_id is not None and len(seen) == 1
    assert seen[0].payload["turn_id"] == "turn-9"
    assert seen[0].payload["speakers"] == report.speakers
    assert loop.recent_speakers() == report.speakers

    # 4. Memory isolation
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        from pathlib import Path
        store = PersonaMemoryStore(Path(tmp) / "mem.db")
        loop2 = CrosstalkLoop(
            [
                type("P", (), {"persona_id": "arch", "topics": ("architecture",)})(),
                type("P", (), {"persona_id": "sec", "topics": ("security",)})(),
            ],
            responder=lambda s, c: f"{s} heard {c.count(chr(10))} lines; agreed.",
            memory=store,
        )
        report2 = loop2.run_turn("design the layout", turn_id="t-mem")
        assert report2.memory_writes == report2.speakers
        for speaker in report2.speakers:
            mems = store.query_memories(speaker, search="t-mem")
            assert len(mems) == 1

    # 5. Responder failure closes turn
    calls = {"n": 0}

    def flaky(speaker: str, context: str) -> str:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("responder blew up")
        return "fine"

    loop3 = CrosstalkLoop(
        [
            type("P", (), {"persona_id": "arch", "topics": ()})(),
            type("P", (), {"persona_id": "sec", "topics": ()})(),
        ],
        responder=flaky,
    )
    try:
        loop3.run_turn("hello all", speaker_ids=["arch", "sec"])
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert not loop3.accumulator.turn_open  # no half-open turn left behind

    print("APEX2-004_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
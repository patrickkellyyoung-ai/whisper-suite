"""Rotating Roundtable & Entire-Cast orchestrator modes for Whisper APEX v2.0 Studio.

Provides two group conversation modes on top of a cast of personas:

* ``roundtable``   - one speaker per user turn, rotating fairly through the cast
* ``entire_cast``  - every persona answers in the same turn, each seeing the
                     replies already produced earlier in that turn

The orchestrator is transport-agnostic: it takes a ``responder(persona_id, context)``
callable, so it can be driven by local models, cloud models, or a test double.
State changes for a turn are committed atomically - if a responder raises, the
rotation pointer, transcript and counters stay exactly as they were before the turn.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence


class RoundtableError(Exception):
    """Raised for invalid orchestrator configuration or turn usage."""


class RoundtableMode(str, Enum):
    ROUNDTABLE = "roundtable"
    ENTIRE_CAST = "entire_cast"


@dataclass(frozen=True)
class CastMember:
    """Normalised view of a persona participating in the roundtable."""

    persona_id: str
    display_name: str
    topics: tuple[str, ...] = ()


@dataclass(frozen=True)
class Utterance:
    """One persona reply inside a turn."""

    turn_index: int
    persona_id: str
    display_name: str
    content: str
    context: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class TurnRecord:
    """Result of a single user turn."""

    turn_index: int
    mode: str
    user_message: str
    utterances: List[Utterance]

    @property
    def speakers(self) -> List[str]:
        return [u.persona_id for u in self.utterances]

    def transcript(self) -> str:
        lines = [f"User: {self.user_message}"]
        for u in self.utterances:
            lines.append(f"{u.display_name}: {u.content}")
        return "\n".join(lines)


@dataclass
class RoundtableStats:
    turns: int = 0
    replies: int = 0
    per_persona: Dict[str, int] = field(default_factory=dict)
    failures: int = 0


def _normalise_member(persona: Any) -> CastMember:
    if isinstance(persona, CastMember):
        return persona
    if isinstance(persona, str):
        pid = persona.strip()
        if not pid:
            raise RoundtableError("persona_id must not be empty")
        return CastMember(persona_id=pid, display_name=pid)
    pid = getattr(persona, "persona_id", None)
    if not pid:
        raise RoundtableError("persona must expose a non-empty persona_id")
    display = getattr(persona, "display_name", None) or str(pid)
    topics = getattr(persona, "topics", ()) or ()
    return CastMember(persona_id=str(pid), display_name=str(display), topics=tuple(str(t) for t in topics))


class RoundtableOrchestrator:
    """Runs multi-persona turns in rotating-roundtable or entire-cast mode."""

    def __init__(
        self,
        personas: Sequence[Any],
        mode: str | RoundtableMode = RoundtableMode.ROUNDTABLE,
        responder: Optional[Callable[[str, str], str]] = None,
        max_history: int = 200,
    ) -> None:
        members = self._dedupe(personas)
        if not members:
            raise RoundtableError("roundtable requires at least one persona")
        if max_history < 1:
            raise RoundtableError("max_history must be >= 1")
        self._members: List[CastMember] = members
        self._mode = self._coerce_mode(mode)
        self._responder = responder
        self._lock = threading.RLock()
        self._pointer = 0
        self._turn_index = 0
        self._history: Deque[TurnRecord] = deque(maxlen=max_history)
        self._stats = RoundtableStats(per_persona={m.persona_id: 0 for m in members})
        self._last_transcript = ""

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _coerce_mode(mode: str | RoundtableMode) -> RoundtableMode:
        try:
            return RoundtableMode(mode)
        except ValueError as exc:
            raise RoundtableError(f"unknown mode: {mode!r}") from exc

    @staticmethod
    def _dedupe(personas: Sequence[Any]) -> List[CastMember]:
        members: List[CastMember] = []
        seen: set[str] = set()
        for raw in personas:
            member = _normalise_member(raw)
            if member.persona_id in seen:
                raise RoundtableError(f"duplicate persona_id: {member.persona_id}")
            seen.add(member.persona_id)
            members.append(member)
        return members

    def _index_of(self, persona_id: str) -> int:
        for idx, member in enumerate(self._members):
            if member.persona_id == persona_id:
                return idx
        raise RoundtableError(f"unknown persona: {persona_id}")

    # ------------------------------------------------------------- configuration
    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode.value

    def set_mode(self, mode: str | RoundtableMode) -> None:
        with self._lock:
            self._mode = self._coerce_mode(mode)

    @property
    def cast(self) -> List[CastMember]:
        with self._lock:
            return list(self._members)

    @property
    def responder(self) -> Optional[Callable[[str, str], str]]:
        return self._responder

    def set_responder(self, responder: Callable[[str, str], str]) -> None:
        if not callable(responder):
            raise RoundtableError("responder must be callable")
        self._responder = responder

    def add_persona(self, persona: Any, *, speak_next: bool = True) -> CastMember:
        """Add a persona mid-session; optionally make them the next roundtable speaker."""
        member = _normalise_member(persona)
        with self._lock:
            if any(m.persona_id == member.persona_id for m in self._members):
                raise RoundtableError(f"duplicate persona_id: {member.persona_id}")
            self._members.append(member)
            self._stats.per_persona.setdefault(member.persona_id, 0)
            if speak_next:
                self._pointer = len(self._members) - 1
            return member

    def remove_persona(self, persona_id: str) -> CastMember:
        """Remove a persona while keeping rotation order stable."""
        with self._lock:
            idx = self._index_of(persona_id)
            if len(self._members) == 1:
                raise RoundtableError("cannot remove the last persona")
            member = self._members.pop(idx)
            if idx < self._pointer:
                self._pointer -= 1
            elif self._pointer >= len(self._members):
                self._pointer = 0
            return member

    def reset_rotation(self) -> None:
        with self._lock:
            self._pointer = 0

    # ---------------------------------------------------------------- inspection
    def preview_speakers(self) -> List[str]:
        """Return the persona ids that would speak on the next turn."""
        with self._lock:
            if self._mode is RoundtableMode.ROUNDTABLE:
                return [self._members[self._pointer].persona_id]
            n = len(self._members)
            return [self._members[(self._pointer + i) % n].persona_id for i in range(n)]

    @property
    def stats(self) -> RoundtableStats:
        with self._lock:
            return RoundtableStats(
                turns=self._stats.turns,
                replies=self._stats.replies,
                per_persona=dict(self._stats.per_persona),
                failures=self._stats.failures,
            )

    @property
    def history(self) -> List[TurnRecord]:
        with self._lock:
            return list(self._history)

    @property
    def last_transcript(self) -> str:
        with self._lock:
            return self._last_transcript

    # ---------------------------------------------------------------- run a turn
    def run_turn(
        self,
        user_message: str,
        responder: Optional[Callable[[str, str], str]] = None,
    ) -> TurnRecord:
        """Execute a full turn; state is only committed if every reply succeeds."""
        if not isinstance(user_message, str) or not user_message.strip():
            raise RoundtableError("user_message must be a non-empty string")
        fn = responder if responder is not None else self._responder
        if fn is None or not callable(fn):
            raise RoundtableError("no responder configured")
        user_message = user_message.strip()

        with self._lock:
            payloads: List[Any] = [m.persona_id for m in self._members]

        # Work on locals first so a responder failure cannot corrupt state.
        n = len(payloads)
        start = self._pointer
        if self._mode is RoundtableMode.ROUNDTABLE:
            order = [self._members[start]]
        else:
            order = [self._members[(start + i) % n] for i in range(n)]

        prior_turn = self._last_transcript
        prior_lines: List[str] = []
        if prior_turn:
            prior_lines.append(prior_turn)

        utterances: List[Utterance] = []
        turn_index = self._turn_index + 1
        try:
            for member in order:
                context_parts: List[str] = [f"User: {user_message}"]
                if prior_lines:
                    context_parts.append("Previous turn:\n" + prior_lines[0])
                for prev in utterances:
                    context_parts.append(f"{prev.display_name}: {prev.content}")
                context = "\n".join(context_parts)
                reply = fn(member.persona_id, context)
                if not isinstance(reply, str) or not reply.strip():
                    raise RoundtableError(f"responder returned empty reply for {member.persona_id}")
                utterances.append(
                    Utterance(
                        turn_index=turn_index,
                        persona_id=member.persona_id,
                        display_name=member.display_name,
                        content=reply.strip(),
                        context=context,
                    )
                )
        except Exception:
            with self._lock:
                self._stats.failures += 1
            raise

        record = TurnRecord(
            turn_index=turn_index,
            mode=self._mode.value,
            user_message=user_message,
            utterances=utterances,
        )

        # Commit atomically under the lock.
        with self._lock:
            self._turn_index = turn_index
            self._history.append(record)
            self._last_transcript = record.transcript()
            self._stats.turns += 1
            self._stats.replies += len(utterances)
            for u in utterances:
                self._stats.per_persona[u.persona_id] = self._stats.per_persona.get(u.persona_id, 0) + 1
            self._pointer = (start + len(order)) % len(self._members)
        return record


def main() -> int:
    cast = ["arch", "sec", "ux"]
    replies: List[str] = []

    def responder(speaker: str, context: str) -> str:
        replies.append(context)
        if speaker == "arch":
            return "Architecture first; @sec please review auth."
        return f"{speaker} reviewed {context.count(chr(10)) + 1} lines."

    # 1. Rotating roundtable: exactly one speaker per turn, fair rotation.
    rt = RoundtableOrchestrator(cast, mode="roundtable", responder=responder)
    assert rt.preview_speakers() == ["arch"]
    r1 = rt.run_turn("Design the auth service")
    assert r1.speakers == ["arch"] and r1.turn_index == 1
    assert rt.preview_speakers() == ["sec"]
    r2 = rt.run_turn("Now the UI")
    assert r2.speakers == ["sec"] and r2.turn_index == 2
    r3 = rt.run_turn("Any risks?")
    assert r3.speakers == ["ux"]
    assert rt.preview_speakers() == ["arch"], "rotation must wrap to the start"
    assert "User: Design the auth service" in replies[0]
    assert "arch: Architecture first" in replies[1], "later turns see previous transcript"

    # 2. Entire-cast: everyone speaks in order, each sees earlier same-turn replies.
    ec = RoundtableOrchestrator(cast, mode=RoundtableMode.ENTIRE_CAST, responder=responder)
    assert ec.preview_speakers() == ["arch", "sec", "ux"]
    full = ec.run_turn("Security review of the payment flow")
    assert full.speakers == ["arch", "sec", "ux"]
    assert full.mode == "entire_cast"
    assert "arch: Architecture first" in full.utterances[1].context
    assert "sec reviewed" in full.utterances[2].context
    assert full.transcript().startswith("User: Security review of the payment flow")
    assert ec.stats.turns == 1 and ec.stats.replies == 3
    assert ec.stats.per_persona == {"arch": 1, "sec": 1, "ux": 1}

    # 3. Rotation offset continues into entire-cast turns and wraps fairly.
    ec.set_mode("roundtable")
    assert ec.preview_speakers() == ["arch"]
    ec.run_turn("next")
    assert ec.preview_speakers() == ["sec"]
    ec.set_mode("entire_cast")
    assert ec.preview_speakers() == ["sec", "ux", "arch"]
    e2 = ec.run_turn("round two")
    assert e2.speakers == ["sec", "ux", "arch"]
    assert ec.preview_speakers() == ["sec", "ux", "arch"], "3 speakers advance pointer by 3 mod 3"

    # 4. Mid-session cast changes preserve rotation.
    dyn = RoundtableOrchestrator(["a", "b", "c"], responder=lambda s, c: f"{s} ok")
    dyn.run_turn("one")  # a speaks, pointer -> b
    dyn.remove_persona("a")
    assert dyn.preview_speakers() == ["b"]
    dyn.add_persona("d")
    assert dyn.preview_speakers() == ["d"], "speak_next puts newcomer up now"
    assert dyn.run_turn("two").speakers == ["d"]
    assert dyn.preview_speakers() == ["b"]

    # 5. Failure is atomic: pointer and stats.turns unchanged, failures counted.
    ft = RoundtableOrchestrator(["a", "b"], mode="entire_cast")

    def boom(speaker: str, context: str) -> str:
        if speaker == "b":
            raise RuntimeError("model down")
        return "ok"

    prior = ft.preview_speakers()
    try:
        ft.run_turn("hello", responder=boom)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert ft.preview_speakers() == prior
    assert ft.stats.turns == 0 and ft.stats.replies == 0 and ft.stats.failures == 1
    assert ft.history == []

    # 6. Validation errors.
    for bad in (
        lambda: RoundtableOrchestrator([]),
        lambda: RoundtableOrchestrator(["a", "a"]),
        lambda: RoundtableOrchestrator(["a"], mode="bogus"),
        lambda: RoundtableOrchestrator(["a"], max_history=0),
    ):
        try:
            bad()
            raise AssertionError("expected RoundtableError")
        except RoundtableError:
            pass
    solo = RoundtableOrchestrator(["a"], responder=lambda s, c: "hi")
    try:
        solo.run_turn("   ")
        raise AssertionError("expected RoundtableError")
    except RoundtableError:
        pass
    try:
        solo.remove_persona("a")
        raise AssertionError("expected RoundtableError")
    except RoundtableError:
        pass
    assert solo.run_turn("hi").speakers == ["a"]

    print("APEX2_006_OK: roundtable rotation and entire-cast orchestration verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

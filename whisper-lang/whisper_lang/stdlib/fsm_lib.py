"""Declarative, thread-safe finite state machines with bounded transition history."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import threading
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = ["StateMachine", "Transition", "FSMError", "create"]


class FSMError(ValueError):
    def __init__(self, code: str, message: str, *, state: str | None = None,
                 event: str | None = None):
        self.code, self.state, self.event = code, state, event
        super().__init__(message)


def _name(value: str, kind: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise FSMError("INVALID_INPUT", f"{kind} must be a nonblank string")


@dataclass(frozen=True)
class Transition:
    index: int
    previous: str
    event: str
    current: str

    def as_dict(self) -> dict:
        return {"index": self.index, "previous": self.previous,
                "event": self.event, "current": self.current}


class StateMachine:
    """Declare every state, including terminal states, in the transition mapping.

    transitions[state][event] is the next state. Final states have no outgoing
    events. Dispatch changes state atomically and returns immutable transition
    data; callers execute their own side effects, not hidden action callbacks.
    Self-transitions count as steps. History retains only the most recent
    max_history transitions, while steps remains the total dispatch count.
    """

    def __init__(self, initial: str, transitions: Mapping[str, Mapping[str, str]],
                 *, finals: Iterable[str] = (), max_history: int = 1024):
        _name(initial, "initial state")
        if type(max_history) is not int or max_history < 1:
            raise FSMError("INVALID_INPUT", "max_history must be a positive integer")
        if not isinstance(transitions, Mapping) or not transitions:
            raise FSMError("INVALID_CONFIG", "transitions must be a nonempty state mapping")
        tables: dict[str, dict[str, str]] = {}
        for state, events in transitions.items():
            _name(state, "state")
            if not isinstance(events, Mapping):
                raise FSMError("INVALID_CONFIG", "each state must map events to targets")
            table = {}
            for event, target in events.items():
                _name(event, "event")
                _name(target, "target state")
                table[event] = target
            tables[state] = table
        if initial not in tables:
            raise FSMError("INVALID_CONFIG", "initial state is not declared")
        for events in tables.values():
            if any(target not in tables for target in events.values()):
                raise FSMError("INVALID_CONFIG", "every target state must be declared")
        if isinstance(finals, (str, bytes)):
            raise FSMError("INVALID_CONFIG", "finals must be an iterable of state names")
        final_states = set()
        for state in finals:
            _name(state, "final state")
            if state not in tables or tables[state]:
                raise FSMError("INVALID_CONFIG", "final states must be declared without outgoing events")
            final_states.add(state)
        self._initial, self._state = initial, initial
        self._tables, self._finals = tables, frozenset(final_states)
        self._steps = 0
        self._history: deque[Transition] = deque(maxlen=max_history)
        self._lock = threading.RLock()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def steps(self) -> int:
        with self._lock:
            return self._steps

    @property
    def is_final(self) -> bool:
        with self._lock:
            return self._state in self._finals

    def allowed_events(self) -> list[str]:
        with self._lock:
            return sorted(self._tables[self._state])

    def can(self, event: str) -> bool:
        _name(event, "event")
        with self._lock:
            return event in self._tables[self._state]

    def dispatch(self, event: str) -> Transition:
        _name(event, "event")
        with self._lock:
            previous = self._state
            if previous in self._finals:
                raise FSMError("FINAL_STATE", "cannot dispatch from a final state",
                               state=previous, event=event)
            events = self._tables[previous]
            if event not in events:
                raise FSMError("INVALID_TRANSITION", "event is not allowed in the current state",
                               state=previous, event=event)
            transition = Transition(self._steps + 1, previous, event, events[event])
            self._state = transition.current
            self._steps = transition.index
            self._history.append(transition)
            return transition

    send = dispatch

    def history(self) -> list[Transition]:
        with self._lock:
            return list(self._history)

    def snapshot(self) -> dict:
        with self._lock:
            return {"state": self._state, "steps": self._steps,
                    "is_final": self._state in self._finals,
                    "allowed_events": sorted(self._tables[self._state]),
                    "history": [transition.as_dict() for transition in self._history]}

    def configuration(self) -> dict:
        with self._lock:
            return {"initial": self._initial,
                    "transitions": {state: dict(events) for state, events in self._tables.items()},
                    "finals": sorted(self._finals), "max_history": self._history.maxlen}

    @classmethod
    def from_config(cls, config: dict) -> StateMachine:
        if (not isinstance(config, dict) or not {"initial", "transitions"} <= set(config)
                or set(config) - {"initial", "transitions", "finals", "max_history"}):
            raise FSMError("INVALID_CONFIG", "invalid state machine configuration fields")
        return cls(config["initial"], config["transitions"],
                   finals=config.get("finals", ()), max_history=config.get("max_history", 1024))


def create(initial: str, transitions: Mapping[str, Mapping[str, str]], *,
           finals: Iterable[str] = (), max_history: int = 1024) -> StateMachine:
    return StateMachine(initial, transitions, finals=finals, max_history=max_history)


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_461_fsm.py"), "-q"])
    if result == 0:
        print("WHISP_461_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())

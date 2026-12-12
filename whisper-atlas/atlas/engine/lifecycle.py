"""Model lifecycle state machine (ATLAS-154).

Tracks UNLOADED / LOADING / READY / FAILED / UNLOADING per model ID.  Every
transition is validated against ALLOWED_TRANSITIONS under a lock, so concurrent
callers racing to load the same model get exactly one winner and the others a
typed ``InvalidTransitionError``.

    UNLOADED  -> LOADING
    LOADING   -> READY | FAILED
    READY     -> UNLOADING
    FAILED    -> LOADING (retry) | UNLOADING (cleanup)
    UNLOADING -> UNLOADED | FAILED
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from atlas.errors import AtlasError


class ModelState(str, Enum):
    UNLOADED = "UNLOADED"
    LOADING = "LOADING"
    READY = "READY"
    FAILED = "FAILED"
    UNLOADING = "UNLOADING"


ALLOWED_TRANSITIONS: dict[ModelState, frozenset[ModelState]] = {
    ModelState.UNLOADED: frozenset({ModelState.LOADING}),
    ModelState.LOADING: frozenset({ModelState.READY, ModelState.FAILED}),
    ModelState.READY: frozenset({ModelState.UNLOADING}),
    ModelState.FAILED: frozenset({ModelState.LOADING, ModelState.UNLOADING}),
    ModelState.UNLOADING: frozenset({ModelState.UNLOADED, ModelState.FAILED}),
}


class InvalidTransitionError(AtlasError):
    def __init__(self, model_id: str, current: ModelState, target: ModelState):
        super().__init__(
            code="INVALID_TRANSITION",
            subsystem="LIFECYCLE",
            message=f"model {model_id!r}: {current.value} -> {target.value} is not allowed",
            cause=None,
        )
        self.model_id, self.current, self.target = model_id, current, target


class ModelNotReadyError(AtlasError):
    def __init__(self, model_id: str, current: ModelState):
        super().__init__(
            code="MODEL_NOT_READY",
            subsystem="LIFECYCLE",
            message=f"model {model_id!r} is {current.value}, not READY",
            cause=None,
        )
        self.model_id, self.current = model_id, current


@dataclass(frozen=True)
class TransitionRecord:
    model_id: str
    old: ModelState
    new: ModelState
    at: float
    reason: str | None = None


class ModelLifecycle:
    """Thread-safe per-model-ID lifecycle registry."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.RLock()
        self._states: dict[str, ModelState] = {}
        self._history: list[TransitionRecord] = []
        self._failures: dict[str, str] = {}
        self._listeners: list[Callable[[TransitionRecord], None]] = []
        self._clock = clock

    # -- queries ---------------------------------------------------------
    def state(self, model_id: str) -> ModelState:
        with self._lock:
            return self._states.get(model_id, ModelState.UNLOADED)

    def known_models(self) -> list[str]:
        with self._lock:
            return sorted(self._states)

    def models_in(self, state: ModelState) -> list[str]:
        with self._lock:
            return sorted(m for m, s in self._states.items() if s == state)

    def failure_reason(self, model_id: str) -> str | None:
        with self._lock:
            return self._failures.get(model_id)

    def history(self, model_id: str | None = None) -> list[TransitionRecord]:
        with self._lock:
            return [r for r in self._history if model_id is None or r.model_id == model_id]

    def require_ready(self, model_id: str) -> None:
        st = self.state(model_id)
        if st is not ModelState.READY:
            raise ModelNotReadyError(model_id, st)

    def add_listener(self, fn: Callable[[TransitionRecord], None]) -> None:
        with self._lock:
            self._listeners.append(fn)

    # -- transitions -----------------------------------------------------
    def transition(self, model_id: str, target: ModelState, reason: str | None = None) -> TransitionRecord:
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model_id must be a non-empty string")
        target = ModelState(target)
        with self._lock:
            current = self._states.get(model_id, ModelState.UNLOADED)
            if target not in ALLOWED_TRANSITIONS[current]:
                raise InvalidTransitionError(model_id, current, target)
            rec = TransitionRecord(model_id, current, target, self._clock(), reason)
            if target is ModelState.UNLOADED:
                self._states.pop(model_id, None)  # fully unloaded models are forgotten
            else:
                self._states[model_id] = target
            if target is ModelState.FAILED:
                self._failures[model_id] = reason or "unspecified failure"
            elif target in (ModelState.LOADING, ModelState.READY, ModelState.UNLOADED):
                self._failures.pop(model_id, None)
            self._history.append(rec)
            listeners = list(self._listeners)
        for fn in listeners:  # outside the lock: listeners may call back in
            fn(rec)
        return rec

    def begin_load(self, model_id: str) -> TransitionRecord:
        return self.transition(model_id, ModelState.LOADING)

    def mark_ready(self, model_id: str) -> TransitionRecord:
        return self.transition(model_id, ModelState.READY)

    def mark_failed(self, model_id: str, reason: str) -> TransitionRecord:
        return self.transition(model_id, ModelState.FAILED, reason)

    def begin_unload(self, model_id: str) -> TransitionRecord:
        return self.transition(model_id, ModelState.UNLOADING)

    def mark_unloaded(self, model_id: str) -> TransitionRecord:
        return self.transition(model_id, ModelState.UNLOADED)

    def can_transition(self, model_id: str, target: ModelState) -> bool:
        with self._lock:
            return ModelState(target) in ALLOWED_TRANSITIONS[self._states.get(model_id, ModelState.UNLOADED)]

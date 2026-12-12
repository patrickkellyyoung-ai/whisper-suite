"""Model-local request queues; a slow model never blocks another model's queue."""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.cancellation import CancellationToken
from atlas.engine.scheduler import RequestHandle, RequestScheduler, SchedulerClosedError


class ModelRequestRouter:
    """Create one scheduler per model, optionally through a model-loading factory.

    The factory may load/switch the requested model and return its dedicated
    scheduler. Request functions must bind their own model/session; a mutable
    shared "current model" is deliberately not used here.
    """

    def __init__(
        self,
        scheduler_factory: Callable[[str], RequestScheduler] | None = None,
    ) -> None:
        self._factory = scheduler_factory or (lambda model: RequestScheduler())
        self._schedulers: dict[str, RequestScheduler] = {}
        self._lock = threading.RLock()
        self._closed = False

    @staticmethod
    def _model_id(model_id: str) -> str:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        return model_id.strip()

    def register(self, model_id: str, scheduler: RequestScheduler) -> None:
        model_id = self._model_id(model_id)
        if not isinstance(scheduler, RequestScheduler):
            raise TypeError("scheduler must be a RequestScheduler")
        with self._lock:
            if self._closed:
                raise SchedulerClosedError()
            if model_id in self._schedulers:
                raise ValueError(f"model already registered: {model_id}")
            if scheduler in self._schedulers.values():
                raise ValueError("each model requires a distinct scheduler")
            self._schedulers[model_id] = scheduler

    def submit(
        self, model_id: str, fn: Callable[[CancellationToken], Any],
        *, priority: int = 0, timeout: float | None = None,
    ) -> RequestHandle:
        model_id = self._model_id(model_id)
        if not callable(fn):
            raise TypeError("fn must be callable")
        with self._lock:
            if self._closed:
                raise SchedulerClosedError()
            scheduler = self._schedulers.get(model_id)
            if scheduler is None:
                scheduler = self._factory(model_id)
                if not isinstance(scheduler, RequestScheduler):
                    raise TypeError("factory must return a RequestScheduler")
                if scheduler in self._schedulers.values():
                    raise ValueError("factory reused another model's scheduler")
                self._schedulers[model_id] = scheduler
            return scheduler.submit(fn, priority=priority, timeout=timeout, label=model_id)

    def stats(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {model: scheduler.stats() for model, scheduler in self._schedulers.items()}

    def shutdown(self, wait: bool = True, cancel_pending: bool = False) -> None:
        with self._lock:
            self._closed = True
            schedulers = list(self._schedulers.values())
        for scheduler in schedulers:
            scheduler.shutdown(wait=wait, cancel_pending=cancel_pending)

    def __enter__(self) -> "ModelRequestRouter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_batch_router.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print("ATLAS-234 PASS: concurrent model queues, cancellation, loading and failure isolation verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

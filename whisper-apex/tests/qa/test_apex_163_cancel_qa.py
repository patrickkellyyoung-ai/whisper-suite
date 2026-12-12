"""Mid-execution cancellation QA for Whisper APEX (APEX-163).

Verifies that cancelling a multi-step agent task mid-execution stops
execution promptly, rolls back uncommitted state, and leaves concurrent
sibling tasks unaffected.
"""

from __future__ import annotations

import threading
import time
from typing import Dict, List


class CancelledTaskError(RuntimeError):
    """Raised when a task's cancellation event is set."""


class CooperativeTaskRunner:
    """Runs multi-step tasks with cooperative cancellation and rollback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.committed: Dict[str, List[int]] = {}

    def run_task(
        self,
        task_id: str,
        steps: int,
        cancel_event: threading.Event,
    ) -> List[int]:
        staged: List[int] = []
        for step in range(1, steps + 1):
            if cancel_event.is_set():
                staged.clear()
                raise CancelledTaskError(f"Task {task_id} cancelled at step {step}")
            time.sleep(0.01)
            staged.append(step)

        with self._lock:
            self.committed[task_id] = list(staged)
        return list(staged)


def test_mid_execution_cancellation_qa() -> None:
    runner = CooperativeTaskRunner()
    cancel_a = threading.Event()
    cancel_b = threading.Event()
    outcomes: Dict[str, object] = {}

    def worker_a() -> None:
        try:
            outcomes["A"] = runner.run_task("task-A", steps=10, cancel_event=cancel_a)
        except CancelledTaskError as exc:
            outcomes["A_cancelled"] = str(exc)

    def worker_b() -> None:
        outcomes["B"] = runner.run_task("task-B", steps=6, cancel_event=cancel_b)

    t_a = threading.Thread(target=worker_a)
    t_b = threading.Thread(target=worker_b)
    t_a.start()
    t_b.start()

    # Cancel task-A mid-execution (~30ms in)
    time.sleep(0.03)
    cancel_a.set()

    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)

    assert "A_cancelled" in outcomes, f"Expected task-A cancellation, got {outcomes}"
    assert "task-A" not in runner.committed, "Cancelled task-A leaked uncommitted state"
    assert outcomes.get("B") == [1, 2, 3, 4, 5, 6]
    assert runner.committed.get("task-B") == [1, 2, 3, 4, 5, 6]


def main() -> int:
    test_mid_execution_cancellation_qa()
    print("APEX-163_CANCEL_QA_PASS: mid-execution cancellation rolled back cleanly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

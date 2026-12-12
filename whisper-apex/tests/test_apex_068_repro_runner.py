"""APEX-068: Test reproducible failure runner enforces observing failure before repair."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.repro_runner import RepairBlockedError, ReproRunner


def test_repro_runner_gates_repair_on_observed_failure() -> None:
    runner = ReproRunner()

    # Blocked before any repro run
    try:
        runner.require_reproduced_failure()
        raise AssertionError("Expected RepairBlockedError before repro")
    except RepairBlockedError:
        pass

    # Passing command does not unlock repair
    ok_rec = runner.run_repro([sys.executable, "-c", "print('ok')"])
    assert not ok_rec.failed
    try:
        runner.require_reproduced_failure()
        raise AssertionError("Expected RepairBlockedError when repro passed")
    except RepairBlockedError:
        pass

    # Failing command unlocks repair
    fail_rec = runner.run_repro([sys.executable, "-c", "raise RuntimeError('boom')"])
    assert fail_rec.failed and fail_rec.returncode != 0
    assert "RuntimeError: boom" in fail_rec.stderr
    assert runner.require_reproduced_failure() is fail_rec


if __name__ == "__main__":
    test_repro_runner_gates_repair_on_observed_failure()
    print("APEX-068 PASS: ReproRunner observed failing reproduction before allowing repair.")

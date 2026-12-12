"""APEX-078: Test task effort & capability estimator labels all outputs as estimates."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.estimator import estimate_task


def test_estimator_labels_estimates_and_capabilities() -> None:
    est = estimate_task("Edit Python code and run pytest tests", file_count=2, has_tests=True)
    assert est.is_estimate is True
    assert est.label == "ESTIMATE"
    assert est.complexity == "medium"
    assert est.uncertainty == "low"
    assert "fs.edit" in est.required_capabilities
    assert "process.exec" in est.required_capabilities
    assert est.estimated_minutes > 0


if __name__ == "__main__":
    test_estimator_labels_estimates_and_capabilities()
    print("APEX-078 PASS: Task effort & capability estimator verified.")

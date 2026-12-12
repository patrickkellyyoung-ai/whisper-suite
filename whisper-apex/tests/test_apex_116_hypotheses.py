"""APEX-116: Test Task hypothesis tracker."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.reasoning.hypotheses import HypothesisTracker


def test_hypothesis_tracker() -> None:
    tracker = HypothesisTracker()
    h1 = tracker.propose("Off-by-one in loop bound", confidence=0.6)
    h2 = tracker.propose("Stale cache key", confidence=0.4)
    assert len(tracker.active_hypotheses()) == 2

    tracker.add_evidence(h1.hypothesis_id, "Observed index==len(arr)", delta_confidence=0.25)
    assert abs(h1.confidence - 0.85) < 1e-6

    tracker.refute(h2.hypothesis_id, "Cache disabled in repro")
    tracker.confirm(h1.hypothesis_id)
    assert h1.status == "confirmed" and h1.confidence == 1.0
    assert h2.status == "refuted" and h2.confidence == 0.0
    assert tracker.active_hypotheses() == []


if __name__ == "__main__":
    test_hypothesis_tracker()
    print("APEX-116 PASS: HypothesisTracker lifecycle verified.")

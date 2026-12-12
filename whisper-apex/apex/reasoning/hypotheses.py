"""APEX-116: Task hypothesis tracker."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Hypothesis:
    hypothesis_id: str
    statement: str
    confidence: float
    status: str = "open"  # "open" | "confirmed" | "refuted"
    evidence: List[str] = field(default_factory=list)


class HypothesisTracker:
    """Tracks competing hypotheses, evidence, and confirmation/refutation."""

    def __init__(self) -> None:
        self._items: Dict[str, Hypothesis] = {}

    def propose(self, statement: str, confidence: float = 0.5) -> Hypothesis:
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0.0, 1.0]")
        hid = f"hyp_{uuid.uuid4().hex[:8]}"
        h = Hypothesis(hypothesis_id=hid, statement=statement, confidence=confidence)
        self._items[hid] = h
        return h

    def add_evidence(self, hypothesis_id: str, note: str, delta_confidence: float = 0.0) -> Hypothesis:
        h = self._items[hypothesis_id]
        h.evidence.append(note)
        h.confidence = max(0.0, min(1.0, h.confidence + delta_confidence))
        return h

    def confirm(self, hypothesis_id: str) -> Hypothesis:
        h = self._items[hypothesis_id]
        h.status = "confirmed"
        h.confidence = 1.0
        return h

    def refute(self, hypothesis_id: str, reason: str = "") -> Hypothesis:
        h = self._items[hypothesis_id]
        h.status = "refuted"
        h.confidence = 0.0
        if reason:
            h.evidence.append(f"Refuted: {reason}")
        return h

    def active_hypotheses(self) -> List[Hypothesis]:
        return [h for h in self._items.values() if h.status == "open"]

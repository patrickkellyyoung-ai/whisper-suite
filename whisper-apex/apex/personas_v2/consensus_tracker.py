"""Persona relationship & consensus tracker for multi-agent reviews.

Tracks per-issue persona stances (agree / disagree / neutral with confidence),
computes confidence-weighted consensus scores and verdicts, lists dissenters,
and maintains pairwise relationship affinity between personas based on how
often they align or clash across reviews.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

TOKEN = "APEX2-012_OK"

VALID_STANCES = ("agree", "disagree", "neutral")


class ConsensusError(ValueError):
    """Raised for invalid consensus tracker input."""


@dataclass
class Vote:
    persona_id: str
    stance: str
    confidence: float = 1.0
    rationale: str = ""
    ts: float = field(default_factory=time.time)

    def weight(self) -> float:
        if self.stance == "agree":
            return self.confidence
        if self.stance == "disagree":
            return -self.confidence
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "stance": self.stance,
            "confidence": round(self.confidence, 4),
            "rationale": self.rationale,
            "ts": self.ts,
        }


@dataclass
class ConsensusResult:
    issue_id: str
    status: str
    consensus_score: float
    weighted_support: float
    weighted_oppose: float
    voters: int
    agree: List[str]
    disagree: List[str]
    neutral: List[str]
    dissenters: List[str]
    quorum_met: bool
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "issue_id": self.issue_id,
            "status": self.status,
            "consensus_score": round(self.consensus_score, 4),
            "weighted_support": round(self.weighted_support, 4),
            "weighted_oppose": round(self.weighted_oppose, 4),
            "voters": self.voters,
            "agree": list(self.agree),
            "disagree": list(self.disagree),
            "neutral": list(self.neutral),
            "dissenters": list(self.dissenters),
            "quorum_met": self.quorum_met,
            "confidence": round(self.confidence, 4),
        }


class ConsensusTracker:
    """Tracks review positions, consensus, and persona-to-persona relationships."""

    def __init__(
        self,
        consensus_threshold: float = 0.75,
        quorum_fraction: float = 0.5,
        min_quorum: int = 2,
        relationship_decay: float = 0.98,
    ) -> None:
        if not (0.0 < consensus_threshold <= 1.0):
            raise ConsensusError("consensus_threshold must be in (0, 1]")
        if not (0.0 < quorum_fraction <= 1.0):
            raise ConsensusError("quorum_fraction must be in (0, 1]")
        if min_quorum < 1:
            raise ConsensusError("min_quorum must be >= 1")
        if not (0.0 < relationship_decay <= 1.0):
            raise ConsensusError("relationship_decay must be in (0, 1]")
        self.consensus_threshold = float(consensus_threshold)
        self.quorum_fraction = float(quorum_fraction)
        self.min_quorum = int(min_quorum)
        self.relationship_decay = float(relationship_decay)
        self._issues: Dict[str, Dict[str, Vote]] = {}
        self._expected_voters: Dict[str, set[str]] = {}
        self._affinity: Dict[Tuple[str, str], float] = {}
        self._interactions: Dict[Tuple[str, str], int] = {}
        self._cast: set[str] = set()

    # ---- helpers --------------------------------------------------------
    @staticmethod
    def _clean_stance(stance: str) -> str:
        st = str(stance or "").strip().lower()
        if st in ("yes", "approve", "support", "for"):
            st = "agree"
        elif st in ("no", "reject", "oppose", "against", "block"):
            st = "disagree"
        elif st in ("abstain", "undecided", ""):
            st = "neutral"
        if st not in VALID_STANCES:
            raise ConsensusError(f"invalid stance {stance!r}; expected agree/disagree/neutral")
        return st

    @staticmethod
    def _pair(a: str, b: str) -> Tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def register_persona(self, persona_id: str) -> None:
        pid = str(persona_id or "").strip()
        if not pid:
            raise ConsensusError("persona_id must be non-empty")
        self._cast.add(pid)

    def cast(self) -> List[str]:
        return sorted(self._cast)

    # ---- voting ---------------------------------------------------------
    def set_expected_voters(self, issue_id: str, persona_ids: Iterable[str]) -> None:
        if not str(issue_id or "").strip():
            raise ConsensusError("issue_id must be non-empty")
        voters = {str(p).strip() for p in persona_ids if str(p).strip()}
        for p in voters:
            self._cast.add(p)
        self._expected_voters[str(issue_id)] = voters

    def record_vote(
        self,
        issue_id: str,
        persona_id: str,
        stance: str,
        confidence: float = 1.0,
        rationale: str = "",
    ) -> ConsensusResult:
        issue = str(issue_id or "").strip()
        pid = str(persona_id or "").strip()
        if not issue:
            raise ConsensusError("issue_id must be non-empty")
        if not pid:
            raise ConsensusError("persona_id must be non-empty")
        conf = float(confidence)
        if conf < 0.0 or conf > 1.0:
            raise ConsensusError("confidence must be between 0 and 1")
        clean_stance = self._clean_stance(stance)
        self._cast.add(pid)
        votes = self._issues.setdefault(issue, {})
        previous = votes.get(pid)
        votes[pid] = Vote(pid, clean_stance, conf, str(rationale))
        # Update pairwise relationships with every other voter on the issue once
        # both have positions (skip the relationship update on a pure re-vote of
        # the same stance to keep counters stable).
        if previous is None or previous.stance != clean_stance:
            for other_id, other_vote in votes.items():
                if other_id == pid:
                    continue
                alignment = self._alignment(clean_stance, other_vote.stance)
                if alignment is not None:
                    self._bump_affinity(pid, other_id, alignment)
        return self.issue_summary(issue)

    @staticmethod
    def _alignment(stance_a: str, stance_b: str) -> Optional[float]:
        if stance_a == "neutral" or stance_b == "neutral":
            return None
        return 1.0 if stance_a == stance_b else -1.0

    def _bump_affinity(self, a: str, b: str, delta: float) -> None:
        key = self._pair(a, b)
        self._affinity[key] = self._affinity.get(key, 0.0) + float(delta)
        self._interactions[key] = self._interactions.get(key, 0) + 1

    # ---- consensus ------------------------------------------------------
    def issue_summary(self, issue_id: str) -> ConsensusResult:
        issue = str(issue_id or "").strip()
        if not issue:
            raise ConsensusError("issue_id must be non-empty")
        votes = self._issues.get(issue, {})
        agree: List[str] = []
        disagree: List[str] = []
        neutral: List[str] = []
        support = 0.0
        oppose = 0.0
        total_conf = 0.0
        active = 0
        for pid in sorted(votes):
            v = votes[pid]
            total_conf += v.confidence
            if v.stance == "agree":
                agree.append(pid)
                support += v.confidence
                active += 1
            elif v.stance == "disagree":
                disagree.append(pid)
                oppose += v.confidence
                active += 1
            else:
                neutral.append(pid)
        decisive = support + oppose
        if votes:
            consensus_score = (support - oppose) / decisive if decisive > 0 else 0.0
            confidence = (support + oppose) / total_conf if total_conf > 0 else 0.0
        else:
            consensus_score = 0.0
            confidence = 0.0

        expected = self._expected_voters.get(issue)
        if expected is not None:
            eligible = max(1, len(expected))
            quorum_needed = max(self.min_quorum, math.ceil(self.quorum_fraction * eligible))
            quorum_met = len(votes.keys()) >= quorum_needed
        else:
            cast_size = max(1, len(self._cast))
            quorum_needed = max(self.min_quorum, math.ceil(self.quorum_fraction * cast_size))
            quorum_met = len(votes.keys()) >= quorum_needed

        if not votes:
            status = "no_votes"
        elif support > 0 and oppose == 0:
            status = "consensus" if quorum_met else "leaning"
        elif oppose > 0 and support == 0:
            status = "consensus" if quorum_met else "leaning"
        elif consensus_score >= self.consensus_threshold and quorum_met:
            status = "consensus"
        elif consensus_score >= self.consensus_threshold * 0.5:
            status = "leaning"
        elif abs(consensus_score) < 1e-9:
            status = "deadlock"
        else:
            status = "contested"

        dissenters = list(disagree) if consensus_score > 0 else list(agree)
        if status in ("contested", "deadlock", "no_votes"):
            dissenters = sorted(set(agree if consensus_score < 0 else disagree))
        return ConsensusResult(
            issue_id=issue,
            status=status,
            consensus_score=max(-1.0, min(1.0, consensus_score)),
            weighted_support=support,
            weighted_oppose=oppose,
            voters=len(votes),
            agree=agree,
            disagree=disagree,
            neutral=neutral,
            dissenters=dissenters,
            quorum_met=quorum_met,
            confidence=confidence,
        )

    def has_consensus(self, issue_id: str) -> bool:
        return self.issue_summary(issue_id).status == "consensus"

    def all_issues(self) -> List[str]:
        return sorted(self._issues)

    def leaderboard(self) -> List[Dict[str, Any]]:
        """Per-persona review activity: votes cast, alignment rate with majority."""
        stats: Dict[str, Dict[str, Any]] = {}
        for issue in self._issues:
            result = self.issue_summary(issue)
            majority = None
            if result.consensus_score > 0:
                majority = "agree"
            elif result.consensus_score < 0:
                majority = "disagree"
            for pid, vote in self._issues[issue].items():
                st = stats.setdefault(
                    pid,
                    {"persona_id": pid, "votes": 0, "with_majority": 0, "dissent": 0},
                )
                st["votes"] += 1
                if majority and vote.stance == majority:
                    st["with_majority"] += 1
                elif majority and vote.stance in ("agree", "disagree"):
                    st["dissent"] += 1
        out = []
        for st in stats.values():
            decisive = st["with_majority"] + st["dissent"]
            st["agreement_rate"] = round(st["with_majority"] / decisive, 4) if decisive else 0.0
            out.append(st)
        out.sort(key=lambda s: (-s["agreement_rate"], -s["votes"], s["persona_id"]))
        return out

    # ---- relationships --------------------------------------------------
    def relationship(self, a: str, b: str) -> Dict[str, Any]:
        pa, pb = str(a or "").strip(), str(b or "").strip()
        if not pa or not pb:
            raise ConsensusError("persona ids must be non-empty")
        if pa == pb:
            return {"a": pa, "b": pb, "affinity": 0.0, "interactions": 0,
                    "alignment_rate": 0.0, "label": "self"}
        key = self._pair(pa, pb)
        affinity = self._affinity.get(key, 0.0)
        interactions = self._interactions.get(key, 0)
        rate = (affinity / interactions) if interactions else 0.0
        if interactions == 0:
            label = "neutral"
        elif rate >= 0.6:
            label = "ally"
        elif rate <= -0.6:
            label = "opponent"
        else:
            label = "mixed"
        return {
            "a": key[0],
            "b": key[1],
            "affinity": round(affinity, 4),
            "interactions": interactions,
            "alignment_rate": round(rate, 4),
            "label": label,
        }

    def allies(self, persona_id: str, threshold: float = 0.6) -> List[str]:
        pid = str(persona_id or "").strip()
        if not pid:
            raise ConsensusError("persona_id must be non-empty")
        out = []
        for other in self._cast:
            if other == pid:
                continue
            rel = self.relationship(pid, other)
            if rel["interactions"] and rel["alignment_rate"] >= threshold:
                out.append(other)
        return sorted(out)

    def opponents(self, persona_id: str, threshold: float = 0.6) -> List[str]:
        pid = str(persona_id or "").strip()
        if not pid:
            raise ConsensusError("persona_id must be non-empty")
        out = []
        for other in self._cast:
            if other == pid:
                continue
            rel = self.relationship(pid, other)
            if rel["interactions"] and rel["alignment_rate"] <= -threshold:
                out.append(other)
        return sorted(out)

    def relationship_matrix(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        matrix: Dict[str, Dict[str, Dict[str, Any]]] = {}
        cast = sorted(self._cast)
        for a in cast:
            row: Dict[str, Dict[str, Any]] = {}
            for b in cast:
                if a == b:
                    continue
                row[b] = self.relationship(a, b)
            matrix[a] = row
        return matrix

    # ---- persistence ----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "settings": {
                "consensus_threshold": self.consensus_threshold,
                "quorum_fraction": self.quorum_fraction,
                "min_quorum": self.min_quorum,
                "relationship_decay": self.relationship_decay,
            },
            "cast": sorted(self._cast),
            "issues": {
                issue: {pid: vote.to_dict() for pid, vote in votes.items()}
                for issue, votes in self._issues.items()
            },
            "expected_voters": {k: sorted(v) for k, v in self._expected_voters.items()},
            "affinity": [
                {"a": key[0], "b": key[1], "affinity": val,
                 "interactions": self._interactions.get(key, 0)}
                for key, val in self._affinity.items()
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConsensusTracker":
        if not isinstance(data, dict):
            raise ConsensusError("snapshot must be an object")
        settings = data.get("settings", {}) or {}
        tracker = cls(
            consensus_threshold=settings.get("consensus_threshold", 0.75),
            quorum_fraction=settings.get("quorum_fraction", 0.5),
            min_quorum=settings.get("min_quorum", 2),
            relationship_decay=settings.get("relationship_decay", 0.98),
        )
        for p in data.get("cast", []) or []:
            tracker.register_persona(p)
        for issue, votes in (data.get("issues", {}) or {}).items():
            for pid, v in votes.items():
                tracker._cast.add(pid)
                tracker._issues.setdefault(issue, {})[pid] = Vote(
                    persona_id=pid,
                    stance=cls._clean_stance(v.get("stance", "neutral")),
                    confidence=float(v.get("confidence", 1.0)),
                    rationale=str(v.get("rationale", "")),
                    ts=float(v.get("ts", time.time())),
                )
        for issue, voters in (data.get("expected_voters", {}) or {}).items():
            tracker._expected_voters[issue] = set(voters)
        for rel in data.get("affinity", []) or []:
            key = tracker._pair(rel["a"], rel["b"])
            tracker._affinity[key] = float(rel.get("affinity", 0.0))
            tracker._interactions[key] = int(rel.get("interactions", 0))
        return tracker


def main() -> int:
    t = ConsensusTracker(consensus_threshold=0.75, quorum_fraction=0.5, min_quorum=2)
    for p in ("ada", "rex", "tess", "mira"):
        t.register_persona(p)

    # Unanimous agreement -> consensus
    r = t.record_vote("api-v2", "ada", "agree", 0.9, "clean interface")
    t.record_vote("api-v2", "rex", "agree", 0.8, "backwards compatible")
    r = t.record_vote("api-v2", "tess", "agree", 0.7, "tests are easy")
    assert r.status == "consensus" and r.consensus_score == 1.0
    assert r.voters == 3 and not r.dissenters

    # Split decision -> contested / leaning
    t.record_vote("db-choice", "ada", "agree", 0.9)
    t.record_vote("db-choice", "rex", "disagree", 0.9)
    r = t.issue_summary("db-choice")
    assert r.status in ("deadlock", "contested")
    assert set(r.dissenters) <= {"ada", "rex"}

    # Quorum not met -> leaning
    t.record_vote("feature-x", "ada", "agree", 1.0)
    assert t.issue_summary("feature-x").status == "leaning"
    assert not t.has_consensus("feature-x")

    # Relationships reflect shared stances
    rel = t.relationship("ada", "tess")
    assert rel["interactions"] >= 1 and rel["label"] == "ally"
    assert "tess" in t.allies("ada")
    assert t.relationship("ada", "ada")["label"] == "self"

    # Leaderboard and snapshot round trip
    board = t.leaderboard()
    assert board and board[0]["votes"] >= 2
    clone = ConsensusTracker.from_dict(t.to_dict())
    assert clone.issue_summary("api-v2").status == "consensus"
    assert clone.relationship("ada", "tess")["affinity"] == rel["affinity"]

    # Validation
    for bad in (
        lambda: t.record_vote("", "ada", "agree"),
        lambda: t.record_vote("x", "", "agree"),
        lambda: t.record_vote("x", "ada", "maybe"),
        lambda: t.record_vote("x", "ada", "agree", 1.5),
        lambda: ConsensusTracker(consensus_threshold=0),
    ):
        try:
            bad()
            raise AssertionError("expected ConsensusError")
        except ConsensusError:
            pass

    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

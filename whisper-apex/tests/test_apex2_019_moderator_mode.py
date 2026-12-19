"""Tests for APEX2-019: Persona conflict & tie-breaker moderator mode."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.moderator_mode import (  # noqa: E402
    ModeratorError,
    Proposal,
    build_tally,
    detect_conflict,
    extract_stance,
    moderate,
)


def test_extract_stance_patterns():
    assert extract_stance("I choose Postgres!") == "Postgres"
    assert extract_stance("I prefer the blue theme, honestly.") == "the blue theme"
    assert extract_stance("we should use FastAPI for this") == "FastAPI"
    assert extract_stance("support SQLite") == "SQLite"
    assert extract_stance("option A looks risky") == "A"
    assert extract_stance("I support 'Redis' for caching") == "Redis"
    assert extract_stance("") is None
    assert extract_stance("nothing to see") is None
    assert extract_stance(None) is None
    long_rest = "I prefer " + "x" * 100
    assert extract_stance(long_rest) is None


def test_build_tally_aggregates_case_insensitively():
    tally = build_tally([
        Proposal("a", "Postgres", 0.9),
        Proposal("b", "postgres", 0.5),
        Proposal("c", "Mongo", 0.4),
        {"persona_id": "d", "option": "  Redis  ", "confidence": 0.7},
    ])
    assert [t.option for t in tally] == ["Postgres", "Redis", "Mongo"]
    assert tally[0].supporters == 2
    assert abs(tally[0].weight - 1.4) < 1e-9
    assert tally[0].votes == ["a", "b"]
    assert tally[1].supporters == 1


def test_detect_conflict():
    assert detect_conflict([Proposal("a", "X"), Proposal("b", "x")]) is False
    assert detect_conflict([Proposal("a", "X"), Proposal("b", "Y")]) is True
    assert detect_conflict([Proposal("a", "X")]) is False
    assert detect_conflict([]) is False


def test_unanimous_decision_and_dict():
    d = moderate([
        Proposal("arch", "Postgres", 0.9),
        Proposal("sec", "postgres", 0.6),
        Proposal("ux", "Postgres", 0.2),
    ])
    assert d.status == "unanimous"
    assert d.winner == "Postgres"
    assert not d.conflict and not d.tie
    assert "3 persona" in d.rationale
    as_dict = d.as_dict()
    assert as_dict["status"] == "unanimous"
    assert as_dict["tally"][0]["supporters"] == 3
    assert as_dict["winner"] == "Postgres"


def test_majority_uses_weight_not_headcount():
    # Two low-confidence votes for Mongo lose to one high-confidence vote for Postgres
    d = moderate([
        {"persona_id": "a", "option": "Mongo", "confidence": 0.3},
        {"persona_id": "b", "option": "Mongo", "confidence": 0.3},
        {"persona_id": "c", "option": "Postgres", "confidence": 0.9},
    ])
    assert d.status == "majority"
    assert d.winner == "Postgres"
    assert d.conflict and not d.tie
    assert "leads with weight" in d.rationale


def test_tie_breaks_by_designated_persona():
    tied = [
        {"persona_id": "arch", "option": "Postgres", "confidence": 0.8},
        {"persona_id": "sec", "option": "SQLite", "confidence": 0.8},
    ]
    d = moderate(tied, tie_breaker_persona="sec")
    assert d.status == "tie_broken" and d.winner == "SQLite"
    assert d.tie and d.tie_breaker == "persona:sec"
    assert "sec" in d.rationale
    # Designated persona absent/not in tied options falls through to default
    d2 = moderate(tied, tie_breaker_persona="ghost")
    assert d2.status == "tie_broken" and d2.winner == "Postgres"
    assert d2.tie_breaker == "first_proposal"


def test_tie_breaks_by_ordered_list_then_priority():
    tied = [
        {"persona_id": "arch", "option": "Postgres", "confidence": 0.8},
        {"persona_id": "sec", "option": "SQLite", "confidence": 0.8},
    ]
    d = moderate(tied, tie_breakers=["nobody", "sec", "arch"])
    assert d.winner == "SQLite" and d.tie_breaker == "persona:sec"
    d = moderate(tied, tie_breakers=["nobody"], priority=["sqlite"])
    assert d.winner == "SQLite" and d.tie_breaker == "priority"
    d = moderate(tied, priority=["mysql"])
    assert d.winner == "Postgres" and d.tie_breaker == "first_proposal"


def test_three_way_tie_and_escalation():
    tied = [
        Proposal("a", "X", 0.5),
        Proposal("b", "Y", 0.5),
        Proposal("c", "Z", 0.5),
    ]
    esc = moderate(tied, default_tie_breaker="escalate")
    assert esc.status == "escalated" and esc.winner is None and esc.tie
    assert "escalating" in esc.rationale
    assert len(esc.tally) == 3
    d = moderate(tied, tie_breakers=["c"])
    assert d.winner == "Z" and d.status == "tie_broken"
    try:
        moderate(tied, default_tie_breaker="random")
        raise AssertionError("expected bad default_tie_breaker")
    except ModeratorError:
        pass


def test_proposals_from_content_are_coerced():
    d = moderate([
        {"persona_id": "a", "content": "I prefer Postgres for RLS"},
        {"persona_id": "b", "content": "I prefer Postgres too", "confidence": 0.9},
    ])
    assert d.status == "unanimous" and d.winner == "Postgres"
    # Confidence defaults to 0.5
    tally = build_tally([{"persona_id": "a", "option": "X"}])
    assert tally[0].weight == 0.5


def test_validation_errors():
    try:
        moderate([])
        raise AssertionError("expected empty error")
    except ModeratorError:
        pass
    bad_inputs = [
        [{"persona_id": "a"}],
        [{"persona_id": "", "option": "x"}],
        [{"persona_id": "a", "option": "   "}],
        [{"persona_id": "a", "option": "x", "confidence": "high"}],
        [{"persona_id": "a", "option": "x", "confidence": -0.1}],
        [{"persona_id": "a", "option": "x", "confidence": 1.5}],
        [{"option": "x"}],
        ["not a proposal"],
        [42],
    ]
    for bad in bad_inputs:
        try:
            moderate(bad)
            raise AssertionError(f"expected ModeratorError for {bad!r}")
        except ModeratorError:
            pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("APEX2-019_PASS: moderator_mode test suite passed")

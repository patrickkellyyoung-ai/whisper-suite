"""APEX-001 acceptance: every legal/illegal lifecycle transition + persistence.

pytest tests/test_apex_001_lifecycle.py — exhaustive transition matrix
(legal moves succeed, all others raise InvalidTransitionError and leave
state/history/version untouched), terminal-state lockdown, FAILED retry,
history audit trail, and SQLite persistence across store reopen.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import AgentState, ApexError  # noqa: E402
from apex.runtime.lifecycle import (  # noqa: E402
    TRANSITIONS,
    AgentLifecycleStore,
    AgentNotFoundError,
    InvalidTransitionError,
    is_legal,
)

ALL_STATES = list(AgentState)


def _path_to(store, target: AgentState) -> str:
    """Create an agent and walk it legally to ``target``; return its id."""
    rec = store.create_agent(f"agent-{target.value}")
    routes = {
        AgentState.CREATED: [],
        AgentState.READY: [AgentState.READY],
        AgentState.PLANNING: [AgentState.READY, AgentState.PLANNING],
        AgentState.EXECUTING: [AgentState.READY, AgentState.PLANNING, AgentState.EXECUTING],
        AgentState.WAITING: [AgentState.READY, AgentState.PLANNING,
                             AgentState.EXECUTING, AgentState.WAITING],
        AgentState.PAUSED: [AgentState.READY, AgentState.PLANNING, AgentState.PAUSED],
        AgentState.FAILED: [AgentState.READY, AgentState.PLANNING, AgentState.FAILED],
        AgentState.COMPLETED: [AgentState.READY, AgentState.PLANNING,
                               AgentState.EXECUTING, AgentState.COMPLETED],
        AgentState.CANCELLED: [AgentState.CANCELLED],
    }
    for step in routes[target]:
        store.transition(rec.agent_id, step)
    assert store.get_agent(rec.agent_id).state is target
    return rec.agent_id


@pytest.fixture()
def store(tmp_path):
    with AgentLifecycleStore(tmp_path / "lifecycle.db") as s:
        yield s


@pytest.mark.parametrize("from_state", ALL_STATES)
@pytest.mark.parametrize("to_state", ALL_STATES)
def test_every_transition_pair(store, from_state, to_state):
    aid = _path_to(store, from_state)
    before = store.get_agent(aid)
    hist_before = len(store.history(aid))
    if is_legal(from_state, to_state):
        after = store.transition(aid, to_state, reason="matrix")
        assert after.state is to_state and after.version == before.version + 1
        hist = store.history(aid)
        assert len(hist) == hist_before + 1
        assert hist[-1].from_state is from_state and hist[-1].to_state is to_state
        assert hist[-1].reason == "matrix"
    else:
        with pytest.raises(InvalidTransitionError) as ei:
            store.transition(aid, to_state)
        assert ei.value.code == "INVALID_TRANSITION" and ei.value.recoverable is True
        after = store.get_agent(aid)  # untouched
        assert after.state is from_state and after.version == before.version
        assert len(store.history(aid)) == hist_before


def test_terminal_states_have_no_exits():
    assert TRANSITIONS[AgentState.COMPLETED] == frozenset()
    assert TRANSITIONS[AgentState.CANCELLED] == frozenset()


def test_happy_path_and_retry(store):
    rec = store.create_agent("worker-1", {"role": "coder"})
    assert rec.state is AgentState.CREATED and rec.metadata == {"role": "coder"}
    store.mark_ready(rec.agent_id)
    store.start_planning(rec.agent_id)
    store.start_execution(rec.agent_id)
    store.wait(rec.agent_id, "tool running")
    store.start_execution(rec.agent_id)
    store.pause(rec.agent_id)
    store.start_execution(rec.agent_id)
    store.fail(rec.agent_id, "tool exploded")
    store.retry(rec.agent_id)
    assert store.get_agent(rec.agent_id).state is AgentState.READY
    store.start_planning(rec.agent_id)
    store.start_execution(rec.agent_id)
    done = store.complete(rec.agent_id)
    assert done.state is AgentState.COMPLETED
    states = [h.to_state for h in store.history(rec.agent_id)]
    assert states[0] is AgentState.CREATED  # creation entry
    assert states[-1] is AgentState.COMPLETED


def test_persistence_across_reopen(tmp_path):
    db = tmp_path / "persist.db"
    with AgentLifecycleStore(db) as s:
        rec = s.create_agent("persisted", {"k": 1})
        s.mark_ready(rec.agent_id)
        s.start_planning(rec.agent_id)
        hist_len = len(s.history(rec.agent_id))
    with AgentLifecycleStore(db) as s2:
        got = s2.get_agent(rec.agent_id)
        assert got.state is AgentState.PLANNING and got.metadata == {"k": 1}
        assert len(s2.history(rec.agent_id)) == hist_len
        s2.start_execution(rec.agent_id)
        assert s2.get_agent(rec.agent_id).state is AgentState.EXECUTING
        assert [a.agent_id for a in s2.list_agents(AgentState.EXECUTING)] == [rec.agent_id]


def test_unknown_agent_and_bad_inputs(store):
    with pytest.raises(AgentNotFoundError):
        store.get_agent("nope")
    with pytest.raises(AgentNotFoundError):
        store.transition("nope", AgentState.READY)
    with pytest.raises(ApexError):
        store.history("nope")
    with pytest.raises(ValueError):
        store.create_agent("   ")
    rec = store.create_agent("x")
    with pytest.raises(ValueError):
        store.transition(rec.agent_id, "BOGUS")


def test_string_states_accepted(store):
    rec = store.create_agent("str-agent")
    assert store.transition(rec.agent_id, "READY").state is AgentState.READY


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: all legal transitions succeed, all illegal rejected atomically, "
              "SQLite persistence verified across reopen")
        print("APEX-001 PASS: agent lifecycle state machine with SQLite persistence")
    raise SystemExit(rc)

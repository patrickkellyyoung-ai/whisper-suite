"""APEX2-004 acceptance: same-turn crosstalk accumulator + loop (live API)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.crosstalk_loop import (
    CrosstalkAccumulator, CrosstalkError, CrosstalkLoop,
)
from apex.personas_v2.event_bus import GossipEventBus
from apex.personas_v2.memory_store import PersonaMemoryStore
from apex.personas_v2.speaker_selector import PersonaProfile

PERSONAS = [
    PersonaProfile("arch", "Architect", topics=("architecture", "database")),
    PersonaProfile("sec", "Sentinel", topics=("security", "auth")),
    PersonaProfile("ux", "Lyra", topics=("design", "layout")),
]


def _echo_responder(speaker, context):
    return f"{speaker} heard {context.count(chr(10))} lines; agreed."


def test_context_accumulates_within_turn():
    acc = CrosstalkAccumulator(["arch", "sec", "ux"])
    acc.begin_turn("how do we secure the database?", turn_id="t1")
    assert acc.context_for("arch") == "User: how do we secure the database?"
    acc.add("arch", "Postgres with row-level security @sec")
    ctx = acc.context_for("sec")
    assert "arch: Postgres with row-level security @sec" in ctx
    assert ctx.startswith("User: how do we secure the database?")
    report = acc.end_turn()
    assert report.mentions == {"sec": 1}
    assert report.speakers == ["arch"]
    assert "arch: Postgres" in report.transcript()
    assert not acc.turn_open


def test_accumulator_validation():
    acc = CrosstalkAccumulator(["arch", "sec"])
    for bad_call in (lambda: acc.add("arch", "early"),
                     lambda: acc.end_turn(),
                     lambda: acc.context_for("arch")):
        try:
            bad_call()
            raise AssertionError("expected CrosstalkError")
        except CrosstalkError:
            pass
    acc.begin_turn("hello")
    for bad_call in (lambda: acc.begin_turn("again"),
                     lambda: acc.add("ghost", "boo"),
                     lambda: acc.add("arch", "  "),
                     lambda: acc.context_for("ghost")):
        try:
            bad_call()
            raise AssertionError("expected CrosstalkError")
        except CrosstalkError:
            pass
    acc.end_turn()
    try:
        CrosstalkAccumulator([])
        raise AssertionError("expected CrosstalkError")
    except CrosstalkError:
        pass


def test_loop_selects_speakers_and_publishes():
    bus = GossipEventBus()
    seen = []
    bus.subscribe("observer", "crosstalk.*", lambda e: seen.append(e))
    seen_contexts = {}

    def responder(speaker, context):
        seen_contexts[speaker] = context
        if speaker == "arch":
            return "Schema first; @sec please check the auth path."
        return f"{speaker} checks the context and concurs."

    loop = CrosstalkLoop(PERSONAS, responder=responder, bus=bus, max_speakers=3)
    report = loop.run_turn("review the database schema and security",
                           turn_id="turn-9")
    assert report.speakers[0] == "arch"
    assert "sec" in report.speakers
    assert "arch: Schema first" in seen_contexts["sec"]
    assert report.event_id is not None and len(seen) == 1
    assert seen[0].payload["turn_id"] == "turn-9"
    assert seen[0].payload["speakers"] == report.speakers
    assert loop.recent_speakers() == report.speakers


def test_loop_writes_isolated_memory_only_for_speakers():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = PersonaMemoryStore(Path(tmp) / "mem.db")
        loop = CrosstalkLoop(PERSONAS, responder=_echo_responder, memory=store)
        report = loop.run_turn("design the layout", turn_id="t-mem")
        # only actual speakers get memory writes (regression: capped list)
        assert report.memory_writes == report.speakers
        for speaker in report.speakers:
            mems = store.query_memories(speaker, search="t-mem")
            assert len(mems) == 1
        non_speakers = [p.persona_id for p in PERSONAS if p.persona_id not in report.speakers]
        for speaker in non_speakers:
            assert store.query_memories(speaker, search="t-mem") == []


def test_responder_failure_closes_turn():
    calls = {"n": 0}

    def flaky(speaker, context):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("responder blew up")
        return "fine"

    loop = CrosstalkLoop(PERSONAS, responder=flaky, max_speakers=3)
    try:
        loop.run_turn("hello all", speaker_ids=["arch", "sec"])
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert not loop.accumulator.turn_open
    loop2 = CrosstalkLoop(PERSONAS, responder=_echo_responder)
    assert loop2.run_turn("hello again", speaker_ids=["ux"]).speakers == ["ux"]


def main():
    test_context_accumulates_within_turn()
    test_accumulator_validation()
    test_loop_selects_speakers_and_publishes()
    test_loop_writes_isolated_memory_only_for_speakers()
    test_responder_failure_closes_turn()
    print("APEX2-004_OK: same-turn crosstalk accumulates, publishes, remembers speakers only")


if __name__ == "__main__":
    main()

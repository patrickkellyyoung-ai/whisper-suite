"""Tests for APEX2-006: Rotating Roundtable & Entire-Cast orchestrator modes."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.roundtable import (  # noqa: E402
    CastMember,
    RoundtableError,
    RoundtableMode,
    RoundtableOrchestrator,
)


def _profile(pid, name=None, topics=()):
    return type("Profile", (), {
        "persona_id": pid,
        "display_name": name or pid.upper(),
        "topics": topics,
    })()


def test_roundtable_rotates_one_speaker_per_turn():
    calls = []

    def responder(speaker, context):
        calls.append((speaker, context))
        return f"{speaker} reply"

    rt = RoundtableOrchestrator(
        [_profile("arch", "Architect"), _profile("sec", "Sentinel"), _profile("ux", "Lyra")],
        responder=responder,
    )
    assert rt.mode == "roundtable"
    assert rt.preview_speakers() == ["arch"]
    assert rt.run_turn("first").speakers == ["arch"]
    r2 = rt.run_turn("second")
    assert r2.speakers == ["sec"]
    assert rt.run_turn("third").speakers == ["ux"]
    assert rt.run_turn("fourth").speakers == ["arch"]
    assert rt.stats.turns == 4 and rt.stats.replies == 4
    assert rt.stats.per_persona == {"arch": 2, "sec": 1, "ux": 1}
    # Context includes the user message and previous transcript on later turns
    assert calls[0][1] == "User: first"
    assert "User: second" in calls[1][1]
    assert "Previous turn:" in calls[1][1]
    assert "Architect: arch reply" in calls[1][1]
    # display_name is used in transcript
    assert "Sentinel: sec reply" in r2.transcript()
    assert "Architect: arch reply" in rt.last_transcript


def test_entire_cast_all_speak_and_see_crosstalk():
    seen = {}

    def responder(speaker, context):
        seen[speaker] = context
        return f"{speaker} says hello"

    orch = RoundtableOrchestrator(["a", "b", "c", "d"], mode=RoundtableMode.ENTIRE_CAST, responder=responder)
    rec = orch.run_turn("kickoff")
    assert rec.speakers == ["a", "b", "c", "d"]
    assert rec.turn_index == 1
    assert rec.utterances[0].context == "User: kickoff"
    assert "a: a says hello" in rec.utterances[1].context
    assert "b: b says hello" in rec.utterances[2].context
    assert "c: c says hello" in rec.utterances[3].context
    assert "c: c says hello" not in seen["a"]
    assert rec.transcript().splitlines()[0] == "User: kickoff"
    assert len(rec.utterances) == 4
    assert orch.stats.replies == 4
    assert all(v == 1 for v in orch.stats.per_persona.values())


def test_mode_switching_keeps_shared_rotation_pointer():
    orch = RoundtableOrchestrator(["a", "b", "c"], responder=lambda s, c: f"{s}!")
    orch.run_turn("t1")  # a -> pointer 1
    orch.set_mode("entire_cast")
    assert orch.preview_speakers() == ["b", "c", "a"]
    rec = orch.run_turn("t2")
    assert rec.mode == "entire_cast"
    assert rec.speakers == ["b", "c", "a"]
    assert orch.preview_speakers() == ["b", "c", "a"]  # 3 speakers % 3 == 0
    orch.set_mode("roundtable")
    assert orch.preview_speakers() == ["b"]
    assert orch.run_turn("t3").speakers == ["b"]
    assert orch.preview_speakers() == ["c"]


def test_dynamic_cast_add_remove_and_reset():
    orch = RoundtableOrchestrator(["a", "b", "c"], responder=lambda s, c: "ok")
    orch.run_turn("t1")  # a spoke, pointer 1 (b)
    removed = orch.remove_persona("a")
    assert isinstance(removed, CastMember) and removed.persona_id == "a"
    assert [m.persona_id for m in orch.cast] == ["b", "c"]
    assert orch.preview_speakers() == ["b"]
    orch.add_persona(_profile("d", "Dee"), speak_next=False)
    assert orch.preview_speakers() == ["b"]
    orch.add_persona("e")
    assert orch.preview_speakers() == ["e"]
    orch.run_turn("t2")  # e spoke -> pointer wraps to index 0 = b
    assert orch.preview_speakers() == ["b"]
    orch.reset_rotation()
    assert orch.preview_speakers() == ["b"]
    try:
        orch.add_persona("b")
        raise AssertionError("expected duplicate error")
    except RoundtableError:
        pass
    try:
        orch.remove_persona("zzz")
        raise AssertionError("expected unknown error")
    except RoundtableError:
        pass


def test_history_is_bounded():
    orch = RoundtableOrchestrator(["a", "b"], responder=lambda s, c: "ok", max_history=3)
    for i in range(5):
        orch.run_turn(f"msg {i}")
    hist = orch.history
    assert len(hist) == 3
    assert [h.turn_index for h in hist] == [3, 4, 5]
    assert hist[-1].user_message == "msg 4"


def test_failed_turn_is_atomic_and_counts_failure():
    state = {"fail": True}

    def responder(speaker, context):
        if speaker == "b" and state["fail"]:
            raise ValueError("backend error")
        return "response"

    orch = RoundtableOrchestrator(["a", "b", "c"], mode="entire_cast", responder=responder)
    try:
        orch.run_turn("do it")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert orch.preview_speakers() == ["a", "b", "c"]
    assert orch.stats.turns == 0
    assert orch.stats.replies == 0
    assert orch.stats.failures == 1
    assert orch.history == []
    assert orch.last_transcript == ""
    state["fail"] = False
    rec = orch.run_turn("do it")
    assert rec.turn_index == 1 and rec.speakers == ["a", "b", "c"]
    assert orch.stats.turns == 1 and orch.stats.failures == 1


def test_empty_reply_rejected_and_validation():
    orch = RoundtableOrchestrator(["a"], responder=lambda s, c: "   ")
    try:
        orch.run_turn("hello")
        raise AssertionError("expected RoundtableError for blank reply")
    except RoundtableError:
        pass
    assert orch.stats.turns == 0
    for fn in (
        lambda: RoundtableOrchestrator([]),
        lambda: RoundtableOrchestrator(["a", "a"]),
        lambda: RoundtableOrchestrator([""]),
        lambda: RoundtableOrchestrator(["a"], mode="nope"),
        lambda: RoundtableOrchestrator(["a"], max_history=0),
    ):
        try:
            fn()
            raise AssertionError("expected RoundtableError")
        except RoundtableError:
            pass
    solo = RoundtableOrchestrator(["a"])
    try:
        solo.run_turn("hi")
        raise AssertionError("expected no responder error")
    except RoundtableError:
        pass
    try:
        solo.run_turn("  ")
        raise AssertionError("expected empty message error")
    except RoundtableError:
        pass
    try:
        solo.remove_persona("a")
        raise AssertionError("expected cannot remove last")
    except RoundtableError:
        pass
    solo.set_responder(lambda s, c: "fine")
    assert solo.run_turn(" hi ").utterances[0].content == "fine"
    assert solo.history[0].user_message == "hi"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("APEX2-006_PASS: roundtable module test suite passed")

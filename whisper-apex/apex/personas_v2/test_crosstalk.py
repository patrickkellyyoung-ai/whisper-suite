"""Same-turn crosstalk and rotation determinism tests (APEX2-027).

Covers apex/personas_v2/crosstalk_loop.py:
  - per-persona context visibility (no self-echo, strict sequence order)
  - deterministic speaker ordering, including tie-breaks and freshness rotation
  - identical inputs produce identical transcripts and reports across runs
  - @mention extraction and empty-content rejection
  - responder failure closes the turn and leaves no half-open turn behind

Run:  python -I apex\\personas_v2\\test_crosstalk.py   (prints APEX2-027 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.personas_v2.crosstalk_loop import (  # noqa: E402
    CrosstalkAccumulator,
    CrosstalkError,
    CrosstalkLoop,
)


class _Persona:
    def __init__(self, persona_id: str, topics=()):
        self.persona_id = persona_id
        self.topics = tuple(topics)


def _personas(*specs):
    return [_Persona(pid, topics) for pid, topics in specs]


class ContextVisibilityTests(unittest.TestCase):
    def test_context_starts_with_user_message_and_excludes_own_messages(self):
        acc = CrosstalkAccumulator(["arch", "sec"])
        acc.begin_turn("secure the db?", turn_id="v1")
        acc.add("arch", "use row-level security")
        self.assertEqual(
            acc.context_for("arch"), "User: secure the db?"
        )  # arch never sees its own line
        self.assertEqual(
            acc.context_for("sec"),
            "User: secure the db?\narch: use row-level security",
        )
        acc.end_turn()

    def test_messages_appear_in_sequence_order(self):
        acc = CrosstalkAccumulator(["a", "b", "c"])
        acc.begin_turn("go", turn_id="v2")
        m1 = acc.add("a", "first")
        m2 = acc.add("b", "second")
        m3 = acc.add("a", "third")
        self.assertEqual([m1.seq, m2.seq, m3.seq], [1, 2, 3])
        self.assertEqual(
            acc.context_for("c"),
            "User: go\na: first\nb: second\na: third",
        )
        report = acc.end_turn()
        self.assertEqual(report.speakers, ["a", "b", "a"])

    def test_turn_state_resets_between_turns(self):
        acc = CrosstalkAccumulator(["a", "b"])
        acc.begin_turn("one", turn_id="t-a")
        acc.add("a", "from turn one")
        acc.end_turn()
        acc.begin_turn("two", turn_id="t-b")
        self.assertEqual(acc.context_for("b"), "User: two")
        report = acc.end_turn()
        self.assertEqual(report.turn_id, "t-b")
        self.assertEqual(report.speakers, [])


class MentionAndTranscriptTests(unittest.TestCase):
    def test_mentions_count_only_known_personas(self):
        acc = CrosstalkAccumulator(["arch", "sec"])
        acc.begin_turn("q", turn_id="m1")
        acc.add("arch", "@sec please check, @sec again, @ghost ignored")
        acc.add("sec", "@arch agreed")
        report = acc.end_turn()
        self.assertEqual(report.mentions, {"sec": 2, "arch": 1})
        self.assertIn("arch: @sec please check", report.transcript())

    def test_empty_and_whitespace_content_rejected(self):
        acc = CrosstalkAccumulator(["a"])
        acc.begin_turn("q", turn_id="e1")
        for bad in ("", "   ", "\n\t"):
            with self.assertRaises(CrosstalkError):
                acc.add("a", bad)
        acc.end_turn()

    def test_out_of_order_calls_raise(self):
        acc = CrosstalkAccumulator(["a", "b"])
        with self.assertRaises(CrosstalkError):
            acc.add("a", "too early")
        with self.assertRaises(CrosstalkError):
            acc.end_turn()
        acc.begin_turn("q", turn_id="o1")
        with self.assertRaises(CrosstalkError):
            acc.begin_turn("again")
        with self.assertRaises(CrosstalkError):
            acc.add("ghost", "unknown persona")
        acc.end_turn()

    def test_empty_persona_list_rejected(self):
        with self.assertRaises(CrosstalkError):
            CrosstalkAccumulator([])
        with self.assertRaises(CrosstalkError):
            CrosstalkLoop([])


class RotationDeterminismTests(unittest.TestCase):
    def _loop(self, **kwargs):
        return CrosstalkLoop(
            _personas(
                ("arch", ("architecture", "database")),
                ("sec", ("security", "auth")),
                ("ux", ("design", "layout")),
            ),
            **kwargs,
        )

    def test_topic_overlap_ranks_first(self):
        loop = self._loop(max_speakers=1)
        report = loop.run_turn("review the database schema", turn_id="r1")
        self.assertEqual(report.speakers, ["arch"])

    def test_tie_break_is_alphabetical_by_persona_id(self):
        loop = CrosstalkLoop(_personas(("zed", ()), ("amy", ()), ("kim", ())), max_speakers=3)
        report = loop.run_turn("nothing relevant", turn_id="r2")
        self.assertEqual(report.speakers, ["amy", "kim", "zed"])

    def test_freshness_rotation_sequence_is_fixed(self):
        # With no topic overlap, the previous speaker loses its freshness bonus,
        # so the same inputs always yield the same rotation.
        loop = CrosstalkLoop(_personas(("arch", ()), ("sec", ()), ("ux", ())), max_speakers=1)
        seq = [loop.run_turn("hello", turn_id=f"f{i}").speakers[0] for i in range(4)]
        self.assertEqual(seq, ["arch", "sec", "arch", "sec"])

    def test_identical_runs_produce_identical_reports(self):
        def responder(speaker, context):
            return f"{speaker} sees {context.count(chr(10))} lines"

        def run():
            loop = self._loop(responder=responder, max_speakers=3)
            return loop.run_turn("review the database schema and security", turn_id="same")

        first, second = run(), run()
        self.assertEqual(first.speakers, second.speakers)
        self.assertEqual(first.mentions, second.mentions)
        self.assertEqual(first.transcript(), second.transcript())
        self.assertEqual(first.memory_writes, second.memory_writes)

    def test_speaker_ids_override_is_respected_exactly(self):
        loop = self._loop(max_speakers=5)
        report = loop.run_turn("anything", turn_id="ov", speaker_ids=["ux", "arch"])
        self.assertEqual(report.speakers, ["ux", "arch"])
        self.assertEqual(loop.recent_speakers(), ["ux", "arch"])


class ResponderFailureTests(unittest.TestCase):
    def test_failure_on_second_speaker_closes_turn(self):
        calls = {"n": 0}

        def flaky(speaker, context):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("responder blew up")
            return "fine"

        loop = CrosstalkLoop(
            _personas(("arch", ()), ("sec", ())), responder=flaky, max_speakers=2
        )
        with self.assertRaises(RuntimeError):
            loop.run_turn("hello all", turn_id="fail1", speaker_ids=["arch", "sec"])
        self.assertFalse(loop.accumulator.turn_open)
        self.assertEqual(loop.recent_speakers(), [])  # failed turn is not recorded

    def test_loop_is_usable_after_failed_turn(self):
        state = {"fail": True}

        def responder(speaker, context):
            if state["fail"]:
                raise RuntimeError("transient")
            return "ok"

        loop = CrosstalkLoop(_personas(("arch", ())), responder=responder, max_speakers=1)
        with self.assertRaises(RuntimeError):
            loop.run_turn("first", turn_id="x1")
        state["fail"] = False
        report = loop.run_turn("second", turn_id="x2")
        self.assertEqual(report.turn_id, "x2")
        self.assertEqual(report.speakers, ["arch"])


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-027 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""APEX2-003 acceptance: smart multi-persona speaker selector.

Run: python tests/test_apex2_003_speaker_selector.py   (from whisper_apex root)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.speaker_selector import PersonaProfile, SpeakerSelector  # noqa: E402

PERSONAS = [
    PersonaProfile("arch", "Architect", topics=("architecture", "database", "sql", "schema")),
    PersonaProfile("sec", "Sentinel", topics=("security", "auth", "encryption", "audit")),
    PersonaProfile("ux", "Lyra", topics=("ui", "design", "accessibility", "layout")),
]


def test_explicit_mention_wins_over_topic_and_freshness():
    s = SpeakerSelector()
    r = s.select_speakers("@ux can you review the database schema?", PERSONAS,
                          recent_speakers=["ux"])
    assert r[0]["persona_id"] == "ux" and r[0]["reason"] == "explicit"
    # display-name mention (case-insensitive, word-boundary) also explicit
    r2 = s.select_speakers("Lyra, what do you think about auth?", PERSONAS)
    assert r2[0]["persona_id"] == "ux" and r2[0]["reason"] == "explicit"
    # substring in a longer word must NOT count (word boundary)
    r3 = s.select_speakers("architecture discussion", PERSONAS, max_speakers=3)
    assert r3[0]["explicit"] is False  # 'arch' id not mentioned as @arch


def test_topic_overlap_scoring():
    s = SpeakerSelector()
    r = s.select_speakers("We need to audit our encryption and auth flow.", PERSONAS,
                          recent_speakers=["arch"])
    assert r[0]["persona_id"] == "sec" and r[0]["reason"] == "topic"
    assert r[0]["topic_score"] == 3 * s.topic_weight  # audit/encryption/auth
    # multi-topic message ranks by overlap count
    r2 = s.select_speakers("database schema and ui design", PERSONAS, max_speakers=3)
    by_id = {x["persona_id"]: x for x in r2}
    assert by_id["arch"]["topic_score"] == by_id["ux"]["topic_score"] == 2 * s.topic_weight


def test_freshness_rotation():
    s = SpeakerSelector()
    r = s.select_speakers("What should we do next?", PERSONAS,
                          recent_speakers=["sec", "arch"])
    assert r[0]["persona_id"] == "ux" and r[0]["reason"] == "freshness"
    # last speaker gets zero freshness; never-spoke gets full weight
    r_all = s.select_speakers("next?", PERSONAS, recent_speakers=["arch"], max_speakers=3)
    by_id = {x["persona_id"]: x for x in r_all}
    assert by_id["arch"]["freshness_score"] == 0.0
    assert by_id["sec"]["freshness_score"] == s.freshness_weight
    # empty recent list: everyone full freshness, tie broken by persona_id order
    r_empty = s.select_speakers("hello everyone", PERSONAS, max_speakers=3)
    assert all(x["freshness_score"] == s.freshness_weight for x in r_empty)
    assert [x["persona_id"] for x in r_empty] == ["arch", "sec", "ux"]


def test_priority_weight_and_max_speakers():
    s = SpeakerSelector()
    heavy = [PersonaProfile("a", "A", priority_weight=3.0),
             PersonaProfile("b", "B", priority_weight=1.0)]
    r = s.select_speakers("generic prompt", heavy, max_speakers=2)
    assert r[0]["persona_id"] == "a" and r[0]["score"] == 3 * s.freshness_weight
    assert len(r) == 2
    assert len(s.select_speakers("x", heavy, max_speakers=1)) == 1


def test_score_composition_exact():
    s = SpeakerSelector(explicit_bonus=10.0, topic_weight=2.0, freshness_weight=1.5)
    r = s.select_speakers("@sec review auth", PERSONAS, recent_speakers=[])
    top = r[0]
    assert top["persona_id"] == "sec"
    expected = (10.0 + 1 * 2.0 + 1.5) * 1.0
    assert top["score"] == expected, (top, expected)


def test_validation():
    s = SpeakerSelector()
    for fn in (lambda: s.select_speakers("hi", []),
               lambda: s.select_speakers("hi", PERSONAS, max_speakers=0)):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"APEX2-003 PASS: speaker selector ({len(tests)} tests)")
    print("APEX2_003_SPEAKER_SELECTOR_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

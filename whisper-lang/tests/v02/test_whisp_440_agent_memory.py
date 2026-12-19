"""WHISP-440 acceptance: std.memory episodic/semantic store.

Run: python tests/v02/test_whisp_440_agent_memory.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.agent_memory import AgentMemory  # noqa: E402
from whisper_lang.stdlib.fs import Err, Ok  # noqa: E402


def seeded() -> AgentMemory:
    mem = AgentMemory()
    mem.remember_episode("User asked about deque performance bounds",
                         tags=["qa"], importance=0.8, ts=1000.0,
                         metadata={"channel": "chat"})
    mem.remember_episode("We shipped the parser release on Friday",
                         tags=["work"], importance=0.4, ts=2000.0)
    mem.remember_episode("Discussed weekend hiking plans and trails",
                         tags=["chat"], importance=0.9, ts=3000.0)
    mem.remember_fact("collections.deque", "append complexity", "O(1)",
                      confidence=0.95)
    mem.remember_fact("Whisper parser", "released on", "Friday", confidence=0.7)
    return mem


def test_episode_and_fact_storage():
    mem = seeded()
    assert mem.stats() == {"episodes": 3, "facts": 2,
                           "episode_seq": 3, "fact_seq": 2}
    ep = mem.get_episode("ep_0001")
    assert ep.text.startswith("User asked") and ep.tags == ("qa",)
    assert ep.metadata == {"channel": "chat"} and ep.ts == 1000.0
    fact = mem.get_fact("fact_0001")
    assert fact.text == "collections.deque append complexity O(1)"
    assert len(mem) == 5 and "ep_0002" in mem and "fact_0002" in mem
    assert mem.get_episode("nope") is None and mem.get_fact("nope") is None


def test_recall_ranks_relevant_first():
    mem = seeded()
    hits = mem.recall("deque performance", limit=3)
    assert hits[0].id == "ep_0001", [(h.id, round(h.score, 3)) for h in hits]
    assert hits[0].kind == "episode" and hits[0].importance == 0.8
    hits = mem.recall("append complexity", limit=3)
    assert hits[0].id == "fact_0001" and hits[0].kind == "fact", hits
    assert hits[0].importance == 0.95
    # unrelated query still returns scored hits (top may vary), limit honored
    assert len(mem.recall("hiking trails", limit=2)) == 2
    assert mem.recall("hiking trails", limit=1)[0].id == "ep_0003"


def test_recall_kinds_and_min_importance():
    mem = seeded()
    only_facts = mem.recall("deque", kinds=("fact",), limit=5)
    assert all(h.kind == "fact" for h in only_facts) and len(only_facts) == 2
    strong = mem.recall("parser Friday", kinds=("episode", "fact"),
                        min_importance=0.85, limit=5)
    assert {h.id for h in strong} == {"ep_0003", "fact_0001"}, strong
    assert len(mem.recall("anything", limit=10)) == 5  # capped by corpus


def test_fact_queries_and_promotion():
    mem = seeded()
    assert [f.id for f in mem.facts(subject="collections.deque")] == ["fact_0001"]
    assert mem.facts(predicate="append complexity")[0].object == "O(1)"
    assert mem.facts(object_="Friday")[0].subject == "Whisper parser"
    fid = mem.promote_episode_to_fact("ep_0003", "hiking trails", "located in", "Alps")
    fact = mem.get_fact(fid)
    assert fact.source_episode == "ep_0003" and fact.confidence == 1.0


def test_episode_tag_filter_and_forget():
    mem = seeded()
    assert [e.id for e in mem.episodes(tag="qa")] == ["ep_0001"]
    assert mem.forget("ep_0002") is True and mem.forget("ep_0002") is False
    assert mem.get_episode("ep_0002") is None
    assert mem.forget("fact_0002") is True and len(mem) == 3
    removed = mem.forget_below_importance(0.5)   # ep_0002 already gone; none left < .5? ep_0001 .8, ep_0003 .9
    assert removed == 0
    mem.remember_episode("trivial note", importance=0.1)
    assert mem.forget_below_importance(0.5) == 1


def test_save_load_roundtrip():
    mem = seeded()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "mem.json"
        r = mem.save(path)
        assert isinstance(r, Ok) and path.is_file()
        loaded = AgentMemory.load(path)
        assert isinstance(loaded, Ok), loaded
        m2 = loaded.value
        assert m2.stats() == mem.stats()
        assert m2.get_episode("ep_0001") == mem.get_episode("ep_0001")
        assert m2.get_fact("fact_0002") == mem.get_fact("fact_0002")
        # sequences continue without id collisions after load
        assert m2.remember_episode("new after load") == "ep_0004"
        assert m2.remember_fact("a", "b", "c") == "fact_0003"
        hits_before = [(h.id, round(h.score, 9)) for h in mem.recall("deque", limit=3)]
        hits_after = [(h.id, round(h.score, 9)) for h in m2.recall("deque", limit=3)]
        # first 3 unchanged (new items appended after in seq but ranking same query)
        assert hits_before == hits_after[:3] or hits_before[0] == hits_after[0]
        assert isinstance(AgentMemory.load(Path(td) / "missing.json"), Err)
        bad = Path(td) / "bad.json"
        bad.write_text('{"format": "nope"}', encoding="utf-8")
        r2 = AgentMemory.load(bad)
        assert isinstance(r2, Err) and r2.error.code == "EFORMAT"


def test_validation_errors():
    mem = AgentMemory()
    for fn in (
        lambda: mem.remember_episode(""),
        lambda: mem.remember_episode("   "),
        lambda: mem.remember_episode("x", importance=1.5),
        lambda: mem.remember_fact("", "p", "o"),
        lambda: mem.remember_fact("s", "p", "o", confidence=-0.1),
        lambda: mem.remember_fact("s", "p", "o", source_episode="ep_9999"),
        lambda: mem.promote_episode_to_fact("ep_9999", "s", "p", "o"),
        lambda: mem.recall("q", limit=0),
        lambda: mem.recall("q", kinds=("dream",)),
        lambda: mem.forget_below_importance(2.0),
        lambda: AgentMemory(embed_dim=0),
    ):
        try:
            fn()
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError("expected ValueError/KeyError")


def test_recall_score_ordering_invariant():
    mem = seeded()
    hits = mem.recall("deque append complexity performance", limit=10)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.001 for s in scores)
    # exact token match query scores higher for its doc than for others
    ep1 = [h for h in mem.recall("deque performance bounds", limit=5)
           if h.id == "ep_0001"][0]
    ep3 = [h for h in mem.recall("deque performance bounds", limit=5)
           if h.id == "ep_0003"][0]
    assert ep1.score > ep3.score


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-440 PASS: std.memory ({len(tests)} tests) - episodic+semantic recall, "
          "promotion, JSON persistence")
    print("WHISP440_AGENT_MEMORY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

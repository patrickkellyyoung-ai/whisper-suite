"""APEX2-010 acceptance: persona memory search & semantic recall helper."""
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.memory_recall import (
    RecallHit, SemanticRecall, TOKEN, tokenize,
)
from apex.personas_v2.memory_store import PersonaMemoryStore


class MemoryRecallTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store = PersonaMemoryStore(Path(self._tmp.name) / "mem.db")
        self.now = time.time()
        self.store.add_memory("ada", "Design a SQLite schema with WAL mode for the ledger",
                              importance=0.8, created_at=self.now)
        self.store.add_memory("ada", "The authentication flow should rotate session tokens",
                              importance=0.7, created_at=self.now - 3600)
        self.store.add_memory("ada", "Chocolate cake recipe with buttercream frosting",
                              importance=0.2, created_at=self.now)
        self.store.add_memory("ada", "Deploying containers requires matching docker images",
                              importance=0.5, created_at=self.now - 86400 * 20)
        self.store.add_memory("rex", "SQLite schema migrations need a version table",
                              importance=0.9, created_at=self.now)
        self.recall = SemanticRecall(self.store)

    def tearDown(self):
        self._tmp.cleanup()

    def test_tokenize_drops_stopwords_and_stems(self):
        tokens = tokenize("The schemas are migrating with containers and the design")
        self.assertIn("schema", tokens)
        self.assertIn("migrat", tokens)
        self.assertIn("container", tokens)
        self.assertIn("design", tokens)
        self.assertNotIn("the", tokens)
        self.assertNotIn("are", tokens)
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("a an the to of"), [])

    def test_relevant_memory_ranks_first(self):
        hits = self.recall.recall("ada", "sqlite schema migration", limit=3, now=self.now)
        self.assertTrue(hits)
        self.assertIsInstance(hits[0], RecallHit)
        self.assertIn("SQLite schema", hits[0].content)
        self.assertGreater(hits[0].semantic, 0.0)
        self.assertGreater(hits[0].score, 0.0)

    def test_persona_isolation(self):
        hits = self.recall.recall("ada", "sqlite schema migrations version table", limit=10, now=self.now)
        self.assertTrue(all(h.persona_id == "ada" for h in hits))
        self.assertTrue(all("version table" not in h.content for h in hits))
        rex_hits = self.recall.recall("rex", "sqlite schema migrations", limit=3, now=self.now)
        self.assertTrue(rex_hits)
        self.assertIn("version table", rex_hits[0].content)

    def test_irrelevant_query_returns_empty_by_default(self):
        self.assertEqual(self.recall.recall("ada", "quantum entanglement", limit=5, now=self.now), [])
        self.assertEqual(self.recall.recall("ada", "   ", limit=5, now=self.now), [])
        self.assertEqual(self.recall.recall("ghost", "sqlite", limit=5, now=self.now), [])
        # include_irrelevant returns everything from that persona
        loose = self.recall.recall("ada", "quantum entanglement", limit=10, include_irrelevant=True, now=self.now)
        self.assertEqual(len(loose), 4)

    def test_limit_and_min_similarity(self):
        one = self.recall.recall("ada", "sqlite schema", limit=1, now=self.now)
        self.assertEqual(len(one), 1)
        all_hits = self.recall.recall("ada", "container docker image deploy", limit=10, now=self.now)
        self.assertTrue(all_hits)
        strict = self.recall.recall("ada", "sqlite schema", limit=10, min_similarity=0.99, now=self.now)
        self.assertEqual(strict, [])

    def test_keyword_exact_phrase_boost(self):
        # exact substring "session tokens" gets keyword==1.0
        hits = self.recall.recall("ada", "session tokens", limit=5, now=self.now)
        self.assertTrue(hits)
        self.assertEqual(hits[0].keyword, 1.0)
        self.assertIn("session tokens", hits[0].content)

    def test_recency_and_importance_influence_score(self):
        fresh = self.store.query_memories("ada", search="SQLite schema")[0]
        stale = self.store.query_memories("ada", search="containers")[0]
        fresh_hit = self.recall.recall("ada", "deploying containers docker", limit=5, now=self.now)[0]
        self.assertIn("containers", fresh_hit.content)
        # same content query gives fresh memory higher recency contribution than 20-day-old one
        self.assertLess(
            self.recall._recency_factor(stale["created_at"], self.now),
            self.recall._recency_factor(fresh["created_at"], self.now),
        )
        weighted = SemanticRecall(self.store, importance_weight=0.5, recency_weight=0.5)
        a = self.recall.recall("ada", "sqlite schema", limit=1, now=self.now)[0]
        b = weighted.recall("ada", "sqlite schema", limit=1, now=self.now)[0]
        self.assertGreater(b.score, a.score)

    def test_search_returns_serializable_dicts(self):
        rows = self.recall.search("ada", "authentication tokens", limit=2, now=self.now)
        self.assertTrue(rows)
        for row in rows:
            self.assertIsInstance(row, dict)
            for key in ("id", "persona_id", "content", "score", "semantic", "keyword"):
                self.assertIn(key, row)
        import json
        json.dumps(rows)  # must be JSON serialisable

    def test_recall_across_cast_keeps_memory_separate(self):
        results = self.recall.recall_across_cast(["ada", "rex"], "sqlite schema", limit_per_persona=2, now=self.now)
        self.assertEqual(set(results.keys()), {"ada", "rex"})
        self.assertTrue(all(h.persona_id == "ada" for h in results["ada"]))
        self.assertTrue(all(h.persona_id == "rex" for h in results["rex"]))

    def test_related_memories_excludes_seed(self):
        hits = self.recall.recall("ada", "sqlite schema", limit=1, now=self.now)
        seed_id = hits[0].id
        related = self.recall.related_memories("ada", seed_id, limit=5)
        self.assertTrue(all(h.id != seed_id for h in related))
        self.assertTrue(all(h.persona_id == "ada" for h in related))
        self.assertEqual(self.recall.related_memories("ada", 999999), [])
        self.assertEqual(self.recall.related_memories("ghost", 1), [])

    def test_summarize_text(self):
        summary = self.recall.summarize("ada", "sqlite schema", limit=2, now=self.now)
        self.assertIn("Recalled", summary)
        self.assertIn("ada", summary)
        self.assertEqual(self.recall.summarize("ghost", "sqlite"), "No memories recalled for ghost.")

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            self.recall.recall("", "q")
        with self.assertRaises(ValueError):
            self.recall.recall("ada", "q", limit=0)
        with self.assertRaises(ValueError):
            self.recall.related_memories("ada", 1, limit=0)
        with self.assertRaises(ValueError):
            SemanticRecall(self.store, recency_half_life_days=0)

    def test_hit_to_dict_rounding(self):
        hit = self.recall.recall("ada", "sqlite", limit=1, now=self.now)[0]
        d = hit.to_dict()
        self.assertEqual(d["id"], hit.id)
        self.assertEqual(d["tags"], [])
        self.assertIsInstance(d["score"], float)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MemoryRecallTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

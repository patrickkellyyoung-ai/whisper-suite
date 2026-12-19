"""Tests for apex/personas_v2/bench_25_personas.py (APEX2-029-R2).

Runs the full 25-persona benchmark against a real SQLite store, plus smaller
variants and a deliberately leaking store to prove the checker can fail.
Run:  python -I apex\\personas_v2\\test_bench_25_personas.py   (prints APEX2-029-R2 PASS)
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.personas_v2 import bench_25_personas as bench  # noqa: E402
from apex.personas_v2.memory_store import PersonaMemoryStore  # noqa: E402


class FullCastBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.report = bench.run_benchmark(str(Path(cls._tmp.name) / "cast25.db"))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_full_cast_is_25_personas_with_40_memories_each(self):
        self.assertEqual(self.report.personas, 25)
        self.assertEqual(self.report.memories_written, 25 * 40)

    def test_no_cross_persona_leakage(self):
        self.assertEqual(self.report.leaks, 0, self.report.failures[:3])

    def test_every_persona_reads_exactly_its_own_count(self):
        self.assertTrue(self.report.counts_ok, self.report.failures[:3])

    def test_shared_keyword_search_returns_only_own_memories(self):
        # Each persona has 40 memories containing the shared keyword and nothing else of others.
        self.assertEqual(self.report.shared_search_hits, 25 * 40)
        self.assertEqual(self.report.shared_search_leaks, 0)

    def test_foreign_private_marker_never_matches(self):
        self.assertEqual(self.report.foreign_marker_hits, 0)

    def test_deleting_one_persona_leaves_others_intact(self):
        self.assertTrue(self.report.delete_isolated, self.report.failures[:3])

    def test_full_run_passes_and_reports_throughput(self):
        self.assertTrue(self.report.passed)
        self.assertGreater(self.report.write_per_s, 0)
        self.assertGreater(self.report.read_per_s, 0)


class SmallVariantTests(unittest.TestCase):
    def test_two_persona_minimum_runs(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            rep = bench.run_benchmark(str(Path(tmp) / "two.db"), personas=2, per_persona=3)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.memories_written, 6)

    def test_single_memory_per_persona(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            rep = bench.run_benchmark(str(Path(tmp) / "one.db"), personas=5, per_persona=1)
        self.assertTrue(rep.passed)

    def test_invalid_sizes_rejected(self):
        with self.assertRaises(ValueError):
            bench.run_benchmark(":memory:", personas=1, per_persona=5)
        with self.assertRaises(ValueError):
            bench.run_benchmark(":memory:", personas=3, per_persona=0)

    def test_persona_ids_are_stable_and_unique(self):
        ids = [bench.persona_id(i) for i in range(25)]
        self.assertEqual(len(set(ids)), 25)
        self.assertEqual(ids[0], "p00")
        self.assertEqual(ids[-1], "p24")

    def test_memory_text_contains_both_markers(self):
        text = bench.memory_text("p07", 3)
        self.assertIn("[p07]", text)
        self.assertIn("private-p07-003", text)
        self.assertIn(bench.SHARED_KEYWORD, text)


class CheckerCanFailTests(unittest.TestCase):
    def test_leaking_store_is_detected(self):
        class LeakyStore(PersonaMemoryStore):
            def query_memories(self, persona_id, search=None, limit=20):
                rows = super().query_memories(persona_id, search=search, limit=limit)
                # Simulate a broken isolation layer: append one foreign row to every read.
                other = "p00" if persona_id != "p00" else "p01"
                foreign = super().query_memories(other, limit=1)
                return rows + foreign

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            original = bench.PersonaMemoryStore
            bench.PersonaMemoryStore = LeakyStore
            try:
                rep = bench.run_benchmark(str(Path(tmp) / "leaky.db"), personas=4, per_persona=3)
            finally:
                bench.PersonaMemoryStore = original
        self.assertFalse(rep.passed)
        self.assertGreater(rep.leaks, 0)

    def test_undercounting_store_is_detected(self):
        class DroppingStore(PersonaMemoryStore):
            def query_memories(self, persona_id, search=None, limit=20):
                return super().query_memories(persona_id, search=search, limit=limit)[:-1]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            original = bench.PersonaMemoryStore
            bench.PersonaMemoryStore = DroppingStore
            try:
                rep = bench.run_benchmark(str(Path(tmp) / "drop.db"), personas=3, per_persona=4)
            finally:
                bench.PersonaMemoryStore = original
        self.assertFalse(rep.counts_ok)
        self.assertFalse(rep.passed)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-029-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for the .wh swarm migration guide generator (WHISP2-113)."""
import hashlib
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import docs_swarm_wh as D  # noqa: E402


class GuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = D.build_guide()

    def test_every_example_appears_with_its_title(self):
        for ex in D.EXAMPLES:
            with self.subTest(slug=ex.slug):
                self.assertIn(f"### {ex.title}", self.guide)

    def test_statuses_reflect_real_runs(self):
        # Each example's status comes from a real native run; the good ones must say PASS.
        self.assertIn("Status: **PASS**", self.guide)
        self.assertIn("Status: **FAIL**", self.guide)
        self.assertIn("2/3 examples passed.", self.guide)

    def test_failing_example_is_reported_as_fail(self):
        section = self.guide.split("### Failing assertion (must not pass)")[1]
        self.assertIn("Status: **FAIL**", section.split("###")[0])

    def test_recorded_sha_matches_the_real_source_bytes(self):
        for ex in D.EXAMPLES:
            with self.subTest(slug=ex.slug):
                expected = hashlib.sha256(ex.source.encode("utf-8")).hexdigest()
                self.assertIn(expected, self.guide)

    def test_contract_section_present(self):
        self.assertIn("# token: NAME_OK", self.guide)
        self.assertIn("## Contract", self.guide)

    def test_build_is_deterministic_for_fixed_examples(self):
        self.assertEqual(D.build_guide(), D.build_guide())

    def test_empty_example_list_rejected(self):
        with self.assertRaises(ValueError):
            D.build_guide(())

    def test_duplicate_slugs_rejected(self):
        ex = D.EXAMPLES[0]
        with self.assertRaises(ValueError):
            D.build_guide((ex, ex))

    def test_pass_token_reported_for_declared_example(self):
        self.assertIn("Pass token: `SWARM_SMOKE_OK`", self.guide)


class MainTests(unittest.TestCase):
    def test_main_writes_file_when_given_a_path(self):
        import tempfile
        with tempfile.TemporaryDirectory(prefix="docs_swarm_wh_") as d:
            out = Path(d) / "guide.md"
            self.assertEqual(D.main([str(out)]), 0)
            text = out.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("# Writing swarm tools in .wh"))
            self.assertIn("2/3 examples passed.", text)


def main() -> int:
    import unittest as ut
    suite = ut.TestSuite()
    for case in (GuideTests, MainTests):
        suite.addTests(ut.defaultTestLoader.loadTestsFromTestCase(case))
    result = ut.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("DOCS_SWARM_WH_OK: swarm .wh migration guide verified")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

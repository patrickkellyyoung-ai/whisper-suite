"""APEX2-020 acceptance: per-persona latency & token usage attribution ledger."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.usage_ledger import (
    SCHEMA_VERSION, TOKEN, UsageLedger, UsageLedgerError, estimate_tokens,
)


class UsageLedgerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.ledger = UsageLedger(Path(self._tmp.name) / "usage.db")

    def tearDown(self):
        self._tmp.cleanup()

    def seed(self, now=None):
        now = now or time.time()
        self.ledger.record("ada", 120, 80, 2000.0, first_token_ms=250.0,
                           model="qwen-9b", turn_id="t1", session_id="s1", created_at=now)
        self.ledger.record("ada", 100, 50, 1000.0, first_token_ms=100.0,
                           model="qwen-9b", turn_id="t1", session_id="s1", created_at=now)
        self.ledger.record("rex", 60, 40, 800.0, first_token_ms=120.0,
                           model="qwen-4b", turn_id="t2", session_id="s1", created_at=now)

    def test_schema_initialises_wal_and_version(self):
        self.assertEqual(self.ledger.schema_version(), SCHEMA_VERSION)
        conn = self.ledger._connect()
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(str(mode).lower(), "wal")

    def test_estimate_tokens(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertGreater(estimate_tokens("hello world"), 0)
        self.assertGreaterEqual(estimate_tokens("a" * 400), 100)

    def test_record_and_fields_attribution(self):
        ev = self.ledger.record("ada", 120, 80, 2000.0, first_token_ms=250.0,
                                model="qwen-9b", turn_id="t1", session_id="s1",
                                metadata={"phase": "answer"})
        self.assertEqual(ev["persona_id"], "ada")
        self.assertEqual(ev["prompt_tokens"], 120)
        self.assertEqual(ev["completion_tokens"], 80)
        self.assertEqual(ev["total_tokens"], 200)
        self.assertEqual(ev["latency_ms"], 2000.0)
        self.assertEqual(ev["first_token_ms"], 250.0)
        self.assertAlmostEqual(ev["tokens_per_sec"], 40.0, places=3)
        self.assertEqual(ev["model"], "qwen-9b")
        self.assertEqual(ev["metadata"], {"phase": "answer"})
        self.assertTrue(ev["ok"])

    def test_record_from_text_uses_estimate(self):
        ev = self.ledger.record_from_text("tess", "Review this patch please",
                                          "Looks good to me", latency_ms=300.0,
                                          turn_id="t3")
        self.assertEqual(ev["prompt_tokens"], estimate_tokens("Review this patch please"))
        self.assertEqual(ev["completion_tokens"], estimate_tokens("Looks good to me"))
        self.assertEqual(ev["turn_id"], "t3")

    def test_persona_summary_totals_and_percentiles(self):
        self.seed()
        ada = self.ledger.persona_summary("ada")
        self.assertEqual(ada["persona_id"], "ada")
        self.assertEqual(ada["requests"], 2)
        self.assertEqual(ada["prompt_tokens"], 220)
        self.assertEqual(ada["completion_tokens"], 130)
        self.assertEqual(ada["total_tokens"], 350)
        self.assertEqual(ada["avg_latency_ms"], 1500.0)
        self.assertEqual(ada["p50_latency_ms"], 1500.0)
        self.assertAlmostEqual(ada["p95_latency_ms"], 1950.0, places=1)
        self.assertEqual(ada["avg_ttft_ms"], 175.0)
        self.assertEqual(ada["total_latency_ms"], 3000.0)
        self.assertEqual(ada["models"], {"qwen-9b": 2})
        self.assertEqual(ada["failures"], 0)
        self.assertAlmostEqual(ada["tokens_per_sec"], 130 / 3.0, places=2)

    def test_empty_persona_summary(self):
        empty = self.ledger.persona_summary("nobody")
        self.assertEqual(empty["requests"], 0)
        self.assertEqual(empty["total_tokens"], 0)
        self.assertEqual(empty["avg_latency_ms"], 0.0)
        self.assertIsNone(empty["avg_ttft_ms"])
        self.assertEqual(empty["models"], {})

    def test_attribution_report_order(self):
        self.seed()
        self.ledger.record("tess", 500, 100, 5000.0, session_id="s1")
        report = self.ledger.attribution_report()
        self.assertEqual([r["persona_id"] for r in report], ["tess", "ada", "rex"])
        self.assertEqual(report[0]["total_tokens"], 600)
        self.assertEqual(len(self.ledger.attribution_report(session_id="other")), 0)

    def test_session_summary_and_totals(self):
        self.seed()
        self.ledger.record("tess", 10, 5, 100.0, session_id="s2")
        s1 = self.ledger.session_summary("s1")
        self.assertEqual(s1["session_id"], "s1")
        self.assertEqual(s1["requests"], 3)
        self.assertEqual(s1["prompt_tokens"], 280)
        self.assertEqual(s1["completion_tokens"], 170)
        totals = self.ledger.totals()
        self.assertEqual(totals["personas"], 3)
        self.assertEqual(totals["requests"], 4)
        self.assertEqual(totals["total_tokens"], 465)

    def test_recent_filtering_and_turn_breakdown(self):
        self.seed()
        self.assertEqual(len(self.ledger.recent()), 3)
        self.assertEqual(len(self.ledger.recent(persona_id="ada")), 2)
        self.assertEqual(len(self.ledger.recent(session_id="s1")), 3)
        self.assertEqual(len(self.ledger.recent(limit=1)), 1)
        turn = self.ledger.turn_breakdown("t1")
        self.assertEqual(len(turn), 2)
        self.assertTrue(all(e["turn_id"] == "t1" for e in turn))
        self.assertEqual(self.ledger.turn_breakdown("missing"), [])

    def test_timed_context_records_success_and_failure(self):
        with self.ledger.timed("mira", model="qwen-4b", session_id="s2",
                               turn_id="tt") as call:
            call["prompt_tokens"] = 10
            call["completion_tokens"] = 5
            call["first_token_ms"] = 0.0
        summary = self.ledger.persona_summary("mira")
        self.assertEqual(summary["requests"], 1)
        self.assertEqual(summary["total_tokens"], 15)
        self.assertEqual(summary["failures"], 0)

        with self.assertRaises(RuntimeError):
            with self.ledger.timed("mira", session_id="s2"):
                raise RuntimeError("upstream 500")
        latest = self.ledger.recent(persona_id="mira")[0]
        self.assertFalse(latest["ok"])
        self.assertIn("upstream 500", latest["error"])
        self.assertEqual(self.ledger.persona_summary("mira")["failures"], 1)

    def test_since_filter(self):
        old = time.time() - 3600
        self.seed(now=old)
        self.ledger.record("ada", 1, 1, 10.0, created_at=time.time())
        recent = self.ledger.persona_summary("ada", since=time.time() - 60)
        self.assertEqual(recent["requests"], 1)
        self.assertEqual(recent["total_tokens"], 2)

    def test_delete_persona_and_export_json(self):
        self.seed()
        exported = json.loads(self.ledger.export_json(session_id="s1"))
        self.assertEqual(exported["schema_version"], SCHEMA_VERSION)
        self.assertEqual(len(exported["events"]), 3)
        self.assertEqual(exported["totals"]["requests"], 3)
        self.assertEqual(self.ledger.delete_persona("ada"), 2)
        self.assertEqual(self.ledger.persona_summary("ada")["requests"], 0)
        self.assertEqual(self.ledger.totals()["requests"], 1)

    def test_validation_errors(self):
        for bad in (
            lambda: self.ledger.record("", 1, 1, 10.0),
            lambda: self.ledger.record("ada", -1, 1, 10.0),
            lambda: self.ledger.record("ada", 1, -1, 10.0),
            lambda: self.ledger.record("ada", 1, 1, -5.0),
            lambda: self.ledger.record("ada", 1, 1, 100.0, first_token_ms=200.0),
            lambda: self.ledger.record("ada", 1, 1, 100.0, first_token_ms=-1.0),
            lambda: self.ledger.persona_summary(""),
            lambda: self.ledger.session_summary(""),
            lambda: self.ledger.turn_breakdown(""),
            lambda: self.ledger.recent(limit=0),
            lambda: self.ledger.get(999999),
            lambda: self.ledger.delete_persona(""),
        ):
            with self.assertRaises(UsageLedgerError):
                bad()


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(UsageLedgerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

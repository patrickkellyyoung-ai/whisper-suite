"""Tests for apex/mcp_client/pillar2_smoke.py (APEX2-065-R2).

Run:  python -I apex\\mcp_client\\test_pillar2_smoke.py   (prints APEX2-065-R2 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.mcp_client import pillar2_smoke as p2  # noqa: E402


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = p2.run_smoke()

    def test_colliding_bare_names_are_all_namespaced(self):
        self.assertEqual(
            self.report["collisions"],
            ["files__read", "files__search", "notes__read", "notes__search"],
        )

    def test_search_on_each_server_returns_only_its_own_hits(self):
        self.assertTrue(self.report["notes_search"].ok)
        self.assertEqual(self.report["notes_search"].text, "alpha,gamma")
        self.assertEqual(self.report["files_search"].text, "noon-plan.txt")

    def test_read_returns_server_content(self):
        self.assertEqual(self.report["notes_read"].text, "meeting moved to noon")

    def test_tool_exception_becomes_structured_tool_error(self):
        res = self.report["files_read"]
        self.assertFalse(res.ok)
        self.assertEqual(res.kind, "tool_error")
        self.assertIn("PermissionError", res.message)
        self.assertIn("read-protected", res.message)

    def test_tool_with_no_match_is_tool_error(self):
        self.assertEqual(self.report["missing"].kind, "tool_error")
        self.assertIn("no notes match", self.report["missing"].message)

    def test_unregistered_exposed_name_never_reaches_a_server(self):
        self.assertEqual(self.report["unknown"].kind, "unknown_tool")


class NotificationStreamTests(unittest.TestCase):
    def test_progress_from_server_reaches_handler_monotonically(self):
        report = p2.run_smoke()
        self.assertGreater(report["progress_events"], 0)
        self.assertTrue(report["progress_fractions_monotonic"])

    def test_each_notes_search_emits_one_progress_per_document(self):
        dispatcher, _resolver, servers, handler = p2.build_stack()
        seen = []
        handler.on_progress(seen.append)
        dispatcher.dispatch("notes__search", {"query": "noon"})
        self.assertEqual(len(seen), 3)  # alpha, beta, gamma
        self.assertEqual(seen[-1].progress, 3.0)
        self.assertEqual(seen[-1].total, 3.0)
        self.assertIn("scanning gamma", seen[-1].message)


class RoutingAndIsolationTests(unittest.TestCase):
    def test_each_call_goes_to_exactly_one_server(self):
        dispatcher, _resolver, servers, _handler = p2.build_stack()
        dispatcher.dispatch("files__search", {"pattern": "txt"})
        self.assertEqual(len(servers["files"].notifications_sent), 1)
        self.assertEqual(servers["notes"].notifications_sent, [])

    def test_server_side_jsonrpc_error_surfaces_as_rpc_error(self):
        dispatcher, resolver, servers, _handler = p2.build_stack()
        # Hide a tool from the server while the resolver still advertises it.
        servers["notes"]._tools.pop("read")
        res = dispatcher.dispatch("notes__read", {"id": "alpha"})
        self.assertEqual(res.kind, "rpc_error")
        self.assertEqual(res.code, -32601)

    def test_request_id_round_trips_through_router(self):
        dispatcher, _resolver, _servers, _handler = p2.build_stack()
        first = dispatcher.dispatch("notes__read", {"id": "alpha"})
        second = dispatcher.dispatch("notes__read", {"id": "alpha"})
        self.assertEqual(second.request_id, first.request_id + 1)
        self.assertTrue(first.ok and second.ok)

    def test_fresh_stacks_do_not_share_state(self):
        d1, _r1, s1, _h1 = p2.build_stack()
        d1.dispatch("notes__search", {"query": "noon"})
        d2, _r2, s2, _h2 = p2.build_stack()
        self.assertEqual(s2["notes"].notifications_sent, [])


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-065-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

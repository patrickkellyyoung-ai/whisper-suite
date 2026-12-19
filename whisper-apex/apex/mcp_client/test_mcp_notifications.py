"""Tests for apex/mcp_client/mcp_notifications.py (APEX2-062-R2).

Run:  python -I apex\\mcp_client\\test_mcp_notifications.py   (prints APEX2-062-R2 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.mcp_client.mcp_notifications import (  # noqa: E402
    LOG_LEVELS,
    MESSAGE,
    PROGRESS,
    NotificationError,
    NotificationHandler,
)


def progress(token, value, total=None, message=None):
    params = {"progressToken": token, "progress": value}
    if total is not None:
        params["total"] = total
    if message is not None:
        params["message"] = message
    return {"jsonrpc": "2.0", "method": PROGRESS, "params": params}


def log(level, data, logger=None):
    params = {"level": level, "data": data}
    if logger is not None:
        params["logger"] = logger
    return {"jsonrpc": "2.0", "method": MESSAGE, "params": params}


class ProgressTests(unittest.TestCase):
    def test_progress_event_delivered_with_fraction(self):
        h = NotificationHandler()
        got = []
        h.on_progress(got.append)
        self.assertEqual(h.handle(progress("tok", 3, total=4, message="step")), "progress")
        ev = got[0]
        self.assertEqual(ev.token, "tok")
        self.assertEqual(ev.message, "step")
        self.assertAlmostEqual(ev.fraction, 0.75)

    def test_fraction_is_none_without_positive_total(self):
        h = NotificationHandler()
        got = []
        h.on_progress(got.append)
        h.handle(progress("t", 5))
        h.handle(progress("u", 5, total=0))
        self.assertIsNone(got[0].fraction)
        self.assertIsNone(got[1].fraction)

    def test_fraction_is_capped_at_one(self):
        h = NotificationHandler()
        got = []
        h.on_progress(got.append)
        h.handle(progress("t", 12, total=10))
        self.assertEqual(got[0].fraction, 1.0)

    def test_regressing_progress_is_dropped_per_token(self):
        h = NotificationHandler()
        got = []
        h.on_progress(got.append)
        h.handle(progress("a", 5))
        self.assertEqual(h.handle(progress("a", 3)), "dropped")
        self.assertEqual(h.handle(progress("b", 1)), "progress")  # separate token
        self.assertEqual([e.progress for e in got], [5.0, 1.0])
        self.assertEqual(h.stats.progress_regressions_dropped, 1)

    def test_equal_progress_is_not_a_regression(self):
        h = NotificationHandler()
        self.assertEqual(h.handle(progress("a", 2)), "progress")
        self.assertEqual(h.handle(progress("a", 2)), "progress")

    def test_malformed_progress_is_ignored(self):
        h = NotificationHandler()
        bad = [
            {"jsonrpc": "2.0", "method": PROGRESS, "params": {"progress": 1}},  # no token
            {"jsonrpc": "2.0", "method": PROGRESS, "params": {"progressToken": "t", "progress": "x"}},
            {"jsonrpc": "2.0", "method": PROGRESS, "params": {"progressToken": "t", "progress": True}},
        ]
        for msg in bad:
            self.assertEqual(h.handle(msg), "ignored")
        self.assertEqual(h.stats.ignored, 3)


class LogTests(unittest.TestCase):
    def test_log_at_or_above_threshold_delivered(self):
        h = NotificationHandler(min_level="warning")
        got = []
        h.on_log(got.append)
        self.assertEqual(h.handle(log("error", "disk", logger="fs")), "log")
        self.assertEqual(got[0].level, "error")
        self.assertEqual(got[0].logger, "fs")
        self.assertEqual(got[0].data, "disk")

    def test_log_below_threshold_filtered(self):
        h = NotificationHandler(min_level="warning")
        got = []
        h.on_log(got.append)
        self.assertEqual(h.handle(log("info", "chatty")), "dropped")
        self.assertEqual(got, [])
        self.assertEqual(h.stats.logs_below_threshold, 1)

    def test_threshold_boundary_is_inclusive(self):
        h = NotificationHandler(min_level="notice")
        self.assertEqual(h.handle(log("notice", "x")), "log")
        self.assertEqual(h.handle(log("debug", "x")), "dropped")

    def test_unknown_level_is_ignored_not_delivered(self):
        h = NotificationHandler()
        self.assertEqual(h.handle(log("fatal", "x")), "ignored")
        self.assertEqual(h.handle(log(None, "x")), "ignored")

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(NotificationError):
            NotificationHandler(min_level="verbose")

    def test_all_rfc5424_levels_are_accepted_at_debug_threshold(self):
        h = NotificationHandler(min_level="debug")
        for level in LOG_LEVELS:
            self.assertEqual(h.handle(log(level, level)), "log", level)


class RoutingTests(unittest.TestCase):
    def test_requests_and_responses_are_not_notifications(self):
        h = NotificationHandler()
        self.assertEqual(h.handle({"jsonrpc": "2.0", "id": 4, "result": {}}), "ignored")
        self.assertEqual(
            h.handle({"jsonrpc": "2.0", "id": 5, "method": PROGRESS,
                      "params": {"progressToken": "t", "progress": 1}}),
            "ignored",
        )

    def test_unknown_method_and_non_dict_are_ignored(self):
        h = NotificationHandler()
        self.assertEqual(h.handle({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}), "ignored")
        self.assertEqual(h.handle("not a dict"), "ignored")
        self.assertEqual(h.stats.ignored, 2)

    def test_failing_subscriber_does_not_block_others(self):
        h = NotificationHandler()
        got = []

        def broken(_event):
            raise RuntimeError("listener bug")

        h.on_log(broken)
        h.on_log(got.append)
        self.assertEqual(h.handle(log("error", "x")), "log")
        self.assertEqual(len(got), 1)
        self.assertEqual(len(h.stats.subscriber_errors), 1)
        self.assertIn("listener bug", h.stats.subscriber_errors[0])

    def test_stats_count_each_outcome(self):
        h = NotificationHandler(min_level="error")
        h.handle(progress("t", 1))
        h.handle(progress("t", 0))  # regression
        h.handle(log("error", "e"))
        h.handle(log("info", "i"))  # filtered
        self.assertEqual(h.stats.progress_delivered, 1)
        self.assertEqual(h.stats.progress_regressions_dropped, 1)
        self.assertEqual(h.stats.logs_delivered, 1)
        self.assertEqual(h.stats.logs_below_threshold, 1)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-062-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

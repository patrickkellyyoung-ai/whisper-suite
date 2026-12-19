"""Tests for apex/multimodal/auto_recovery.py (APEX2-103-R2).

Run:  python -I apex\\multimodal\\test_auto_recovery.py   (prints APEX2-103-R2 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.multimodal import auto_recovery as ar  # noqa: E402


class Recorder:
    def __init__(self):
        self.sleeps = []

    def sleep(self, s):
        self.sleeps.append(s)


def flaky(failures, exc=TimeoutError("slow"), value="ok"):
    state = {"n": 0}

    def action():
        state["n"] += 1
        if state["n"] <= failures:
            raise exc
        return value
    action.state = state
    return action


def run(steps, policy=None):
    rec = Recorder()
    report = ar.run_plan(steps, policy=policy, sleep=rec.sleep, clock=lambda: 0.0)
    return report, rec


class BackoffTests(unittest.TestCase):
    def test_exponential_schedule_is_exact(self):
        p = ar.Policy(base_backoff_s=0.5, max_backoff_s=100)
        self.assertEqual([ar.backoff_for(n, p) for n in (1, 2, 3, 4)], [0.5, 1.0, 2.0, 4.0])

    def test_backoff_is_capped(self):
        p = ar.Policy(base_backoff_s=1, max_backoff_s=5)
        self.assertEqual(ar.backoff_for(10, p), 5)

    def test_retries_sleep_on_the_schedule(self):
        report, rec = run([ar.Step("net", flaky(2), max_attempts=3)],
                          policy=ar.Policy(base_backoff_s=1, max_backoff_s=10))
        self.assertTrue(report.success)
        self.assertEqual(rec.sleeps, [1.0, 2.0])


class RetryClassificationTests(unittest.TestCase):
    def test_transient_failure_recovers_within_attempts(self):
        report, _ = run([ar.Step("s", flaky(1), max_attempts=2)])
        self.assertTrue(report.success)
        self.assertEqual([a.outcome for a in report.log], ["transient", "ok"])

    def test_permanent_error_escalates_without_retry(self):
        action = flaky(5, exc=ValueError("bad config"))
        report, rec = run([ar.Step("cfg", action, max_attempts=5)])
        self.assertFalse(report.success)
        self.assertEqual(action.state["n"], 1)
        self.assertEqual(report.log[-1].outcome, "permanent")
        self.assertEqual(rec.sleeps, [])

    def test_connection_and_os_errors_are_transient(self):
        for exc in (ConnectionError("reset"), OSError("disk busy")):
            report, _ = run([ar.Step("io", flaky(1, exc=exc), max_attempts=2)])
            self.assertTrue(report.success, repr(exc))

    def test_exhausted_step_stops_plan_and_names_failure(self):
        second_calls = {"n": 0}

        def second():
            second_calls["n"] += 1
            return "never"

        report, _ = run([
            ar.Step("first", flaky(99), max_attempts=2),
            ar.Step("second", second),
        ])
        self.assertFalse(report.success)
        self.assertEqual(report.failed_step, "first")
        self.assertEqual(second_calls["n"], 0)
        self.assertEqual(report.attempts_used, 2)

    def test_last_attempt_does_not_sleep(self):
        report, rec = run([ar.Step("x", flaky(99), max_attempts=3)])
        self.assertEqual(len(rec.sleeps), 2)  # sleeps between attempts only


class HealingTests(unittest.TestCase):
    def test_heal_runs_before_retry_and_receives_the_error(self):
        healed = []
        action = flaky(1, exc=ConnectionError("server down"))
        step = ar.Step("srv", action, heal=lambda exc: healed.append(str(exc)), max_attempts=2)
        report, _ = run([step])
        self.assertTrue(report.success)
        self.assertEqual(healed, ["server down"])

    def test_failed_heal_is_recorded_and_retry_still_happens(self):
        def bad_heal(exc):
            raise RuntimeError("restart refused")

        step = ar.Step("srv", flaky(1), heal=bad_heal, max_attempts=2)
        report, _ = run([step])
        self.assertTrue(report.success)
        self.assertTrue(any("heal failed" in a.detail for a in report.log))

    def test_heal_not_called_after_final_attempt(self):
        healed = []
        step = ar.Step("srv", flaky(99), heal=lambda e: healed.append(1), max_attempts=2)
        report, _ = run([step])
        self.assertFalse(report.success)
        self.assertEqual(len(healed), 1)  # only between attempts 1 and 2


class BudgetTests(unittest.TestCase):
    def test_global_attempt_budget_stops_the_plan(self):
        report, _ = run(
            [ar.Step("a", flaky(99), max_attempts=10)],
            policy=ar.Policy(total_attempt_budget=3),
        )
        self.assertFalse(report.success)
        self.assertEqual(report.log[-1].outcome, "budget")

    def test_wall_clock_budget_stops_the_plan(self):
        ticks = iter([0.0, 0.0, 5.0, 5.0, 5.0, 5.0])
        rec = Recorder()
        report = ar.run_plan(
            [ar.Step("a", flaky(99), max_attempts=10)],
            policy=ar.Policy(wall_budget_s=2.0),
            sleep=rec.sleep,
            clock=lambda: next(ticks),
        )
        self.assertFalse(report.success)
        self.assertEqual(report.log[-1].outcome, "budget")


class PlanValidationTests(unittest.TestCase):
    def test_empty_plan_rejected(self):
        with self.assertRaises(ar.RecoveryError):
            ar.run_plan([])

    def test_duplicate_step_names_rejected(self):
        with self.assertRaises(ar.RecoveryError):
            ar.run_plan([ar.Step("a", lambda: 1), ar.Step("a", lambda: 2)])

    def test_zero_attempts_rejected(self):
        with self.assertRaises(ar.RecoveryError):
            ar.run_plan([ar.Step("a", lambda: 1, max_attempts=0)])


class HappyPathTests(unittest.TestCase):
    def test_multi_step_plan_collects_every_result_in_order(self):
        report, _ = run([
            ar.Step("load", lambda: "weights"),
            ar.Step("warm", lambda: "kernels"),
            ar.Step("serve", lambda: "port-8080"),
        ])
        self.assertTrue(report.success)
        self.assertEqual(list(report.results), ["load", "warm", "serve"])
        self.assertEqual(report.results["serve"], "port-8080")
        self.assertIsNone(report.failed_step)

    def test_later_step_recovers_after_earlier_success(self):
        report, _ = run([
            ar.Step("load", lambda: "w"),
            ar.Step("serve", flaky(1), max_attempts=2),
        ])
        self.assertTrue(report.success)
        self.assertEqual(report.attempts_used, 3)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-103-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

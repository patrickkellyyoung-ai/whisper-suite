"""Fallback router failure-injection suite (APEX2-087-R2).

Exercises apex/atlas_v3/fallback_router.py with injected faults on each tier:
hangs (timeout), exceptions, flaky-then-recovering backends, and total outage.
Run:  python -I apex\\atlas_v3\\test_fallback.py   (prints APEX2-087-R2 PASS)
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.atlas_v3 import fallback_router as fr  # noqa: E402

FAST = 0.15  # tier timeout used for injected hangs
HANG = 1.0   # how long an injected hang sleeps (always > FAST)


def ok(tag):
    return lambda prompt: f"{tag}:{prompt}"


def boom(message="injected failure"):
    def fail(_prompt):
        raise RuntimeError(message)
    return fail


def hang(release: threading.Event, value="late"):
    def slow(_prompt):
        release.wait(HANG)
        return value
    return slow


def flaky(failures: int, tag: str):
    """Fails the first ``failures`` calls, then answers."""
    state = {"n": 0}

    def call(prompt):
        state["n"] += 1
        if state["n"] <= failures:
            raise ConnectionError(f"{tag} dropped call {state['n']}")
        return f"{tag}:{prompt}"
    call.state = state
    return call


class FaultTestCase(unittest.TestCase):
    def setUp(self):
        self.release = threading.Event()
        self.routers = []

    def tearDown(self):
        self.release.set()
        for r in self.routers:
            r.close()

    def router(self, atlas, ollama, cloud, cloud_enabled=False, timeouts=None):
        t = timeouts or {fr.TIER_ATLAS: FAST, fr.TIER_OLLAMA: FAST, fr.TIER_CLOUD: FAST}
        r = fr.FallbackRouter(
            backends={fr.TIER_ATLAS: atlas, fr.TIER_OLLAMA: ollama, fr.TIER_CLOUD: cloud},
            timeouts=t,
            cloud_enabled=cloud_enabled,
        )
        self.routers.append(r)
        return r


class HangInjectionTests(FaultTestCase):
    def test_hanging_atlas_falls_back_to_ollama_within_bounded_time(self):
        r = self.router(hang(self.release), ok("ollama"), ok("cloud"))
        start = time.monotonic()
        res = r.route("p")
        elapsed = time.monotonic() - start
        self.assertEqual(res.tier, fr.TIER_OLLAMA)
        self.assertEqual(res.value, "ollama:p")
        self.assertLess(elapsed, HANG)  # did not wait for the hung tier
        self.assertEqual(res.attempts[0].outcome, fr.OUTCOME_TIMEOUT)
        self.assertIn("over", res.attempts[0].detail)

    def test_late_result_from_abandoned_tier_is_discarded(self):
        r = self.router(hang(self.release, value="stale"), ok("ollama"), ok("cloud"))
        res = r.route("q")  # atlas overruns FAST, so the router abandons it
        self.assertEqual(res.tier, fr.TIER_OLLAMA)
        self.release.set()  # now the abandoned atlas call finishes with "stale"
        time.sleep(0.05)
        self.assertEqual(res.value, "ollama:q")
        self.assertEqual(res.tier, fr.TIER_OLLAMA)
        self.assertNotIn("stale", str(res.value))

    def test_hang_on_every_local_tier_then_cloud_answers_when_enabled(self):
        r = self.router(hang(self.release), hang(self.release), ok("cloud"), cloud_enabled=True)
        res = r.route("z")
        self.assertEqual(res.tier, fr.TIER_CLOUD)
        self.assertEqual([a.outcome for a in res.attempts],
                         [fr.OUTCOME_TIMEOUT, fr.OUTCOME_TIMEOUT, fr.OUTCOME_OK])


class ExceptionInjectionTests(FaultTestCase):
    def test_atlas_exception_moves_to_ollama_and_records_error(self):
        r = self.router(boom("gpu oom"), ok("ollama"), ok("cloud"))
        res = r.route("p")
        self.assertEqual(res.tier, fr.TIER_OLLAMA)
        self.assertEqual(res.attempts[0].outcome, fr.OUTCOME_ERROR)
        self.assertEqual(res.attempts[0].detail, "RuntimeError: gpu oom")

    def test_error_is_not_mistaken_for_timeout(self):
        r = self.router(boom(), boom(), ok("cloud"), cloud_enabled=True)
        res = r.route("p")
        self.assertEqual([a.outcome for a in res.attempts[:2]],
                         [fr.OUTCOME_ERROR, fr.OUTCOME_ERROR])

    def test_total_outage_raises_with_every_attempt_recorded(self):
        r = self.router(boom("a"), boom("o"), boom("c"), cloud_enabled=True)
        with self.assertRaises(fr.RouterError) as ctx:
            r.route("p")
        err = ctx.exception
        self.assertEqual(err.code, fr.ERR_ALL_FAILED)
        self.assertEqual([a.tier for a in err.attempts], list(fr.TIER_ORDER))
        self.assertEqual({a.outcome for a in err.attempts}, {fr.OUTCOME_ERROR})

    def test_mixed_timeout_and_error_outage(self):
        r = self.router(hang(self.release), boom("x"), boom("y"), cloud_enabled=True)
        with self.assertRaises(fr.RouterError) as ctx:
            r.route("p")
        outcomes = [a.outcome for a in ctx.exception.attempts]
        self.assertEqual(outcomes, [fr.OUTCOME_TIMEOUT, fr.OUTCOME_ERROR, fr.OUTCOME_ERROR])


class FlakyRecoveryTests(FaultTestCase):
    def test_flaky_atlas_recovers_on_retry_call(self):
        atlas = flaky(failures=1, tag="atlas")
        r = self.router(atlas, ok("ollama"), ok("cloud"))
        first = r.route("p")
        second = r.route("p")
        self.assertEqual(first.tier, fr.TIER_OLLAMA)
        self.assertEqual(second.tier, fr.TIER_ATLAS)
        self.assertEqual(atlas.state["n"], 2)

    def test_intermittent_failures_never_leak_past_the_router(self):
        ollama = flaky(failures=3, tag="ollama")
        r = self.router(boom(), ollama, ok("cloud"), cloud_enabled=True)
        tiers = []
        for _ in range(3):
            try:
                tiers.append(r.route("p").tier)
            except fr.RouterError:
                tiers.append("none")
        self.assertEqual(tiers, ["cloud", "cloud", "cloud"])


class CloudPrivacyTests(FaultTestCase):
    def test_cloud_skipped_by_default_even_if_everything_local_fails(self):
        cloud_calls = []

        def cloud(p):
            cloud_calls.append(p)
            return "cloud"

        r = self.router(boom(), boom(), cloud)
        with self.assertRaises(fr.RouterError) as ctx:
            r.route("secret")
        self.assertEqual(cloud_calls, [])
        self.assertEqual(ctx.exception.attempts[-1].outcome, fr.OUTCOME_SKIPPED)

    def test_enable_cloud_at_runtime_opens_the_tier(self):
        r = self.router(boom(), boom(), ok("cloud"))
        with self.assertRaises(fr.RouterError):
            r.route("p")
        r.enable_cloud(True)
        self.assertEqual(r.route("p").tier, fr.TIER_CLOUD)
        r.enable_cloud(False)
        with self.assertRaises(fr.RouterError):
            r.route("p")


class RoutingControlTests(FaultTestCase):
    def test_custom_tier_subset_is_respected(self):
        atlas_calls = []

        def atlas(p):
            atlas_calls.append(p)
            return "atlas"

        r = self.router(atlas, ok("ollama"), ok("cloud"), cloud_enabled=True)
        res = r.route("p", tiers=(fr.TIER_OLLAMA,))
        self.assertEqual(res.tier, fr.TIER_OLLAMA)
        self.assertEqual(atlas_calls, [])

    def test_unknown_tier_in_request_is_a_value_error(self):
        r = self.router(ok("a"), ok("o"), ok("c"))
        with self.assertRaises(ValueError):
            r.route("p", tiers=("mystery",))

    def test_constructor_requires_every_tier_and_positive_timeouts(self):
        backends = {fr.TIER_ATLAS: ok("a"), fr.TIER_OLLAMA: ok("o"), fr.TIER_CLOUD: ok("c")}
        with self.assertRaises(ValueError):
            fr.FallbackRouter(backends, {fr.TIER_ATLAS: 1, fr.TIER_OLLAMA: 1})
        with self.assertRaises(ValueError):
            fr.FallbackRouter(backends, {fr.TIER_ATLAS: 0, fr.TIER_OLLAMA: 1, fr.TIER_CLOUD: 1})

    def test_healthy_first_tier_records_single_ok_attempt(self):
        r = self.router(ok("a"), ok("o"), ok("c"))
        res = r.route("p")
        self.assertEqual(res.tier, fr.TIER_ATLAS)
        self.assertEqual(len(res.attempts), 1)
        self.assertEqual(res.attempts[0].outcome, fr.OUTCOME_OK)
        self.assertGreaterEqual(res.attempts[0].elapsed_s, 0.0)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-087-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

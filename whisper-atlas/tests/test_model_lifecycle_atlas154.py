"""ATLAS-154 tests. Run: python tests/test_model_lifecycle_atlas154.py  (prints "ATLAS-154 PASS")."""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.engine.lifecycle import (  # noqa: E402
    ALLOWED_TRANSITIONS, InvalidTransitionError, ModelLifecycle, ModelNotReadyError, ModelState)
from atlas.errors import AtlasError  # noqa: E402

S = ModelState


class Lifecycle(unittest.TestCase):
    def test_happy_path(self):
        lc = ModelLifecycle()
        self.assertEqual(lc.state("m"), S.UNLOADED)
        lc.begin_load("m"); self.assertEqual(lc.state("m"), S.LOADING)
        lc.mark_ready("m"); self.assertEqual(lc.state("m"), S.READY)
        lc.require_ready("m")
        lc.begin_unload("m"); self.assertEqual(lc.state("m"), S.UNLOADING)
        lc.mark_unloaded("m"); self.assertEqual(lc.state("m"), S.UNLOADED)
        self.assertEqual(lc.known_models(), [])
        self.assertEqual([(r.old, r.new) for r in lc.history("m")],
                         [(S.UNLOADED, S.LOADING), (S.LOADING, S.READY), (S.READY, S.UNLOADING), (S.UNLOADING, S.UNLOADED)])

    def test_every_invalid_transition_rejected_and_state_unchanged(self):
        # exhaustive: drive a model into each state, try every non-allowed target
        paths = {S.UNLOADED: [], S.LOADING: ["begin_load"], S.READY: ["begin_load", "mark_ready"],
                 S.FAILED: ["begin_load", ("mark_failed", "boom")], S.UNLOADING: ["begin_load", "mark_ready", "begin_unload"]}
        checked = 0
        for state, steps in paths.items():
            for target in S:
                if target in ALLOWED_TRANSITIONS[state]:
                    continue
                lc = ModelLifecycle()
                for st in steps:
                    name, *args = st if isinstance(st, tuple) else (st,)
                    getattr(lc, name)("m", *args)
                self.assertEqual(lc.state("m"), state)
                with self.assertRaises(InvalidTransitionError) as cm:
                    lc.transition("m", target)
                self.assertEqual((cm.exception.current, cm.exception.target), (state, target))
                self.assertEqual(lc.state("m"), state)
                checked += 1
        self.assertEqual(checked, 25 - sum(len(v) for v in ALLOWED_TRANSITIONS.values()))

    def test_failure_records_reason_and_allows_retry(self):
        lc = ModelLifecycle()
        lc.begin_load("m"); lc.mark_failed("m", "OOM")
        self.assertEqual(lc.state("m"), S.FAILED)
        self.assertEqual(lc.failure_reason("m"), "OOM")
        with self.assertRaises(ModelNotReadyError):
            lc.require_ready("m")
        lc.begin_load("m")  # retry
        self.assertIsNone(lc.failure_reason("m"))
        lc.mark_ready("m")
        self.assertEqual(lc.state("m"), S.READY)

    def test_failed_can_be_cleaned_up(self):
        lc = ModelLifecycle()
        lc.begin_load("m"); lc.mark_failed("m", "x"); lc.begin_unload("m"); lc.mark_unloaded("m")
        self.assertEqual(lc.state("m"), S.UNLOADED)

    def test_unload_failure_goes_to_failed(self):
        lc = ModelLifecycle()
        lc.begin_load("m"); lc.mark_ready("m"); lc.begin_unload("m"); lc.mark_failed("m", "free() failed")
        self.assertEqual(lc.failure_reason("m"), "free() failed")

    def test_models_are_independent(self):
        lc = ModelLifecycle()
        lc.begin_load("a"); lc.begin_load("b"); lc.mark_ready("b")
        self.assertEqual((lc.state("a"), lc.state("b")), (S.LOADING, S.READY))
        self.assertEqual(lc.models_in(S.READY), ["b"])
        self.assertEqual(lc.known_models(), ["a", "b"])

    def test_error_is_typed_atlas_error(self):
        lc = ModelLifecycle()
        with self.assertRaises(AtlasError) as cm:
            lc.mark_ready("m")
        self.assertEqual((cm.exception.code, cm.exception.subsystem), ("INVALID_TRANSITION", "LIFECYCLE"))
        with self.assertRaises(AtlasError) as cm:
            lc.require_ready("m")
        self.assertEqual(cm.exception.code, "MODEL_NOT_READY")

    def test_bad_inputs(self):
        lc = ModelLifecycle()
        for bad in ("", None, 5):
            with self.assertRaises(ValueError):
                lc.begin_load(bad)
        with self.assertRaises(ValueError):
            lc.transition("m", "NOT_A_STATE")

    def test_can_transition(self):
        lc = ModelLifecycle()
        self.assertTrue(lc.can_transition("m", S.LOADING))
        self.assertFalse(lc.can_transition("m", S.READY))

    def test_listener_called_per_transition_outside_lock(self):
        lc = ModelLifecycle(); seen = []
        lc.add_listener(lambda r: seen.append((r.model_id, r.new, lc.state(r.model_id))))  # re-enters lifecycle
        lc.begin_load("m"); lc.mark_ready("m")
        self.assertEqual(seen, [("m", S.LOADING, S.LOADING), ("m", S.READY, S.READY)])

    def test_concurrent_load_has_exactly_one_winner(self):
        lc = ModelLifecycle(); wins, losses = [], []
        barrier = threading.Barrier(16)

        def worker(i):
            barrier.wait()
            try:
                lc.begin_load("m"); wins.append(i)
            except InvalidTransitionError:
                losses.append(i)
        ts = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual((len(wins), len(losses)), (1, 15))
        self.assertEqual(len(lc.history("m")), 1)

    def test_concurrent_many_models_consistent(self):
        lc = ModelLifecycle()

        def cycle(i):
            m = f"m{i}"
            for _ in range(50):
                lc.begin_load(m); lc.mark_ready(m); lc.begin_unload(m); lc.mark_unloaded(m)
        ts = [threading.Thread(target=cycle, args=(i,)) for i in range(8)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual(lc.known_models(), [])
        self.assertEqual(len(lc.history()), 8 * 50 * 4)


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if res.wasSuccessful():
        print(f"ATLAS-154 PASS ({res.testsRun} tests)")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

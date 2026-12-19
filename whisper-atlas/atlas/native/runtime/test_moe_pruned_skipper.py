"""Tests for the pruned-expert dead-slot skipper with per-layer expert counts."""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import moe_pruned_skipper as M  # noqa: E402
from pruned_moe_loader import FORMAT_TAG, load_index  # noqa: E402


def _index(expert_count, used, layers):
    return load_index({
        "format": FORMAT_TAG,
        "expert_count": expert_count,
        "expert_used_count": used,
        "layers": {str(k): v for k, v in layers.items()},
    })


def _skipper():
    # Layer 0: 8 experts, keeps {0,2,5,7}.  Layer 1: 6 experts, keeps {0,1,2,3,4,5} (all).
    return M.DeadSlotSkipper({
        0: _index(8, 2, {0: [0, 2, 5, 7]}),
        1: _index(6, 2, {1: [0, 1, 2, 3, 4, 5]}),
    })


class PlanTests(unittest.TestCase):
    def test_pruned_expert_slot_is_dead(self):
        sk = _skipper()
        idx = np.array([[1, 2]])  # expert 1 is pruned in layer 0
        w = np.array([[0.7, 0.3]], dtype=np.float32)
        plan = sk.plan(0, idx, w)
        self.assertEqual(plan.dead_slots, 1)
        self.assertEqual(plan.live_slots, 1)
        self.assertEqual(plan.original_ids.tolist(), [2])

    def test_compact_ids_follow_layer_numbering(self):
        sk = _skipper()
        idx = np.array([[5, 7], [0, 2]])
        w = np.full((2, 2), 0.5, dtype=np.float32)
        plan = sk.plan(0, idx, w)
        # layer 0 kept [0,2,5,7] -> compact 0,1,2,3
        self.assertEqual(plan.compact_ids.tolist(), [2, 3, 0, 1])

    def test_surviving_weights_renormalised_per_token(self):
        sk = _skipper()
        idx = np.array([[1, 2], [0, 5]])  # token 0 keeps only expert 2
        w = np.array([[0.6, 0.4], [0.5, 0.5]], dtype=np.float32)
        plan = sk.plan(0, idx, w)
        totals = np.bincount(plan.tokens, weights=plan.weights, minlength=2)
        self.assertTrue(np.allclose(totals, [1.0, 1.0], atol=1e-6))

    def test_token_with_no_live_slot_produces_no_work(self):
        sk = _skipper()
        idx = np.array([[1, 3], [0, 2]])  # token 0 has only pruned experts
        w = np.full((2, 2), 0.5, dtype=np.float32)
        plan = sk.plan(0, idx, w)
        self.assertNotIn(0, plan.tokens.tolist())
        self.assertEqual(plan.live_slots, 2)

    def test_sentinel_and_out_of_range_are_dead(self):
        sk = _skipper()
        idx = np.array([[-1, 9], [0, 2]])
        w = np.full((2, 2), 0.5, dtype=np.float32)
        plan = sk.plan(0, idx, w)
        self.assertEqual(plan.dead_slots, 2)
        self.assertEqual(plan.live_slots, 2)

    def test_kept_ratio(self):
        sk = _skipper()
        plan = sk.plan(0, np.array([[1, 2]]), np.array([[0.5, 0.5]], np.float32))
        self.assertAlmostEqual(plan.kept_ratio, 0.5)

    def test_variable_expert_counts_per_layer(self):
        sk = _skipper()
        self.assertEqual(sk.expert_count(0), 8)
        self.assertEqual(sk.expert_count(1), 6)
        self.assertEqual(sk.kept_count(0), 4)
        self.assertEqual(sk.kept_count(1), 6)

    def test_same_ids_are_handled_per_layer(self):
        sk = _skipper()
        idx = np.array([[3]])  # pruned in layer 0, kept in layer 1
        w = np.array([[1.0]], np.float32)
        self.assertEqual(sk.plan(0, idx, w).live_slots, 0)
        self.assertEqual(sk.plan(1, idx, w).live_slots, 1)

    def test_all_live_is_unchanged_weights(self):
        sk = _skipper()
        idx = np.array([[0, 2], [5, 7]])
        w = np.array([[0.25, 0.75], [0.4, 0.6]], np.float32)
        plan = sk.plan(0, idx, w)
        self.assertEqual(plan.dead_slots, 0)
        self.assertTrue(np.allclose(plan.weights, w.reshape(-1), atol=1e-6))

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            _skipper().plan(0, np.zeros((2, 2), np.int64), np.zeros((2, 3), np.float32))

    def test_unknown_layer_rejected(self):
        with self.assertRaises(KeyError):
            _skipper().plan(9, np.zeros((1, 1), np.int64), np.zeros((1, 1), np.float32))

    def test_empty_skipper_rejected(self):
        with self.assertRaises(ValueError):
            M.DeadSlotSkipper({})

    def test_from_files_loads_indices(self):
        import json
        import shutil
        import tempfile

        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "l0.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"format": FORMAT_TAG, "expert_count": 4, "expert_used_count": 1,
                           "layers": {"0": [1, 3]}}, fh)
            sk = M.DeadSlotSkipper.from_files({0: path})
            self.assertEqual(sk.kept_count(0), 2)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    import unittest as U

    suite = U.defaultTestLoader.loadTestsFromTestCase(PlanTests)
    result = U.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("MOE_PRUNED_SKIPPER_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

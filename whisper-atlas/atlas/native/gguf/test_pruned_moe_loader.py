"""Tests for the pruned-MoE sparse expert index loader and kept-only routing."""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pruned_moe_loader as P  # noqa: E402


def _doc(**over):
    base = {
        "format": P.FORMAT_TAG,
        "expert_count": 8,
        "expert_used_count": 2,
        "layers": {"0": [0, 2, 5, 7], "1": [1, 2, 3, 4, 6, 7]},
    }
    base.update(over)
    return base


class LoadValidationTests(unittest.TestCase):
    def test_loads_mapping(self):
        idx = P.load_index(_doc())
        self.assertEqual(idx.layers, [0, 1])
        self.assertEqual(idx.kept(0), (0, 2, 5, 7))

    def test_loads_from_json_file(self):
        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "index.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(_doc(), fh)
            self.assertEqual(P.load_index(path).kept(1), (1, 2, 3, 4, 6, 7))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_wrong_format_tag_rejected(self):
        with self.assertRaises(P.PruneIndexError):
            P.load_index(_doc(format="other/9"))

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(P.PruneIndexError):
            P.load_index(_doc(layers={"0": [1, 1, 2]}))

    def test_unsorted_ids_rejected(self):
        with self.assertRaises(P.PruneIndexError):
            P.load_index(_doc(layers={"0": [3, 1, 2]}))

    def test_out_of_range_id_rejected(self):
        with self.assertRaises(P.PruneIndexError):
            P.load_index(_doc(layers={"0": [0, 1, 8]}))

    def test_too_few_kept_for_topk_rejected(self):
        with self.assertRaises(P.PruneIndexError):
            P.load_index(_doc(layers={"0": [4]}))

    def test_used_greater_than_count_rejected(self):
        with self.assertRaises(P.PruneIndexError):
            P.load_index(_doc(expert_used_count=9))

    def test_missing_field_rejected(self):
        doc = _doc()
        del doc["expert_count"]
        with self.assertRaises(P.PruneIndexError):
            P.load_index(doc)

    def test_non_integer_expert_id_rejected(self):
        with self.assertRaises(P.PruneIndexError):
            P.load_index(_doc(layers={"0": ["x", 2]}))


class RemapTests(unittest.TestCase):
    def test_remap_gives_compact_slots_and_minus_one_for_pruned(self):
        idx = P.load_index(_doc())
        r = idx.remap(0)
        self.assertEqual(r.tolist(), [0, -1, 1, -1, -1, 2, -1, 3])

    def test_remap_is_a_copy(self):
        idx = P.load_index(_doc())
        idx.remap(0)[:] = 99
        self.assertEqual(idx.remap(0)[0], 0)

    def test_unknown_layer_rejected(self):
        with self.assertRaises(P.PruneIndexError):
            P.load_index(_doc()).remap(5)


class RoutingTests(unittest.TestCase):
    def test_pruned_experts_never_selected(self):
        idx = P.load_index(_doc())
        rng = np.random.default_rng(0)
        logits = rng.standard_normal((200, 8)).astype(np.float32)
        ids, _ = idx.route(0, logits)
        kept = set(idx.kept(0))
        self.assertTrue(set(np.unique(ids).tolist()) <= kept)

    def test_selects_highest_kept_logits(self):
        idx = P.load_index(_doc())
        logits = np.zeros((1, 8), dtype=np.float32)
        logits[0, 0] = 100.0  # layer 0 keeps expert 0, so it is the top kept choice
        logits[0, 5] = 3.0
        logits[0, 7] = 2.0
        ids, _ = idx.route(0, logits)
        self.assertEqual(ids[0].tolist(), [0, 5])

    def test_weights_sum_to_one_and_match_softmax(self):
        idx = P.load_index(_doc())
        logits = np.zeros((1, 8), dtype=np.float32)
        logits[0, 2] = 1.0
        logits[0, 7] = 0.0
        logits[0, 5] = 0.5
        ids, w = idx.route(0, logits)
        self.assertEqual(ids[0].tolist(), [2, 5])
        expected = np.exp([1.0, 0.5]) / np.exp([1.0, 0.5]).sum()
        self.assertTrue(np.allclose(w[0], expected, atol=1e-6))
        self.assertAlmostEqual(float(w.sum(axis=1)[0]), 1.0, places=6)

    def test_matches_brute_force_on_random_inputs(self):
        idx = P.load_index(_doc())
        rng = np.random.default_rng(42)
        logits = rng.standard_normal((50, 8)).astype(np.float32)
        ids, w = idx.route(1, logits)
        kept = list(idx.kept(1))
        for t in range(50):
            cand = sorted(kept, key=lambda e: -logits[t, e])[:2]
            self.assertEqual(sorted(ids[t].tolist()), sorted(cand))
            vals = np.array([logits[t, e] for e in ids[t]])
            ref = np.exp(vals - vals.max())
            ref = ref / ref.sum()
            self.assertTrue(np.allclose(w[t][np.argsort(ids[t])], ref[np.argsort(ids[t])], atol=1e-5))

    def test_wrong_logit_shape_rejected(self):
        with self.assertRaises(ValueError):
            P.load_index(_doc()).route(0, np.zeros((2, 7), dtype=np.float32))


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2)
    ok = result.result.wasSuccessful()
    if ok:
        print("PRUNED_MOE_TESTS: PASS")
    sys.exit(0 if ok else 1)

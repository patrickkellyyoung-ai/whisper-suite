import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from atlas.native.text.sampler_penalties import PenaltyError, apply_penalties  # noqa: E402


class RepetitionPenaltyTests(unittest.TestCase):
    def test_positive_logit_is_divided(self):
        out = apply_penalties([4.0, 1.0], [0], repeat_penalty=2.0, last_n=-1)
        self.assertAlmostEqual(out[0], 2.0)
        self.assertEqual(out[1], 1.0)

    def test_negative_logit_is_multiplied(self):
        out = apply_penalties([-3.0, 1.0], [0], repeat_penalty=2.0, last_n=-1)
        self.assertAlmostEqual(out[0], -6.0)

    def test_zero_logit_treated_as_nonpositive(self):
        out = apply_penalties([0.0, 1.0], [0], repeat_penalty=2.0, last_n=-1)
        self.assertEqual(out[0], 0.0)

    def test_repeat_penalty_one_is_noop(self):
        logits = [1.5, -2.0, 0.25]
        self.assertEqual(apply_penalties(logits, [0, 1, 2], repeat_penalty=1.0, last_n=-1), logits)


class FrequencyPresenceTests(unittest.TestCase):
    def test_frequency_scales_with_count(self):
        out = apply_penalties([5.0, 5.0], [0, 0, 0], frequency_penalty=0.5, last_n=-1)
        self.assertAlmostEqual(out[0], 3.5)
        self.assertEqual(out[1], 5.0)

    def test_presence_applies_once_regardless_of_count(self):
        once = apply_penalties([5.0], [0], presence_penalty=1.0, last_n=-1)
        many = apply_penalties([5.0], [0, 0, 0, 0], presence_penalty=1.0, last_n=-1)
        self.assertAlmostEqual(once[0], 4.0)
        self.assertAlmostEqual(many[0], 4.0)

    def test_zero_frequency_and_presence_is_noop(self):
        logits = [1.0, 2.0]
        self.assertEqual(apply_penalties(logits, [0, 1, 1], last_n=-1), logits)


class WindowTests(unittest.TestCase):
    def test_last_n_limits_window(self):
        # token 0 only appears in the oldest history entry, outside a window of 2
        out = apply_penalties([4.0, 4.0], [0, 1, 1], repeat_penalty=2.0, last_n=2)
        self.assertEqual(out[0], 4.0)
        self.assertAlmostEqual(out[1], 2.0)

    def test_last_n_zero_disables_penalties(self):
        logits = [4.0, 4.0]
        self.assertEqual(apply_penalties(logits, [0, 1], repeat_penalty=9.0, last_n=0), logits)

    def test_empty_history_is_noop(self):
        logits = [4.0, -4.0]
        self.assertEqual(apply_penalties(logits, [], repeat_penalty=2.0, frequency_penalty=1.0), logits)

    def test_combined_example_matches_hand_computation(self):
        logits = [2.0, -1.0, 0.5, 3.0]
        got = apply_penalties(logits, [3, 3, 1], repeat_penalty=2.0,
                              frequency_penalty=0.5, presence_penalty=0.25, last_n=-1)
        self.assertAlmostEqual(got[3], 0.25)
        self.assertAlmostEqual(got[1], -2.75)
        self.assertEqual(got[0], 2.0)
        self.assertEqual(got[2], 0.5)


class InputHandlingTests(unittest.TestCase):
    def test_input_not_mutated(self):
        logits = [4.0, 4.0]
        apply_penalties(logits, [0], repeat_penalty=2.0, last_n=-1)
        self.assertEqual(logits, [4.0, 4.0])

    def test_out_of_vocab_token_rejected(self):
        with self.assertRaises(PenaltyError):
            apply_penalties([1.0, 2.0], [5], repeat_penalty=1.1, last_n=-1)

    def test_nan_logit_rejected(self):
        with self.assertRaises(PenaltyError):
            apply_penalties([float("nan"), 1.0], [], repeat_penalty=1.1)

    def test_nonpositive_repeat_penalty_rejected(self):
        with self.assertRaises(PenaltyError):
            apply_penalties([1.0], [0], repeat_penalty=0.0)

    def test_empty_logits_rejected(self):
        with self.assertRaises(PenaltyError):
            apply_penalties([], [])

    def test_result_is_finite_for_large_inputs(self):
        out = apply_penalties([1e30, -1e30], [0, 1] * 50, repeat_penalty=1.3,
                              frequency_penalty=0.1, presence_penalty=0.1, last_n=-1)
        self.assertTrue(all(math.isfinite(x) for x in out))


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-096-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

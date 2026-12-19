"""Verify filter math and identical support on NumPy and actual CUDA."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.native.text.sampler_core import numpy_probabilities, sample, tensor_probabilities


class SamplerCoreTests(unittest.TestCase):
    def test_exact_temperature_top_k_top_p_and_min_p(self):
        logits = np.log(np.array([1.0, 9.0, 4.0, 1.0]))
        np.testing.assert_allclose(numpy_probabilities(logits, temperature=2), [1/7, 3/7, 2/7, 1/7])
        np.testing.assert_allclose(numpy_probabilities(logits, top_k=2, top_p=0.8), [0, 9/13, 4/13, 0])
        np.testing.assert_array_equal(numpy_probabilities(logits, top_k=2, top_p=0.5), [0, 1, 0, 0])
        np.testing.assert_allclose(numpy_probabilities(logits, min_p=0.4), [0, 9/13, 4/13, 0])

    def test_greedy_ties_masks_and_bad_inputs(self):
        logits = np.array([3.0, -np.inf, 3.0, 3.0])
        np.testing.assert_array_equal(numpy_probabilities(logits, temperature=0), [1, 0, 0, 0])
        np.testing.assert_array_equal(numpy_probabilities(logits, top_k=2), [0.5, 0, 0.5, 0])
        for invalid in (np.array([]), np.array([np.nan, 0]), np.array([-np.inf, -np.inf])):
            with self.subTest(values=invalid), self.assertRaises(ValueError):
                numpy_probabilities(invalid)
        with self.assertRaises(ValueError):
            numpy_probabilities(logits, top_p=0)

    def test_seeded_cpu_draws_are_reproducible_and_exclude_filtered_ids(self):
        logits = np.array([0.0, 3.0, 2.0, 3.0])
        draws = [sample(logits, seed=seed, top_k=2) for seed in range(24)]
        self.assertEqual(set(draws), {1, 3})
        self.assertEqual(draws, [sample(logits, seed=seed, top_k=2) for seed in range(24)])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required for GPU parity")
    def test_gpu_keeps_probabilities_on_device_and_matches_numpy(self):
        logits = np.random.default_rng(413).normal(size=16384)
        logits[:10] = -np.inf
        gpu = torch.as_tensor(logits, dtype=torch.float64, device="cuda")
        for options in ({}, {"temperature": 0.85, "top_k": 97, "top_p": 0.8, "min_p": 0.1},
                        {"temperature": 0.0}, {"temperature": 1e-250, "top_p": 0.95}):
            with self.subTest(**options):
                expected = numpy_probabilities(logits, **options)
                actual = tensor_probabilities(gpu, **options)
                self.assertEqual(actual.device, gpu.device)
                np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=1e-13)
                token = sample(gpu, seed=91, **options)
                self.assertGreater(expected[token], 0.0)
                self.assertEqual(sample(gpu, seed=91, **options), token)

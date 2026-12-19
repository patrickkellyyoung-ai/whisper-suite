"""Verify Mirostat feedback, truncation, and per-generation state."""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.engine.generator import GenerationConfig, StreamingGenerator, _GoldenModelBackend
from atlas.native.text.sampler_mirostat import MirostatV2
from atlas.native.text.seeded_rng import SeededSampler


class MirostatTests(unittest.TestCase):
    def test_exact_feedback_on_uniform_two_token_distribution(self):
        sampler = MirostatV2(tau=0.75, eta=0.2)
        self.assertEqual(sampler.sample([0.0, 0.0], temperature=1, rng=SeededSampler(0)), 1)
        self.assertEqual(sampler.last_surprise, 1.0)
        self.assertAlmostEqual(sampler.mu, 1.45)

    def test_truncation_renormalizes_and_feedback_can_raise_threshold(self):
        sampler = MirostatV2(tau=0.5, eta=0.2)
        token = sampler.sample([0.0, math.log(3), -math.inf], temperature=1,
                               rng=SimpleNamespace(random=lambda: 0.99))
        self.assertEqual(token, 1)
        self.assertEqual(sampler.last_surprise, 0.0)
        self.assertAlmostEqual(sampler.mu, 1.1)

    def test_keeps_top_token_when_all_candidates_exceed_cutoff(self):
        sampler = MirostatV2(tau=0.01)
        self.assertEqual(sampler.sample([1000, 1000, -math.inf], temperature=1, rng=SeededSampler(0)), 0)
        self.assertAlmostEqual(sampler.mu, 0.021)
        for logits in ([], [math.nan], [-math.inf, -math.inf]):
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                sampler.sample(logits, temperature=1, rng=SeededSampler(0))
        with self.assertRaises(ValueError):
            sampler.sample([1], temperature=0, rng=SeededSampler(0))

    def test_opt_in_native_generation_replays_and_keeps_default_greedy(self):
        cfg = GenerationConfig(max_new_tokens=8, temperature=10, seed=4, mirostat_tau=3)
        generator = StreamingGenerator(_GoldenModelBackend())
        initial = [part.token_id for part in generator.generate([1], cfg)]
        self.assertEqual(initial, [part.token_id for part in generator.generate([1], cfg)])
        self.assertEqual([part.token_id for part in generator.generate([1], GenerationConfig(max_new_tokens=3))],
                         [2, 3, 4])
        ordinary = GenerationConfig(max_new_tokens=8, temperature=10, seed=4)
        self.assertNotEqual(initial, [part.token_id for part in generator.generate([1], ordinary)])

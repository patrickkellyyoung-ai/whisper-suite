"""Verify deterministic categorical sampling and native generation replay."""
import math
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.engine.generator import GenerationConfig, StreamingGenerator, _GoldenModelBackend
from atlas.native.text.seeded_rng import SeededSampler, categorical_sample


class SeededRngTests(unittest.TestCase):
    def test_seeded_choices_match_known_probability_intervals(self):
        rng = SeededSampler(0)
        logits = [0.0, 0.0, math.log(2)]
        self.assertEqual([rng.sample(logits, 1.0) for _ in range(5)], [2, 2, 1, 1, 2])

    def test_fork_replays_current_position_without_sharing_state(self):
        sampler = SeededSampler(17)
        sampler.random()
        fork = sampler.fork()
        global_state = random.getstate()
        sampler_values = [sampler.random() for _ in range(10)]
        self.assertEqual(random.getstate(), global_state)
        self.assertEqual(sampler_values, [fork.random() for _ in range(10)])
        self.assertNotEqual(sampler_values, [SeededSampler(17).random()] * 10)

    def test_zero_draw_does_not_select_mask_and_invalid_weights_fail(self):
        self.assertEqual(categorical_sample([-math.inf, 1000, -1000], 1, SimpleNamespace(random=lambda: 0)), 1)
        for logits in ([], [-math.inf], [math.inf, 0.0], [math.nan, 0.0]):
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                SeededSampler(0).sample(logits, 1.0)
        with self.assertRaises(ValueError):
            SeededSampler(0).sample([0.0], math.nan)

    def test_native_generator_replays_identical_tokens_and_text(self):
        def replay(seed):
            config = GenerationConfig(max_new_tokens=8, temperature=10, seed=seed)
            return [(token.token_id, token.text)
                    for token in StreamingGenerator(_GoldenModelBackend()).generate([1], config)]

        state = random.getstate()
        first = replay(120)
        self.assertEqual(len(first), 8)
        self.assertNotEqual(first, replay(121))
        self.assertEqual(first, replay(120))
        self.assertEqual(random.getstate(), state)

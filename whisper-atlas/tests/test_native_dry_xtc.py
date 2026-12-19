"""Verify DRY against an independent suffix scan and XTC probability masking."""
import math
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.engine.generator import GenerationConfig, StreamingGenerator
from atlas.native.text.sampler_dry_xtc import apply_dry, apply_xtc


class DryXtcTests(unittest.TestCase):
    def test_phrase_penalty_uses_longest_suffix_for_each_continuation(self):
        scores = [2.0] * 8
        history = [1, 2, 3, 5, 2, 3, 6, 1, 2, 3]
        result = apply_dry(scores, history, multiplier=1, base=2)
        self.assertEqual(result, [2, 2, 2, 2, 2, 0, 1, 2])
        self.assertEqual(scores, [2] * 8)
        self.assertEqual(apply_dry(scores, history, multiplier=1, breakers={2}), scores)

    def test_linear_matcher_agrees_with_naive_overlapping_suffix_scan(self):
        rng = random.Random(971)
        for size in range(50):
            history = [rng.randrange(4) for _ in range(size)]
            lengths = {}
            for end in range(1, size):
                continuation = history[end]
                for length in range(2, end + 1):
                    if history[end-length:end] == history[-length:]:
                        lengths[continuation] = max(lengths.get(continuation, 0), length)
            expected = [-0.5 * 2 ** (lengths[token] - 2) if token in lengths else 0 for token in range(4)]
            self.assertEqual(apply_dry([0] * 4, history, multiplier=0.5, base=2), expected)

    def test_xtc_keeps_the_least_likely_top_candidate_and_tail(self):
        values = [math.log(p) for p in (0.50, 0.30, 0.15, 0.05)]
        draw = SimpleNamespace(random=lambda: 0.1)
        self.assertEqual(apply_xtc(values, probability=0.2, threshold=0.14, temperature=1, rng=draw),
                         [-math.inf, -math.inf, values[2], values[3]])
        self.assertEqual(apply_xtc(values, probability=0.05, threshold=0.14, temperature=1, rng=draw), values)
        self.assertEqual(apply_xtc(values, probability=1, threshold=0.49, temperature=1, rng=draw), values)

    def test_native_generator_only_changes_repetitive_decode_when_opted_in(self):
        backend = SimpleNamespace(prefill=lambda _: [0.0, 3.0], decode_step=lambda _: [0.0, 3.0],
                                  token_to_bytes=lambda token: str(token).encode())
        generator = StreamingGenerator(backend)
        plain = list(generator.generate([0], GenerationConfig(max_new_tokens=5)))
        dry = list(generator.generate([0], GenerationConfig(max_new_tokens=5, dry_multiplier=4)))
        self.assertEqual("".join(token.text for token in plain), "11111")
        self.assertEqual("".join(token.text for token in dry), "11101")

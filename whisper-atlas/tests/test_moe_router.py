import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.moe.config import MoEConfig
from atlas.moe.router import MoERouter, route_experts


def reference(row, config, bias=None):
    if config.routing_func == "softmax":
        exponentials = [math.exp(x - max(row)) for x in row]
        scores = [x / math.fsum(exponentials) for x in exponentials]
    else:
        scores = [1 / (1 + math.exp(-x)) for x in row]
    correction = bias if bias is not None else [0] * len(row)
    selection = [x + b for x, b in zip(scores, correction)]
    allowed = list(range(len(row)))
    if config.n_group > 1:
        group_scores = []
        for g in range(config.n_group):
            group = selection[g * config.experts_per_group:(g + 1) * config.experts_per_group]
            group_scores.append(max(group) if bias is None else sum(sorted(group, reverse=True)[:2]))
        groups = sorted(range(config.n_group), key=lambda g: (-group_scores[g], g))[:config.topk_group]
        allowed = [i for i in allowed if i // config.experts_per_group in groups]
    indices = sorted(allowed, key=lambda i: (-selection[i], i))[:config.top_k]
    weights = [scores[i] for i in indices]
    if config.norm_topk_prob:
        denominator = math.fsum(weights)
        weights = [x / denominator for x in weights]
    return indices, [x * config.routed_scale for x in weights]


class MoERouterTests(unittest.TestCase):
    def test_reference_softmax_sigmoid_bias_and_normalization(self):
        rows = [[-1.2, 0.0, 1.7, -0.8, 2.5, 0.3], [0.3, 0.1, -0.2, 0.9, 0.7, -0.6]]
        bias = [0.0, 0.2, -0.7, 0.8, -0.6, 0.1]
        for scoring in ("softmax", "sigmoid"):
            for normalize in (False, True):
                for correction in (None, bias):
                    with self.subTest(scoring=scoring, norm=normalize, bias=correction):
                        config = MoEConfig(6, 3, routing_func=scoring,
                                           norm_topk_prob=normalize, routed_scale=1.5)
                        indices, weights = route_experts(
                            torch.tensor(rows), config,
                            None if correction is None else torch.tensor(correction))
                        for r, row in enumerate(rows):
                            ids, expected = reference(row, config, correction)
                            self.assertEqual(indices[r].tolist(), ids)
                            torch.testing.assert_close(weights[r], torch.tensor(expected),
                                                       atol=1e-6, rtol=0)

    def test_bias_selects_expert_but_does_not_add_to_weight(self):
        config = MoEConfig(3, 1, routing_func="sigmoid", norm_topk_prob=False)
        ids, weights = route_experts(torch.tensor([4.0, 1.0, -2.0]), config,
                                     torch.tensor([0.0, 0.0, 2.0]))
        self.assertEqual(ids.tolist(), [2])
        self.assertAlmostEqual(weights.item(), 1 / (1 + math.exp(2)), places=6)

    def test_group_limited_reference_and_ties(self):
        rows = [[1.0, 0.0, 3.0, 2.0, -1.0, 0.5], [0.0] * 6]
        for bias in (None, [0.0, 0.2, -0.7, 0.8, -0.6, 0.1]):
            config = MoEConfig(6, 2, n_group=3, topk_group=1, routing_func="sigmoid")
            ids, weights = route_experts(torch.tensor(rows), config,
                                         None if bias is None else torch.tensor(bias))
            for i, row in enumerate(rows):
                expected_ids, expected_weights = reference(row, config, bias)
                self.assertEqual(ids[i].tolist(), expected_ids)
                torch.testing.assert_close(weights[i], torch.tensor(expected_weights), atol=1e-6, rtol=0)
        ids, weights = MoERouter(MoEConfig(4, 2))(torch.zeros(2, 3, 4))
        self.assertEqual(ids.shape, (2, 3, 2))
        self.assertEqual(ids[0, 0].tolist(), [0, 1])
        self.assertTrue(torch.equal(weights, torch.full((2, 3, 2), 0.5)))

    def test_extreme_values_and_low_precision(self):
        for mode in ("softmax", "sigmoid"):
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                config = MoEConfig(3, 2, routing_func=mode)
                ids, weights = route_experts(torch.tensor([-1000.0, -1001.0, -999.0], dtype=dtype),
                                             config)
                self.assertTrue(torch.isfinite(weights).all())
                self.assertAlmostEqual(weights.sum().item(), 1.0, places=6)
                self.assertEqual(weights.dtype, torch.float64 if dtype == torch.float64 else torch.float32)
                if dtype != torch.bfloat16:
                    self.assertEqual(ids.tolist(), [2, 0])
        config = MoEConfig(3, 2)
        ids, weights = route_experts(torch.tensor([1000.0, -1000.0, -1001.0]), config,
                                     torch.tensor([-3.0, 2.0, 1.0]))
        self.assertEqual(ids.tolist(), [1, 2])
        torch.testing.assert_close(weights, torch.softmax(torch.tensor([0.0, -1.0]), -1),
                                   atol=1e-6, rtol=0)

    def test_gradients_and_empty_batch(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
        _, weights = route_experts(logits, MoEConfig(3, 2))
        weights[0, 0].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        ids, weights = route_experts(torch.empty(0, 3), MoEConfig(3, 2))
        self.assertEqual(ids.shape, (0, 2))
        self.assertEqual(weights.shape, (0, 2))

    def test_invalid_inputs_are_explicit(self):
        config = MoEConfig(3, 2)
        invalid = [torch.ones(2), torch.tensor([1.0, float("nan"), 3.0]),
                   torch.tensor([1.0, float("inf"), 3.0])]
        for logits in invalid:
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                route_experts(logits, config)
        with self.assertRaises(TypeError):
            route_experts(torch.tensor([1, 2, 3]), config)
        for bias in (torch.ones(1, 3), torch.tensor([1.0, float("nan"), 0.0])):
            with self.assertRaises(ValueError):
                route_experts(torch.ones(3), config, bias)

    def test_cuda_matches_cpu_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; CPU routing reference tests still run")
        logits = torch.tensor([[0.3, 1.1, -0.2, 0.7], [0.0, 0.0, 0.0, 0.0]])
        bias = torch.tensor([0.1, -0.1, 0.2, 0.0])
        config = MoEConfig(4, 2, routing_func="sigmoid")
        expected_ids, expected_weights = route_experts(logits, config, bias)
        ids, weights = route_experts(logits.cuda(), config, bias.cuda())
        self.assertTrue(torch.equal(ids.cpu(), expected_ids))
        torch.testing.assert_close(weights.cpu(), expected_weights, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()

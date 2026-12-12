import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.moe.config import MoEConfig
from atlas.moe.dispatch import dispatch_tokens, group_tokens, scatter_outputs
from atlas.moe.router import route_experts


def naive(hidden, indices, weights, experts):
    flat = hidden.reshape(-1, hidden.shape[-1])
    ids = indices.reshape(flat.shape[0], -1)
    gates = weights.reshape_as(ids)
    rows = []
    for token in range(flat.shape[0]):
        outputs = [experts[ids[token, slot].item()](flat[token:token + 1])[0] * gates[token, slot]
                   for slot in range(ids.shape[-1])]
        rows.append(torch.stack(outputs).sum(0))
    return torch.stack(rows).reshape_as(hidden)


class MoEDispatchTests(unittest.TestCase):
    def data(self, device="cpu"):
        generator = torch.Generator().manual_seed(91)
        hidden = torch.randn(2, 5, 8, generator=generator, device="cpu").to(device)
        logits = torch.randn(2, 5, 4, generator=generator).to(device)
        indices, weights = route_experts(logits, MoEConfig(4, 2))
        experts = [torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.SiLU(),
                                       torch.nn.Linear(12, 8)).to(device) for _ in range(4)]
        return hidden, indices, weights, experts

    def test_real_ffns_match_naive_per_token(self):
        hidden, indices, weights, experts = self.data()
        actual = dispatch_tokens(hidden, indices, weights, experts)
        expected = naive(hidden, indices, weights, experts)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)

    def test_grouping_batches_once_and_scatter_roundtrip(self):
        hidden = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        indices = torch.tensor([[2, 0], [0, 1], [2, 0], [1, 0]])
        weights = torch.tensor([[0.3, 0.7], [0.4, 0.6], [0.5, 0.5], [0.8, 0.2]])
        packed = group_tokens(hidden, indices, weights, 4)
        self.assertEqual(packed.offsets.tolist(), [0, 4, 6, 8, 8])
        self.assertEqual(packed.token_indices.tolist(), [0, 1, 2, 3, 1, 3, 0, 2])
        torch.testing.assert_close(scatter_outputs(packed.tokens, packed), hidden)
        calls = [0] * 4
        sizes = [0] * 4
        def expert(i):
            def execute(x):
                calls[i] += 1
                sizes[i] = x.shape[0]
                return x * (i + 1)
            return execute
        output = dispatch_tokens(hidden, indices, weights, [expert(i) for i in range(4)])
        expected = hidden * ((indices + 1) * weights).sum(-1, keepdim=True)
        torch.testing.assert_close(output, expected, atol=1e-4, rtol=0)
        self.assertEqual(calls, [1, 1, 1, 0])
        self.assertEqual(sizes, [4, 2, 2, 0])

    def test_gradients_match_naive(self):
        hidden, indices, weights, experts = self.data()
        left = hidden.detach().requires_grad_()
        left_weights = weights.detach().requires_grad_()
        right = hidden.detach().requires_grad_()
        right_weights = weights.detach().requires_grad_()
        dispatch_tokens(left, indices, left_weights, experts).square().sum().backward()
        naive(right, indices, right_weights, experts).square().sum().backward()
        torch.testing.assert_close(left.grad, right.grad, atol=1e-4, rtol=0)
        torch.testing.assert_close(left_weights.grad, right_weights.grad, atol=1e-4, rtol=0)

    def test_empty_batch_and_duplicate_routes(self):
        def fail(x):
            raise AssertionError("empty batch must not execute an expert")
        result = dispatch_tokens(torch.empty(0, 3), torch.empty(0, 2, dtype=torch.long),
                                 torch.empty(0, 2), [fail])
        self.assertEqual(result.shape, (0, 3))
        hidden = torch.tensor([[1.0, 2.0, 3.0]])
        result = dispatch_tokens(hidden, torch.tensor([[0, 0]]), torch.tensor([[0.3, 0.7]]),
                                 [lambda x: 2 * x])
        torch.testing.assert_close(result, 2 * hidden)

    def test_invalid_routes_before_expert_execution(self):
        hidden = torch.ones(2, 3)
        def fail(x):
            raise AssertionError("invalid routing must not execute experts")
        for indices, weights in ((torch.tensor([[0], [-1]]), torch.ones(2, 1)),
                                 (torch.tensor([[0], [1]]), torch.ones(2, 1)),
                                 (torch.zeros(2, 1, dtype=torch.long), -torch.ones(2, 1)),
                                 (torch.zeros(2, 1, dtype=torch.long),
                                  torch.tensor([[float("nan")], [1.0]]))):
            with self.subTest(indices=indices, weights=weights), self.assertRaises(ValueError):
                dispatch_tokens(hidden, indices, weights, [fail])
        with self.assertRaises(TypeError):
            dispatch_tokens(hidden, torch.zeros(2, 1), torch.ones(2, 1), [fail])
        with self.assertRaises(ValueError):
            dispatch_tokens(hidden, torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 2), [fail])

    def test_invalid_expert_outputs(self):
        hidden = torch.ones(2, 3)
        ids, weights = torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1)
        for expert in (lambda x: x[:, :1], lambda x: x.double(),
                       lambda x: x * float("nan")):
            with self.assertRaises(ValueError):
                dispatch_tokens(hidden, ids, weights, [expert])

    def test_cuda_matches_naive(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        hidden, indices, weights, experts = self.data("cuda")
        torch.testing.assert_close(dispatch_tokens(hidden, indices, weights, experts),
                                   naive(hidden, indices, weights, experts), atol=1e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()

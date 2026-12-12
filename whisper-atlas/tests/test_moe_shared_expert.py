import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.moe.config import MoEConfig
from atlas.moe.shared_expert import SharedExpertMoE, combine_experts


class FFN(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def qwen_reference(model, hidden):
    flat = hidden.reshape(-1, hidden.shape[-1])
    probabilities = torch.softmax(model.gate(flat).float(), dim=-1)
    weights, ids = torch.topk(probabilities, model.config.top_k, dim=-1)
    if model.config.norm_topk_prob:
        weights = weights / weights.sum(-1, keepdim=True)
    weights = weights * model.config.routed_scale
    rows = []
    for token in range(flat.shape[0]):
        pieces = [model.experts[ids[token, k].item()](flat[token:token + 1])[0] * weights[token, k]
                  for k in range(model.config.top_k)]
        rows.append(torch.stack(pieces).sum(0))
    routed = torch.stack(rows).reshape_as(hidden)
    if model.shared_expert is None:
        return routed
    shared = model.shared_expert(hidden)
    if model.shared_gate is not None:
        shared = torch.sigmoid(model.shared_gate(hidden)) * shared
    return routed + shared


class SharedExpertTests(unittest.TestCase):
    def make(self, *, gated=True, shared=True, normalize=False, device="cpu"):
        torch.manual_seed(73)
        config = MoEConfig(4, 2, norm_topk_prob=normalize, shared_experts=1 if shared else 0,
                           shared_ffn_dim=16 if shared else None, routed_scale=1.2)
        model = SharedExpertMoE(
            config, nn.Linear(8, 4, bias=False), [FFN(8, 12) for _ in range(4)],
            FFN(8, 16) if shared else None,
            nn.Linear(8, 1, bias=False) if gated and shared else None).to(device)
        hidden = torch.randn(2, 5, 8, device=device)
        return model, hidden

    def test_reference_qwen2moe_parity(self):
        for gated, shared, normalize in ((True, True, False), (True, True, True),
                                         (False, True, False), (False, False, True)):
            with self.subTest(gated=gated, shared=shared, normalize=normalize):
                model, hidden = self.make(gated=gated, shared=shared, normalize=normalize)
                torch.testing.assert_close(model(hidden), qwen_reference(model, hidden),
                                           atol=1e-6, rtol=0)

    def test_shared_gate_is_sigmoid_and_not_routed_scale(self):
        hidden = torch.tensor([[1.0, 2.0]])
        ids = torch.tensor([[0]])
        weights = torch.tensor([[2.0]])
        result = combine_experts(hidden, ids, weights, [lambda x: x * 3],
                                 lambda x: x * 4, lambda x: torch.zeros(x.shape[0], 1))
        torch.testing.assert_close(result, hidden * 8)
        ungated = combine_experts(hidden, ids, weights, [lambda x: x * 3], lambda x: x * 4)
        torch.testing.assert_close(ungated, hidden * 10)

    def test_gradients_match_reference_and_modules_registered(self):
        model, hidden = self.make()
        actual_input = hidden.detach().requires_grad_()
        reference_input = hidden.detach().requires_grad_()
        model(actual_input).square().sum().backward()
        qwen_reference(model, reference_input).square().sum().backward()
        torch.testing.assert_close(actual_input.grad, reference_input.grad, atol=1e-5, rtol=0)
        names = dict(model.named_parameters())
        self.assertIn("shared_gate.weight", names)
        self.assertIn("shared_expert.down_proj.weight", names)
        self.assertIn("experts.0.up_proj.weight", names)
        self.assertTrue(torch.isfinite(names["shared_gate.weight"].grad).all())
        self.assertGreater(names["shared_gate.weight"].grad.abs().sum().item(), 0)

    def test_invalid_shared_shape_gate_and_nonfinite(self):
        hidden = torch.ones(2, 3)
        ids, weights = torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1)
        for expert, gate in ((lambda x: x[:, :1], None),
                             (lambda x: x, lambda x: torch.zeros_like(x)),
                             (lambda x: x, lambda x: torch.full((2, 1), float("nan"))),
                             (lambda x: x.double(), None),
                             (lambda x: x * float("inf"), None)):
            with self.assertRaises(ValueError):
                combine_experts(hidden, ids, weights, [lambda x: x], expert, gate)
        with self.assertRaises(ValueError):
            combine_experts(hidden, ids, weights, [lambda x: x], None, lambda x: x)
        with self.assertRaises(ValueError):
            SharedExpertMoE(MoEConfig(2, 1, shared_experts=1), nn.Linear(3, 2),
                            [nn.Linear(3, 3), nn.Linear(3, 3)])

    def test_empty_batch_and_half_precision(self):
        model, _ = self.make()
        output = model(torch.empty(0, 8))
        self.assertEqual(output.shape, (0, 8))
        model.half()
        hidden = torch.randn(3, 8).half()
        output = model(hidden)
        self.assertEqual(output.dtype, torch.float16)
        torch.testing.assert_close(output.float(), qwen_reference(model, hidden).float(),
                                   atol=5e-4, rtol=0)

    def test_cuda_matches_reference(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        model, hidden = self.make(device="cuda")
        torch.testing.assert_close(model(hidden), qwen_reference(model, hidden), atol=1e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()

import math
import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.moe.config import MoEConfig
from atlas.moe.deepseek_moe import DeepSeekMoE, deepseek_config, deepseek_route


def grouped_reference(row, config):
    exponentials = [math.exp(x - max(row)) for x in row]
    scores = [x / math.fsum(exponentials) for x in exponentials]
    groups = [max(scores[g * config.experts_per_group:(g + 1) * config.experts_per_group])
              for g in range(config.n_group)]
    selected = sorted(range(config.n_group), key=lambda g: (-groups[g], g))[:config.topk_group]
    candidates = [i for i in range(config.num_experts)
                  if i // config.experts_per_group in selected]
    ids = sorted(candidates, key=lambda i: (-scores[i], i))[:config.top_k]
    weights = [scores[i] for i in ids]
    if config.norm_topk_prob:
        weights = [x / math.fsum(weights) for x in weights]
    return ids, [x * config.routed_scale for x in weights]


class DeepSeekMoETests(unittest.TestCase):
    def test_64_expert_grouped_reference_weights(self):
        generator = torch.Generator().manual_seed(91)
        logits = torch.randn(2, 4, 64, generator=generator)
        for normalize in (False, True):
            config = MoEConfig(64, 6, n_group=8, topk_group=3, norm_topk_prob=normalize,
                               shared_experts=2, routed_scale=2.5, arch="deepseek2")
            ids, weights = deepseek_route(logits, config)
            for token, row in enumerate(logits.reshape(-1, 64).tolist()):
                expected_ids, expected_weights = grouped_reference(row, config)
                self.assertEqual(ids.reshape(-1, 6)[token].tolist(), expected_ids)
                torch.testing.assert_close(weights.reshape(-1, 6)[token],
                                           torch.tensor(expected_weights), atol=1e-5, rtol=0)

    def test_mask_excludes_strong_expert_in_unselected_group(self):
        logits = torch.tensor([4.0, -5.0, 3.9, 3.8, -8.0, -9.0, -10.0, -11.0])
        config = MoEConfig(8, 2, n_group=4, topk_group=1, routed_scale=1.7)
        ids, weights = deepseek_route(logits, config)
        self.assertEqual(ids.tolist(), [0, 1])
        self.assertAlmostEqual(weights.sum().item(), 1.7, places=6)

    def test_metadata_scaling_group_validation_and_greedy(self):
        metadata = {"model_type": "deepseek_v2", "n_routed_experts": 64,
                    "num_experts_per_tok": 6, "n_group": 8, "topk_group": 3,
                    "routed_scaling_factor": 2.5, "n_shared_experts": 2,
                    "moe_intermediate_size": 16, "norm_topk_prob": False}
        config = deepseek_config(metadata)
        self.assertEqual((config.num_experts, config.n_group, config.topk_group,
                          config.routed_scale, config.shared_experts), (64, 8, 3, 2.5, 2))
        greedy = deepseek_config({**metadata, "topk_method": "greedy"})
        self.assertEqual((greedy.n_group, greedy.topk_group), (1, 1))
        for field, value in (("n_group", 0), ("topk_group", 0), ("n_group", 7),
                             ("routed_scaling_factor", True), ("topk_method", "invented")):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                deepseek_config({**metadata, field: value})

    def test_real_experts_and_shared_branch_match_naive(self):
        torch.manual_seed(59)
        config = MoEConfig(8, 2, n_group=4, topk_group=2, shared_experts=2,
                           routed_scale=2.0, norm_topk_prob=False, arch="deepseek2")
        experts = [nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 4)) for _ in range(8)]
        shared = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 4))
        model = DeepSeekMoE(config, nn.Linear(4, 8, bias=False), experts, shared)
        hidden = torch.randn(3, 4)
        rows = []
        for token, row in enumerate(model.gate(hidden).detach().tolist()):
            ids, weights = grouped_reference(row, config)
            routed = sum(experts[i](hidden[token:token + 1])[0] * weight
                         for i, weight in zip(ids, weights))
            rows.append(routed + shared(hidden[token:token + 1])[0])
        expected = torch.stack(rows)
        torch.testing.assert_close(model(hidden), expected, atol=1e-5, rtol=0)

    def test_cuda_matches_grouped_reference(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        logits = torch.linspace(-2, 2, 64).reshape(1, 64)
        config = MoEConfig(64, 6, n_group=8, topk_group=3, routed_scale=2.5)
        expected_ids, expected_weights = grouped_reference(logits[0].tolist(), config)
        ids, weights = deepseek_route(logits.cuda(), config)
        self.assertEqual(ids[0].cpu().tolist(), expected_ids)
        torch.testing.assert_close(weights[0].cpu(), torch.tensor(expected_weights), atol=1e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()

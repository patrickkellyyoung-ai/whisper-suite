import unittest
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn

from atlas.moe.config import MoEConfig
from atlas.moe.telemetry import MoETelemetry


class TinyMoE(nn.Module):
    """Small executable sparse FFN used to verify observations during inference."""

    def __init__(self, telemetry):
        super().__init__()
        self.gate = nn.Linear(8, 4, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8))
            for _ in range(4)
        )
        self.telemetry = telemetry
        self.cache = {}
        telemetry.register_layer(0, MoEConfig(num_experts=4, top_k=2),
                                 [sum(p.numel() for p in expert.parameters()) for expert in self.experts])

    @torch.no_grad()
    def forward(self, x):
        scores, indices = self.gate(x).softmax(-1).topk(2, dim=-1)
        scores /= scores.sum(-1, keepdim=True)
        output = torch.zeros_like(x)
        hits = []
        for token, selected in enumerate(indices.tolist()):
            row_hits = []
            for rank, expert_id in enumerate(selected):
                row_hits.append(expert_id in self.cache)
                if expert_id not in self.cache:
                    self.cache[expert_id] = self.experts[expert_id]
                output[token] += scores[token, rank] * self.cache[expert_id](x[token])
            hits.append(row_hits)
        self.telemetry.record(0, indices.tolist(), cache_hits=hits)
        return output, indices, scores


class MoETelemetryTests(unittest.TestCase):
    def test_counters_update_in_real_sparse_inference(self):
        telemetry = MoETelemetry()
        model = TinyMoE(telemetry)
        x = torch.randn(12, 8)
        output, indices, scores = model(x)
        expected = torch.zeros_like(x)
        for expert_id, expert in enumerate(model.experts):
            selected = (indices == expert_id)
            weight = (scores * selected).sum(-1)
            expected += expert(x) * weight[:, None]
        torch.testing.assert_close(output, expected)
        first = telemetry.snapshot()["layers"]["0"]
        self.assertEqual(first["expert_hit_counts"], torch.bincount(indices.flatten(), minlength=4).tolist())
        self.assertEqual(first["token_observations"], 12)
        self.assertEqual(first["cache_lookups"], 24)
        self.assertEqual(first["cache_hits"], 24 - len(model.cache))
        self.assertEqual(first["active_vs_total_parameter_ratio"], 0.5)
        model(x)
        second = telemetry.snapshot()["layers"]["0"]
        self.assertEqual(second["token_observations"], 24)
        self.assertEqual(second["cache_hits"] - first["cache_hits"], 24)
        self.assertEqual(second["expert_hit_counts"], [2 * count for count in first["expert_hit_counts"]])

    def test_unequal_and_shared_expert_parameter_ratios(self):
        telemetry = MoETelemetry()
        telemetry.register_layer(3, MoEConfig(3, 1, shared_experts=1),
                                 [10, 20, 60], shared_parameters=10)
        telemetry.record(3, [[0], [2]])
        layer = telemetry.snapshot()["layers"]["3"]
        self.assertEqual(layer["mean_active_expert_parameters"], 45)
        self.assertEqual(layer["active_vs_total_parameter_ratio"], 0.45)
        self.assertIsNone(layer["cache_hit_ratio"])
        self.assertEqual(layer["expert_hit_counts"], [1, 0, 1])

    def test_invalid_observation_does_not_partially_update(self):
        telemetry = MoETelemetry()
        telemetry.register_layer(0, MoEConfig(3, 2), [10, 10, 10])
        before = telemetry.snapshot()
        for routes, hits in (([[0, 1], [1, 3]], None), ([[0, 0]], None),
                             ([[0, 1]], [[True, 1]]), ([[0, 1]], [])):
            with self.assertRaises(ValueError):
                telemetry.record(0, routes, cache_hits=hits)
            self.assertEqual(telemetry.snapshot(), before)
        with self.assertRaises(KeyError):
            telemetry.record(9, [[0, 1]])

    def test_concurrent_updates_snapshot_isolation_and_reset(self):
        telemetry = MoETelemetry()
        telemetry.register_layer(0, MoEConfig(4, 2), [10] * 4)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: telemetry.record(0, [[0, 3]], cache_hits=[[True, False]]), range(200)))
        layer = telemetry.snapshot()["layers"]["0"]
        self.assertEqual(layer["expert_hit_counts"], [200, 0, 0, 200])
        self.assertEqual(layer["cache_hit_ratio"], 0.5)
        layer["expert_hit_counts"][0] = -1
        self.assertEqual(telemetry.snapshot()["layers"]["0"]["expert_hit_counts"][0], 200)
        telemetry.reset()
        empty = telemetry.snapshot()["layers"]["0"]
        self.assertEqual(empty["expert_hit_counts"], [0] * 4)
        self.assertIsNone(empty["active_vs_total_parameter_ratio"])
        self.assertIsNone(empty["cache_hit_ratio"])


if __name__ == "__main__":
    unittest.main()

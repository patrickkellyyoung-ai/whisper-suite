import mmap
import unittest

import torch

from atlas.offload.diagnostics import offload_snapshot


class OffloadDiagnosticsTests(unittest.TestCase):
    def test_storage_views_and_overlapping_cache_are_not_double_charged(self):
        weight = torch.zeros(1024, dtype=torch.float32)
        kv = torch.zeros(512, dtype=torch.float16)
        with mmap.mmap(-1, 64 * 1024 * 1024) as mapping:
            report = offload_snapshot(
                weights=[weight, weight[:16]], kv_pages=[kv],
                expert_cache=[weight], mappings=[mapping, mapping],
                estimates={"cpu": {"weights": 9000, "kv_pages": 5000}},
            )
        row = report["devices"]["cpu"]
        self.assertEqual(row["weights_allocated_bytes"]["value"], 4096)
        self.assertEqual(row["expert_cache_allocated_bytes"]["value"], 4096)
        self.assertEqual(row["kv_pages_allocated_bytes"]["value"], 1024)
        self.assertEqual(row["unique_component_bytes"]["value"], 5120)
        self.assertEqual(row["weights_allocated_bytes"]["source"], "measured")
        self.assertEqual(row["estimates"]["weights_bytes"]["value"], 9000)
        self.assertEqual(row["estimates"]["weights_bytes"]["source"], "estimated")
        self.assertIsNone(row["resident_weights_bytes"]["value"])
        self.assertEqual(row["resident_weights_bytes"]["source"], "unavailable")
        self.assertEqual(report["mmap_virtual_bytes"]["value"], 64 * 1024 * 1024)
        self.assertEqual(report["mmap_virtual_bytes"]["source"], "measured")
        self.assertGreater(report["cpu_resident_bytes"]["value"], 0)

    def test_real_cuda_weights_pages_and_experts_on_each_device(self):
        if not torch.cuda.is_available():
            self.skipTest("real CUDA required")
        for index in range(torch.cuda.device_count()):
            with self.subTest(device=index):
                device = f"cuda:{index}"
                weight = torch.zeros(1024, device=device)
                page = torch.zeros(512, device=device, dtype=torch.float16)
                expert = torch.zeros(2048, device=device)
                report = offload_snapshot(weights=[weight], kv_pages=[page], expert_cache=[expert])
                row = report["devices"][device]
                self.assertEqual(row["resident_weights_bytes"]["value"], 4096)
                self.assertEqual(row["resident_weights_bytes"]["source"], "measured")
                self.assertEqual(row["unique_component_bytes"]["value"], 4096 + 1024 + 8192)
                self.assertGreaterEqual(row["process_allocator_bytes"]["value"], 4096 + 1024 + 8192)
                del weight, page, expert

    def test_empty_and_invalid_estimates_are_explicit(self):
        report = offload_snapshot()
        self.assertEqual(report["devices"]["cpu"]["unique_component_bytes"]["value"], 0)
        self.assertEqual(report["devices"]["cpu"]["estimates"], {})
        for estimate in (
            {"cpu": {"weights": -1}}, {"cpu": {"weights": True}},
            {"cpu": {"unknown": 10}}, {"cuda:999": {"weights": 1}},
        ):
            with self.assertRaises(ValueError):
                offload_snapshot(estimates=estimate)
        with self.assertRaises(TypeError):
            offload_snapshot(weights=[object()])
        with self.assertRaises(ValueError):
            offload_snapshot(weights=[torch.empty(1, device="meta")])


if __name__ == "__main__":
    unittest.main()

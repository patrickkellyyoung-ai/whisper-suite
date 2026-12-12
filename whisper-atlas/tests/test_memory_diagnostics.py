import mmap
import unittest

import psutil
import torch

from atlas.backends.torch_kv_cache import SessionKVCache
from atlas.memory.diagnostics import memory_snapshot


class MemoryDiagnosticsTests(unittest.TestCase):
    def test_virtual_size_is_not_added_to_rss(self):
        with mmap.mmap(-1, 128 * 1024 * 1024) as mapping:
            before = psutil.Process().memory_info().rss
            report = memory_snapshot([mapping, mapping])
            after = psutil.Process().memory_info().rss
            self.assertEqual(report["mmap_virtual_bytes"], len(mapping))
            self.assertLess(abs(report["cpu_resident_bytes"] - before), 16 * 1024 * 1024)
            self.assertLess(abs(report["cpu_resident_bytes"] - after), 16 * 1024 * 1024)
            mapping[0] = 17
            self.assertEqual(mapping[0], 17)

    def test_distinct_and_closed_mappings(self):
        with mmap.mmap(-1, 8192) as first, mmap.mmap(-1, 4096) as second:
            self.assertEqual(memory_snapshot([first, second])["mmap_virtual_bytes"], 12288)
        with self.assertRaises(ValueError):
            memory_snapshot([first])

    def test_cpu_cache_and_release(self):
        cache = SessionKVCache(n_layers=2, n_kv_heads=2, max_seq_len=32,
                               head_dim=8, device="cpu")
        try:
            report = memory_snapshot(kv_caches=[cache, cache])
            self.assertEqual(report["kv_cache_bytes"], 2 * 2 * 2 * 32 * 8 * 4)
            self.assertEqual(report["kv_cache_bytes_by_device"]["cpu"], cache.nbytes)
        finally:
            cache.free()
        self.assertEqual(memory_snapshot(kv_caches=[cache])["kv_cache_bytes"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires real CUDA hardware")
    def test_each_gpu_allocation_and_release(self):
        for index in range(torch.cuda.device_count()):
            name = f"cuda:{index}"
            before = memory_snapshot()["gpu"][name]["allocated_bytes"]
            cache = SessionKVCache(n_layers=2, n_kv_heads=1, max_seq_len=64,
                                   head_dim=16, device=name)
            try:
                report = memory_snapshot(kv_caches=[cache])
                self.assertEqual(report["kv_cache_bytes_by_device"][name], cache.nbytes)
                self.assertEqual(report["gpu"][name]["allocated_bytes"] - before, cache.nbytes)
            finally:
                cache.free()
            report = memory_snapshot(kv_caches=[cache])
            self.assertEqual(report["gpu"][name]["allocated_bytes"], before)
            self.assertEqual(report["kv_cache_bytes"], 0)


if __name__ == "__main__":
    unittest.main()

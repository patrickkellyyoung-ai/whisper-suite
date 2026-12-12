"""ATLAS-218: compare session accounting with real CUDA allocator deltas."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from atlas.backends.torch_kv_cache import GpuKVCacheManager
from atlas.memory.diagnostics import memory_snapshot


class KVAccountingAudit(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("real CUDA required for VRAM accounting")

    def test_create_append_and_dispose_on_each_device(self):
        for index in range(torch.cuda.device_count()):
            for dtype in (torch.float32, torch.float16):
                with self.subTest(device=index, dtype=dtype):
                    device = f"cuda:{index}"
                    manager = GpuKVCacheManager(
                        n_layers=2, n_kv_heads=2, max_seq_len=64,
                        head_dim=16, device=device, dtype=dtype,
                    )
                    torch.cuda.synchronize(index)
                    baseline = torch.cuda.memory_allocated(index)
                    try:
                        session = manager.create_session("audit")
                        expected = 2 * 2 * 2 * 64 * 16 * torch.empty(0, dtype=dtype).element_size()
                        self.assertEqual(session.nbytes, expected)
                        self.assertEqual(manager.total_bytes(), expected)
                        self.assertEqual(torch.cuda.memory_allocated(index) - baseline, expected)
                        snapshot = memory_snapshot(kv_caches=[session])
                        self.assertEqual(snapshot["kv_cache_bytes_by_device"][device], expected)
                        ks = [torch.ones(1, 2, 1, 16, device=device, dtype=dtype) for _ in range(2)]
                        vs = [torch.full_like(k, 3) for k in ks]
                        session.append_all(ks, vs)
                        for layer in range(2):
                            k, v = session.get(layer)
                            self.assertTrue(torch.equal(k, ks[layer]))
                            self.assertTrue(torch.equal(v, vs[layer]))
                        del k, v, ks, vs
                        torch.cuda.synchronize(index)
                        self.assertEqual(torch.cuda.memory_allocated(index) - baseline, expected)
                        manager.free_session("audit")
                        self.assertEqual(manager.total_bytes(), 0)
                        self.assertEqual(manager.session_bytes("audit"), 0)
                        self.assertEqual(session.nbytes, 0)
                        self.assertEqual(torch.cuda.memory_allocated(index) - baseline, 0)
                        self.assertEqual(memory_snapshot(kv_caches=[session])["kv_cache_bytes"], 0)
                        manager.free_session("audit")
                        self.assertEqual(torch.cuda.memory_allocated(index), baseline)
                    finally:
                        manager.free_all()

    def test_multiple_sessions_release_independently(self):
        for index in range(torch.cuda.device_count()):
            with self.subTest(device=index):
                manager = GpuKVCacheManager(
                    n_layers=2, n_kv_heads=1, max_seq_len=128,
                    head_dim=16, device=f"cuda:{index}",
                )
                baseline = torch.cuda.memory_allocated(index)
                try:
                    first = manager.create_session("first")
                    second = manager.create_session("second")
                    expected = first.nbytes + second.nbytes
                    self.assertEqual(manager.total_bytes(), expected)
                    self.assertEqual(torch.cuda.memory_allocated(index) - baseline, expected)
                    manager.free_session("first")
                    self.assertEqual(manager.total_bytes(), second.nbytes)
                    self.assertEqual(torch.cuda.memory_allocated(index) - baseline, second.nbytes)
                    manager.free_all()
                    self.assertEqual(manager.sessions(), [])
                    self.assertEqual(torch.cuda.memory_allocated(index) - baseline, 0)
                finally:
                    manager.free_all()


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("ATLAS-218 audit requires real CUDA; no CPU substitute")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(KVAccountingAudit)
    )
    if not result.wasSuccessful() or result.skipped:
        return 1
    print(f"ATLAS-218 PASS: KV accounting and zero disposal delta on {torch.cuda.device_count()} GPUs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import unittest
from concurrent.futures import ThreadPoolExecutor

import torch

from atlas.moe.prefetch import ExpertPrefetcher


@unittest.skipUnless(torch.cuda.is_available(), "requires real CUDA streams")
class ExpertPrefetchTests(unittest.TestCase):
    def test_prefetch_l_plus_one_during_l_compute_on_both_gpus(self):
        for index in range(torch.cuda.device_count()):
            with self.subTest(device=index), ExpertPrefetcher(f"cuda:{index}") as pipeline:
                source = torch.arange(64 * 32, dtype=torch.float32).reshape(64, 32) / 1000
                reference = source.clone()
                x = torch.randn(8, 32, device=f"cuda:{index}")
                self.assertTrue(pipeline.prefetch(1, 2, {"up": source}))
                source.fill_(-999)
                current_layer_output = torch.nn.functional.silu(x)
                next_weights = pipeline.get(1, 2)
                output = current_layer_output @ next_weights["up"].T
                expected = torch.nn.functional.silu(x.cpu()) @ reference.T
                torch.testing.assert_close(output.cpu(), expected, rtol=1e-5, atol=1e-5)
                self.assertNotEqual(pipeline.stream.cuda_stream,
                                    torch.cuda.current_stream(index).cuda_stream)
                self.assertFalse(pipeline.prefetch(1, 2, {"up": reference}))
                pipeline.release_layer(1)
                self.assertEqual(pipeline.stats()["pending_experts"], 0)
                self.assertEqual(pipeline.stats()["owned_pinned_bytes"], 0)

    def test_consumer_stream_and_immediate_release_are_safe(self):
        with ExpertPrefetcher() as pipeline:
            source = torch.arange(4096, dtype=torch.float32)
            pipeline.prefetch(5, 1, {"w": source})
            consumer = torch.cuda.Stream(device="cuda:0")
            with torch.cuda.stream(consumer):
                weights = pipeline.get(5, 1)
                output = weights["w"] * 7 + 3
                del weights
                pipeline.release_layer(5)
            consumer.synchronize()
            torch.testing.assert_close(output.cpu(), source * 7 + 3)

    def test_concurrent_prefetch_is_deduplicated_and_layer_local(self):
        source = torch.ones(256)
        with ExpertPrefetcher() as pipeline:
            with ThreadPoolExecutor(max_workers=8) as pool:
                queued = list(pool.map(lambda _: pipeline.prefetch(2, 3, {"w": source}), range(20)))
            self.assertEqual(sum(queued), 1)
            pipeline.prefetch(3, 3, {"w": source * 2})
            pipeline.release_layer(2)
            self.assertEqual(pipeline.stats()["pending_experts"], 1)
            torch.testing.assert_close(pipeline.get(3, 3)["w"].cpu(), source * 2)
            with self.assertRaises(KeyError):
                pipeline.get(2, 3)

    def test_budget_invalid_sources_and_closed_state(self):
        pipeline = ExpertPrefetcher(max_pending_bytes=1024)
        try:
            with self.assertRaises(MemoryError):
                pipeline.prefetch(0, 0, {"w": torch.zeros(512)})
            self.assertEqual(pipeline.stats()["pending_gpu_payload_bytes"], 0)
            with self.assertRaises(ValueError):
                pipeline.prefetch(0, 0, {})
            with self.assertRaises(ValueError):
                pipeline.prefetch(-1, 0, {"w": torch.ones(1)})
            pipeline.prefetch(0, 0, {"w": torch.zeros(256)})
            self.assertEqual(pipeline.stats()["pending_gpu_payload_bytes"], 1024)
            pipeline.close()
            pipeline.close()
            self.assertEqual(pipeline.stats()["pending_gpu_payload_bytes"], 0)
            with self.assertRaises(RuntimeError):
                pipeline.get(0, 0)
            with self.assertRaises(RuntimeError):
                pipeline.prefetch(0, 0, {"w": torch.ones(1)})
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()

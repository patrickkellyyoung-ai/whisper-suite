"""Real model loading, three-device generation and repeated allocator teardown."""
import copy
import gc
import sys
import unittest
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from atlas.backends.torch_cuda_model import TorchCudaModel
from atlas.offload.pipeline_runner import PipelineRunner
from atlas.sources.factory import open_tensor_source


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     "requires real cuda:0 and cuda:1")
class HybridOffloadEndToEndTests(unittest.TestCase):
    def setUp(self):
        for device in range(2):
            self._warm_libraries(device)
            torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()
        self.baseline = self._allocated()

    @staticmethod
    def _warm_libraries(device):
        # cuBLAS owns persistent workspace after its first real matrix multiply.
        # Warm it before measuring model lifetime, rather than allowing a leak tolerance.
        matrix = torch.rand(32, 32, device=f"cuda:{device}")
        torch.mm(matrix, matrix)
        query = torch.rand(1, 4, 5, 16, device=f"cuda:{device}")
        torch.nn.functional.scaled_dot_product_attention(query, query, query, is_causal=True)

    @staticmethod
    def _allocated():
        return [torch.cuda.memory_allocated(device) for device in range(2)]

    def _load_generate_unload(self, devices):
        source = open_tensor_source(ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors")
        try:
            model = TorchCudaModel.from_source(source, device="cuda:0")
            # A third real transformer block enables GPU0 -> GPU1 -> CPU.
            # No fixture/model weight file is copied or modified.
            model.module.layers.append(copy.deepcopy(model.module.layers[0]))
            model.config["num_hidden_layers"] = 3
            prompt = [1, 7, 3, 9, 11]
            expected_logits = model.forward(prompt).cpu()
            expected_tokens = model.generate_greedy(prompt, 6)
            runner = PipelineRunner(model, devices)
            actual_logits = runner.forward(prompt).cpu()
            error = float((actual_logits - expected_logits).abs().max())
            self.assertLess(error, 1e-4)
            self.assertEqual(runner.generate_greedy(prompt, 6), expected_tokens)
            placements = runner.placements()
            for index, device in enumerate(devices):
                self.assertEqual(placements[f"layer{index}"], device)
            live_bytes = self._allocated()
            for device in range(2):
                if f"cuda:{device}" in devices:
                    self.assertGreater(live_bytes[device], self.baseline[device])
            references = [weakref.ref(parameter) for parameter in model.module.parameters()]
            print("hybrid generate:", devices, "tokens:", expected_tokens,
                  "max_abs:", error, "live allocated bytes:", live_bytes)
            return references
        finally:
            source.close()

    def _assert_clean_teardown(self, references):
        gc.collect()
        for device in range(2):
            torch.cuda.synchronize(device)
        self.assertTrue(all(reference() is None for reference in references),
                        "model parameter retained after runner leaves scope")
        allocated = self._allocated()
        self.assertEqual(allocated, self.baseline, "live CUDA tensor allocation leaked")
        torch.cuda.empty_cache()
        print("unload allocated bytes:", allocated, "baseline:", self.baseline)

    def test_five_three_device_load_generate_unload_cycles(self):
        for cycle in range(5):
            with self.subTest(cycle=cycle):
                refs = self._load_generate_unload(["cuda:0", "cuda:1", "cpu"])
                self._assert_clean_teardown(refs)

    def test_resplit_loads_release_both_gpu_allocators(self):
        for devices in (["cuda:1", "cuda:0", "cpu"], ["cpu", "cpu", "cpu"],
                        ["cuda:0", "cuda:1", "cpu"]):
            with self.subTest(devices=devices):
                refs = self._load_generate_unload(devices)
                self._assert_clean_teardown(refs)


def main() -> int:
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(HybridOffloadEndToEndTests))
    if not result.wasSuccessful() or result.skipped:
        return 1
    print("ATLAS-418 PASS: eight real model load/generate/unload cycles; exact greedy parity and zero VRAM leak")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

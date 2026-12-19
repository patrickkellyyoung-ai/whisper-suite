"""CPU-only end-to-end ATLAS inference parity against the checked-in GGUF oracle."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TESTS = ROOT / "tests"
for item in (str(ROOT), str(TESTS)):
    if item not in sys.path:
        sys.path.insert(0, item)

TOKEN = "ATLAS3-172-R2_OK"


class CpuNativeInferenceParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from atlas.backends.torch_cuda_model import TorchCudaModel
        from atlas.qa.numerical import compare_logits, load_npy
        from fixture_helpers import golden_path, load_reference, verify_golden
        from test_cpu_q8_golden import GGUFSource

        if torch.cuda.is_initialized() and torch.cuda.is_available():
            raise RuntimeError("CPU-only parity run must not initialize CUDA")
        fixture_report = verify_golden()
        golden = fixture_report["gguf_f32"]
        if not golden.exists or not golden.hash_verified:
            raise AssertionError(f"GGUF fixture is missing or hash-invalid: {golden}")
        cls.reference = load_reference()
        cls.expected_logits = load_npy(golden_path("expected_logits_f32.npy"))
        cls.model = TorchCudaModel.from_source(GGUFSource(golden_path("model_f32.gguf")), device="cpu")
        cls.compare_logits = staticmethod(compare_logits)

    def test_full_cpu_forward_matches_gguf_golden_logits(self):
        logits = self.model.forward(self.reference["prompt_ids"])
        self.assertEqual(logits.device.type, "cpu")
        comparison = self.compare_logits([logits.tolist()], self.expected_logits, atol=1e-4, rtol=1e-4)
        self.assertTrue(comparison.passed, comparison.reasons)
        self.assertLess(comparison.max_abs, 1e-4)
        self.assertEqual(comparison.top1_agreement, 1.0)

    def test_cpu_greedy_decode_matches_reference_continuation(self):
        generated = self.model.generate_greedy(self.reference["prompt_ids"], 8)
        self.assertEqual(generated, self.reference["expected_greedy_next_8"])

    def test_streaming_decode_matches_uncached_greedy_decode(self):
        prompt = self.reference["prompt_ids"]
        expected = self.model.generate_greedy(prompt, 6)
        actual = list(self.model.generate_stream(prompt, max_tokens=6, temperature=0.0))
        self.assertEqual(actual, expected)

    def test_native_cpu_backend_refuses_unavailable_ffi_honestly(self):
        from atlas.backends.cpu_native import CpuNativeBackend
        from atlas.errors import BackendFailureError
        from test_cpu_q8_golden import GGUFSource
        backend = CpuNativeBackend()
        handle = backend.load_model(GGUFSource(ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"),
                                    {"device": "cpu"})
        try:
            if backend.is_available():
                result = backend.forward(handle, list(self.reference["prompt_ids"]))
                self.assertEqual(len(result), 256)
                self.assertTrue(all(value == value and abs(value) != float("inf") for value in result))
            else:
                self.assertFalse(backend.device_info()["ffi_available"])
                with self.assertRaises(BackendFailureError):
                    backend.forward(handle, list(self.reference["prompt_ids"]))
        finally:
            backend.unload_model(handle)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CpuNativeInferenceParity)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print("CPU GGUF inference matches golden logits and greedy token stream")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

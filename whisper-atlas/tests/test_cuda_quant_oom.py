import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.backends.cuda_quant_oom import PackedLayerSpec, PackedQuantLinear, load_hybrid_layers


def packed_q8(name):
    blob = bytearray()
    dense = []
    for row in range(32):
        values = [((row * 7 + col * 3) % 17) - 8 for col in range(32)]
        blob.extend(struct.pack("<e", 0.0625))
        blob.extend(q & 255 for q in values)
        dense.append([q * 0.0625 for q in values])
    return PackedLayerSpec(name, "Q8_0", (32, 32), torch.tensor(list(blob), dtype=torch.uint8)), torch.tensor(dense)


class QuantOOMTests(unittest.TestCase):
    def inputs(self):
        specs, weights = zip(*(packed_q8(f"layer{i}") for i in range(3)))
        hidden = torch.linspace(-1, 1, 64).reshape(2, 32)
        expected = hidden
        for weight in weights:
            expected = expected @ weight.T
        return list(specs), hidden, expected

    def test_real_quantized_cpu_fallback_matches_independent_dense(self):
        specs, hidden, expected = self.inputs()
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertLogs("atlas.backends.cuda_quant_oom", level="WARNING") as log:
                executor = load_hybrid_layers(specs)
        try:
            torch.testing.assert_close(executor(hidden), expected, atol=1e-5, rtol=0)
            self.assertTrue(executor.fallback_used)
            self.assertEqual(executor.gpu_bytes, 0)
            self.assertTrue(all(layer.weight_packed.dtype == torch.uint8 for layer in executor.layers))
            self.assertEqual([str(device) for device in executor.devices], ["cpu"] * 3)
            self.assertIn("CUDA is unavailable", log.output[0])
        finally:
            executor.close()
        executor.close()
        with self.assertRaises(RuntimeError):
            executor(hidden)

    def test_simulated_6gb_cap_with_real_hybrid_gpu_execution(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        specs, hidden, expected = self.inputs()
        cap = 6 * 1024 ** 3
        reserved = cap - 2 * specs[0].nbytes
        with self.assertLogs("atlas.backends.cuda_quant_oom", level="WARNING"):
            executor = load_hybrid_layers(specs, vram_cap_bytes=cap, reserved_bytes=reserved)
        try:
            self.assertEqual([str(device) for device in executor.devices], ["cuda:0", "cuda:0", "cpu"])
            self.assertEqual(executor.gpu_bytes, 2 * specs[0].nbytes)
            self.assertTrue(executor.fallback_used)
            torch.testing.assert_close(executor(hidden).cpu(), expected, atol=1e-4, rtol=0)
        finally:
            executor.close()

    def test_cuda_oom_cleans_partial_allocation_and_spills_remaining(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        specs, hidden, expected = self.inputs()
        calls = []
        def allocate(spec, device):
            calls.append(spec.name)
            if len(calls) == 2:
                partial = torch.empty(4096, dtype=torch.uint8, device=device)
                raise torch.cuda.OutOfMemoryError("injected packed allocation contention")
            return PackedQuantLinear(spec, device)
        with self.assertLogs("atlas.backends.cuda_quant_oom", level="WARNING"):
            executor = load_hybrid_layers(specs, vram_cap_bytes=6 * 1024 ** 3, cuda_factory=allocate)
        try:
            self.assertEqual(calls, ["layer0", "layer1"])
            self.assertEqual([str(device) for device in executor.devices], ["cuda:0", "cpu", "cpu"])
            self.assertIn("CUDA OOM", executor.spill_reason)
            torch.testing.assert_close(executor(hidden).cpu(), expected, atol=1e-4, rtol=0)
        finally:
            executor.close()

    def test_non_oom_error_never_falls_back(self):
        specs, _, _ = self.inputs()
        def fail(spec, device):
            raise RuntimeError("corrupt quant layout")
        def never(spec, device):
            raise AssertionError("non-OOM errors must not be swallowed")
        with patch("torch.cuda.is_available", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "corrupt quant layout"):
                load_hybrid_layers(specs, vram_cap_bytes=10000, cuda_factory=fail, cpu_factory=never)

    def test_cpu_failure_propagates_and_invalid_specs_are_rejected(self):
        specs, _, _ = self.inputs()
        def fail(spec, device):
            raise ValueError("CPU decoder unavailable")
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CPU decoder unavailable"):
                load_hybrid_layers(specs, cpu_factory=fail)
        for kwargs in ({"reserved_bytes": -1}, {"vram_cap_bytes": True}, {"device": "cpu"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                load_hybrid_layers(specs, **kwargs)
        with self.assertRaises(ValueError):
            load_hybrid_layers([specs[0], specs[0]])
        with self.assertRaises(TypeError):
            PackedLayerSpec("bad", "Q8_0", (32, 32), torch.ones(1088))


if __name__ == "__main__":
    unittest.main()

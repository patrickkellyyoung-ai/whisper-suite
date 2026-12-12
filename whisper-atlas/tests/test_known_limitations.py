"""Executable negative capability checks for KNOWN_LIMITATIONS.md."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.arch.compat import ModelFacts, evaluate
from atlas.arch.validator import validate_architecture
from atlas.backends.registry import default_registry
from atlas.backends.torch_bridge import mmap_tensor


class KnownLimitationsTests(unittest.TestCase):
    def test_unknown_architectures_are_explicitly_rejected(self):
        for arch in ("mixtral", "qwen3", "gemma", "mamba", "multimodal"):
            with self.subTest(arch=arch):
                report = validate_architecture({}, {}, arch=arch)
                self.assertTrue(any(issue.code == "UNSUPPORTED_ARCH" for issue in report.issues))

    def test_packed_and_unknown_dtypes_are_not_scalar_bridge_support(self):
        path = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
        for dtype in ("Q8_0", "Q4_0", "Q2_K", "IQ1_S", "FP8"):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(ValueError, "unsupported tensor dtype"):
                    mmap_tensor(path, 0, (32,), dtype)

    def test_unshipped_backend_is_rejected(self):
        registry = default_registry()
        for backend in ("vulkan", "metal", "rocm", "directml", "webgpu"):
            with self.subTest(backend=backend):
                with self.assertRaises(KeyError):
                    registry.get(backend)

    def test_ladder_does_not_certify_without_inference_record(self):
        facts = ModelFacts(model_id="golden", discovered=True, parsed=True,
                           format="safetensors", architecture="llama",
                           tensor_dtypes=["F32"], backend="torch-cuda")
        result = evaluate(facts, supported_architectures=["llama"],
                          supported_dtypes=["F32"], supported_backends=["torch-cuda"])
        self.assertFalse(result.supported)
        self.assertEqual(result.failure_stage, "INFERENCE_VERIFIED")
        self.assertIn("no verification", result.failure_reason)

    def test_document_evidence_paths_resolve(self):
        document = (ROOT / "reports" / "KNOWN_LIMITATIONS.md").read_text()
        paths = re.findall(r"`((?:atlas/|atlas_core/|tests/)[^`]+)`", document)
        self.assertGreater(len(paths), 20)
        for path in paths:
            self.assertTrue((ROOT / path).is_file(), path)


def main():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(KnownLimitationsTests)
    )
    if not result.wasSuccessful():
        return 1
    print("ATLAS-300 PASS: unsupported capabilities rejected; unverified inference not certified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

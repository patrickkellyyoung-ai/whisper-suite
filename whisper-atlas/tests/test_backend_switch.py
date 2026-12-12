"""ATLAS-142: backend hot-switch (CPU <-> GPU) with identical greedy tokens.

The model is registered once in a ``ModelRegistry`` (by reference; nothing is copied) and every load goes
through that registry entry.  It is run on a CPU backend, unloaded, reloaded on the GPU and run again,
then switched back and forth; every greedy continuation must be the same token sequence, and equal to
the independent PyTorch reference stored with the fixture.

CPU side: ``TorchCudaBackend(device="cpu")`` (the torch execution engine on the CPU device).  The native
Rust ``cpu-native`` backend is exercised too when it can load the model; if it cannot (e.g. the
``atlas_cpu_load`` FFI returns a null handle) that is printed as an explicit skip with the reason, not
silently ignored.

Run: python tests/test_backend_switch.py   (prints "ATLAS-142 PASS")
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.registry import ModelRegistry  # noqa: E402
from atlas.sources.factory import open_tensor_source  # noqa: E402

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
MODEL_DIR = GOLDEN / "single_safetensors"
REF = json.loads((GOLDEN / "reference_outputs.json").read_text(encoding="utf-8"))
PROMPT = REF["prompt_ids"]
EXPECTED = REF["expected_greedy_next_8"]
HAS_CUDA = torch.cuda.is_available()
SKIPS: list[str] = []


def dir_sha(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(path.rglob("*")):
        if f.is_file():
            h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


class Switcher:
    """Loads the registered model on a named backend/device and runs greedy generation."""

    def __init__(self, registry: ModelRegistry, alias: str):
        self.registry, self.alias = registry, alias

    def _backend(self, kind: str):
        from atlas.backends.torch_cuda_backend import TorchCudaBackend
        if kind == "torch-cpu":
            return TorchCudaBackend("cpu"), {"device": "cpu"}
        if kind == "torch-cuda":
            return TorchCudaBackend("cuda:0"), {"device": "cuda:0"}
        raise ValueError(kind)

    def run(self, kind: str, n: int = 8):
        """load from the registry entry -> generate n greedy tokens -> return (tokens, last-step logits) -> unload."""
        entry = self.registry.get_model(self.alias)
        assert entry is not None, "model not registered"
        backend, profile = self._backend(kind)
        with open_tensor_source(entry.canonical_path) as src:
            handle = backend.load_model(src, profile)
            try:
                ids, out, first_logits = list(PROMPT), [], None
                for _ in range(n):
                    logits = backend.forward(handle, ids)[-1].float().cpu()
                    if first_logits is None:
                        first_logits = logits.clone()
                    nxt = int(torch.argmax(logits).item())
                    out.append(nxt); ids.append(nxt)
            finally:
                backend.unload_model(handle)
        return out, first_logits, backend, handle


@unittest.skipUnless(HAS_CUDA, "CUDA not available")
class HotSwitch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.reg = ModelRegistry(db_path=str(Path(cls._tmp.name) / "reg.db"))
        cls.entry = cls.reg.register_model(str(MODEL_DIR), alias="golden-llama-tiny")
        cls.sw = Switcher(cls.reg, "golden-llama-tiny")
        cls.sha_before = dir_sha(MODEL_DIR)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        torch.cuda.empty_cache()

    def test_cpu_then_gpu_give_identical_greedy_tokens_matching_reference(self):
        cpu, _, _, _ = self.sw.run("torch-cpu")
        gpu, _, _, _ = self.sw.run("torch-cuda")
        self.assertEqual(len(cpu), 8)
        self.assertEqual(cpu, gpu)
        self.assertEqual(cpu, EXPECTED)

    def test_ping_pong_five_switches_all_identical(self):
        seq = ["torch-cpu", "torch-cuda", "torch-cpu", "torch-cuda", "torch-cpu", "torch-cuda"]
        runs = [self.sw.run(k)[0] for k in seq]
        self.assertTrue(all(r == EXPECTED for r in runs), runs)

    def test_cpu_and_gpu_logits_numerically_close(self):
        _, lc, _, _ = self.sw.run("torch-cpu", n=1)
        _, lg, _, _ = self.sw.run("torch-cuda", n=1)
        self.assertLess(float((lc - lg).abs().max()), 1e-3)
        self.assertEqual(int(lc.argmax()), int(lg.argmax()))

    def test_unloaded_handle_is_dead_and_gpu_memory_is_released(self):
        base = torch.cuda.memory_allocated(0)
        backend, profile = self.sw._backend("torch-cuda")
        with open_tensor_source(self.entry.canonical_path) as src:
            h = backend.load_model(src, profile)
            loaded = torch.cuda.memory_allocated(0)
            backend.forward(h, PROMPT)
            backend.unload_model(h)
        self.assertGreater(loaded, base)               # the model really was on the GPU
        self.assertLessEqual(torch.cuda.memory_allocated(0), base + 64 * 1024)
        with self.assertRaises(ValueError):
            backend.forward(h, PROMPT)                 # stale handle rejected

    def test_cpu_load_uses_no_gpu_memory(self):
        before = torch.cuda.memory_allocated(0)
        backend, profile = self.sw._backend("torch-cpu")
        with open_tensor_source(self.entry.canonical_path) as src:
            h = backend.load_model(src, profile)
            backend.forward(h, PROMPT)
            during = torch.cuda.memory_allocated(0)
            backend.unload_model(h)
        self.assertEqual(during, before)

    def test_same_registered_model_and_files_untouched_after_switching(self):
        for k in ("torch-cpu", "torch-cuda", "torch-cpu"):
            self.sw.run(k, n=2)
        again = self.reg.get_model("golden-llama-tiny")
        self.assertEqual(again.model_id, self.entry.model_id)
        self.assertEqual(again.fingerprint, self.entry.fingerprint)
        self.assertEqual(dir_sha(MODEL_DIR), self.sha_before)   # nothing written, nothing duplicated
        self.assertEqual(again.canonical_path, str(MODEL_DIR.resolve()))

    def test_two_backends_can_be_loaded_at_once_then_unloaded_independently(self):
        bc, pc = self.sw._backend("torch-cpu"); bg, pg = self.sw._backend("torch-cuda")
        with open_tensor_source(self.entry.canonical_path) as src:
            hc, hg = bc.load_model(src, pc), bg.load_model(src, pg)
            self.assertEqual(int(bc.forward(hc, PROMPT)[-1].argmax()), int(bg.forward(hg, PROMPT)[-1].argmax()))
            bc.unload_model(hc)
            self.assertEqual(int(bg.forward(hg, PROMPT)[-1].argmax()), EXPECTED[0])  # GPU copy unaffected
            bg.unload_model(hg)

    def test_unregistered_alias_fails_loudly(self):
        with self.assertRaises(AssertionError):
            Switcher(self.reg, "nope").run("torch-cpu")


class NativeCpuBackend(unittest.TestCase):
    def test_native_cpu_backend_joins_the_switch_when_it_can_load(self):
        from atlas.backends.cpu_native import CpuNativeBackend
        b = CpuNativeBackend()
        if not b.is_available():
            SKIPS.append("cpu-native: FFI not available")
            self.skipTest("cpu-native FFI not available")
        try:
            with open_tensor_source(MODEL_DIR) as src:
                h = b.load_model(src, {"device": "cpu"})
        except Exception as exc:
            SKIPS.append(f"cpu-native: cannot load golden model ({type(exc).__name__}: {getattr(exc, 'cause', exc)})")
            self.skipTest(SKIPS[-1])
        # it loaded: it must then agree with the reference
        try:
            out = b.forward(h, PROMPT)
        finally:
            b.unload_model(h)
        self.assertEqual(list(out)[:1], [EXPECTED[0]])


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not res.wasSuccessful():
        print("ATLAS-142 FAIL")
        return 1
    for s in SKIPS:
        print("SKIPPED:", s)
    if not HAS_CUDA:
        print("ATLAS-142 SKIPPED (no CUDA): not a pass")
        return 1
    print(f"ATLAS-142 PASS ({res.testsRun} tests, {len(res.skipped)} skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

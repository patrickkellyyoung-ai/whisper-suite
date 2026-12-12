"""ATLAS-135: GPU unload & VRAM cleanup verification.

Acceptance: "Zero retained GPU allocations after unload."

Real hardware, real model: the golden llama fixture (single + sharded Safetensors) is loaded through
``TorchCudaBackend``, run, and unloaded for 10+ cycles on every CUDA device with headroom. After each
unload ``torch.cuda.memory_allocated(dev)`` must equal the pre-cycle baseline EXACTLY (this process's
allocator only, so other jobs sharing the GPU cannot affect it).

One non-obvious fact is asserted rather than hidden: the first matmul on a device makes cuBLAS take a
fixed workspace (8,519,680 bytes = 8,320 KiB on Ampere) from the caching allocator that lives for the
process. It is not a model leak, so the baseline is taken after one warm-up cycle - and the test then
CLEARS that workspace and requires allocated memory to fall to the absolute pre-test value, proving
nothing of the model remains. Negative controls prove the detector sees a real retained tensor.

If CUDA is unavailable the run reports SKIP and exits 2; it never prints the pass token without a GPU.

Run:  python tests/test_gpu_cleanup.py   -> prints "ATLAS-135 PASS"
"""
from __future__ import annotations

import gc
import json
import sys
import unittest
import warnings
import weakref
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

warnings.filterwarnings("ignore", message="The given buffer is not writable")

import torch  # noqa: E402

from atlas.backends.torch_cuda_backend import TorchCudaBackend  # noqa: E402
from atlas.errors import OutOfMemoryError as AtlasOOMError  # noqa: E402
from atlas.sources.factory import open_tensor_source  # noqa: E402

FX = WS / "fixtures" / "golden_llama_tiny"
SOURCES = {"single_safetensors": FX / "single_safetensors", "sharded_safetensors": FX / "sharded_safetensors"}
PROMPT = json.loads((FX / "reference_outputs.json").read_text(encoding="utf-8"))["prompt_ids"]
MIN_FREE_BYTES = 512 * 2**20
MODEL_BYTES = 427_264  # index total_size of the golden fixture
CUDA = torch.cuda.is_available() and torch.cuda.device_count() > 0


def usable_devices() -> list[int]:
    if not CUDA:
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        try:
            if torch.cuda.mem_get_info(i)[0] >= MIN_FREE_BYTES:
                out.append(i)
        except RuntimeError:
            pass
    return out


def settle(dev: int) -> tuple[int, int]:
    gc.collect()
    torch.cuda.synchronize(dev)
    return torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)


def clear_cublas() -> None:
    torch._C._cuda_clearCublasWorkspaces()  # drops the process-lifetime cuBLAS workspace tensors
    gc.collect()
    torch.cuda.empty_cache()


def one_cycle(be: TorchCudaBackend, dev: int, path: Path, prompt=PROMPT):
    """load -> infer -> unload. Returns (handle, host_logits). The handle stays referenced on purpose."""
    with open_tensor_source(path) as src:
        h = be.load_model(src, {})
        out = be.forward(h, list(prompt))
        assert out.device.type == "cuda" and out.device.index == dev, out.device
        torch.cuda.synchronize(dev)
        host = out.detach().cpu()
        del out
        be.unload_model(h)
    return h, host


def inject_oom_once(model) -> None:
    """Make model.forward raise a simulated CUDA OOM on its first call only.

    Lives in its own frame so the test body keeps no reference to the model via the closure.
    """
    real = model.forward
    state = {"n": 0}

    def flaky(ids):
        state["n"] += 1
        if state["n"] == 1:
            raise torch.cuda.OutOfMemoryError("simulated CUDA OOM (test injection)")
        return real(ids)

    model.forward = flaky


_ABS0: dict[int, int] = {}


class GpuCleanup(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.devices = usable_devices()
        if not cls.devices:
            raise unittest.SkipTest("no CUDA device with >=512 MiB free")
        for d in cls.devices:
            _ABS0[d] = torch.cuda.memory_allocated(d)

    def _each(self):
        for dev in self.devices:
            for label, path in SOURCES.items():
                with self.subTest(device=dev, source=label):
                    yield dev, label, path

    def test_ten_cycles_return_allocated_memory_to_baseline_exactly(self) -> None:
        for dev, label, path in self._each():
            be = TorchCudaBackend(device=f"cuda:{dev}")
            one_cycle(be, dev, path)  # warm-up (cuBLAS workspace, kernels)
            base_alloc, base_res = settle(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            for i in range(10):
                h, host = one_cycle(be, dev, path)
                alloc, res = settle(dev)
                self.assertEqual(alloc, base_alloc, f"cycle {i}: {alloc - base_alloc:+d} bytes retained after unload")
                self.assertLessEqual(res, base_res, f"cycle {i}: reserved pool grew {res - base_res:+d}")
                self.assertEqual(tuple(host.shape)[-1], 256)
                self.assertTrue(torch.isfinite(host).all())
            self.assertEqual(be._handles, {}, "backend still tracks handles")
            self.assertLess(torch.cuda.max_memory_allocated(dev) - base_alloc, 64 * 2**20, "peak use unexpectedly large")

    def test_zero_retained_after_clearing_the_cublas_workspace(self) -> None:
        for dev, label, path in self._each():
            be = TorchCudaBackend(device=f"cuda:{dev}")
            before = torch.cuda.memory_allocated(dev)
            for _ in range(10):
                one_cycle(be, dev, path)
            alloc, _ = settle(dev)
            workspace = alloc - before
            self.assertLessEqual(workspace, 16 * 2**20, "more than a cuBLAS workspace is retained")
            self.assertLess(workspace, MODEL_BYTES * 100)
            clear_cublas()
            alloc, res = settle(dev)
            self.assertEqual(alloc, _ABS0[dev], f"{alloc - _ABS0[dev]:+d} bytes still allocated after workspace clear")
            self.assertEqual(res - torch.cuda.memory_reserved(dev), 0)

    def test_weights_are_freed_by_unload_itself_not_by_garbage_collection(self) -> None:
        for dev, label, path in self._each():
            be = TorchCudaBackend(device=f"cuda:{dev}")
            one_cycle(be, dev, path)
            base, _ = settle(dev)
            with open_tensor_source(path) as src:
                h = be.load_model(src, {})
                loaded, _ = settle(dev)
                self.assertGreaterEqual(loaded - base, MODEL_BYTES * 0.9, "model did not occupy GPU memory")
                ref = weakref.ref(h.model)
                be.unload_model(h)
                gc.disable()
                try:
                    torch.cuda.synchronize(dev)
                    immediately = torch.cuda.memory_allocated(dev)
                finally:
                    gc.enable()
                self.assertEqual(immediately, base, "weights still resident right after unload (no gc)")
                self.assertIsNone(h.model, "handle still references the model")
                self.assertIsNone(ref(), "model object still alive after unload")

    def test_double_unload_and_unknown_handle_are_rejected_without_side_effects(self) -> None:
        dev = self.devices[0]
        be = TorchCudaBackend(device=f"cuda:{dev}")
        h, _ = one_cycle(be, dev, SOURCES["single_safetensors"])
        base, _ = settle(dev)
        with self.assertRaises(ValueError):
            be.unload_model(h)
        with self.assertRaises(ValueError):
            be.unload_model(object())
        with self.assertRaises(ValueError):
            be.forward(h, PROMPT)
        self.assertEqual(settle(dev)[0], base)

    def test_error_paths_do_not_retain_gpu_memory(self) -> None:
        dev = self.devices[0]
        path = SOURCES["single_safetensors"]
        be = TorchCudaBackend(device=f"cuda:{dev}", policy="error")
        one_cycle(be, dev, path)
        base, _ = settle(dev)
        with open_tensor_source(path) as src:
            h = be.load_model(src, {})
            with self.assertRaises(ValueError):
                be.forward(h, [])  # host-side validation failure
            inject_oom_once(h.model)
            with self.assertRaises(AtlasOOMError):
                be.forward(h, PROMPT)
            self.assertGreaterEqual(h.cache_clears, 1)
            self.assertEqual(be.forward(h, PROMPT).device.index, dev)  # runtime survived
            be.unload_model(h)
        self.assertEqual(settle(dev)[0], base, "OOM + recovery path retained GPU memory")

    def test_cpu_fallback_releases_gpu_weights_before_unload(self) -> None:
        dev = self.devices[0]
        path = SOURCES["single_safetensors"]
        be = TorchCudaBackend(device=f"cuda:{dev}", policy="cpu")
        one_cycle(be, dev, path)
        base, _ = settle(dev)
        with open_tensor_source(path) as src:
            h = be.load_model(src, {})
            inject_oom_once(h.model)
            out = be.forward(h, PROMPT)
            self.assertEqual(out.device.type, "cpu")
            self.assertTrue(h.fallback_used)
            torch.cuda.empty_cache()
            self.assertLessEqual(settle(dev)[0] - base, 1 * 2**20, "weights stayed on the GPU after CPU fallback")
            be.unload_model(h)
        self.assertEqual(settle(dev)[0], base)

    def test_forty_cycles_with_varying_prompts_show_no_slow_leak(self) -> None:
        dev = self.devices[0]
        path = SOURCES["sharded_safetensors"]
        be = TorchCudaBackend(device=f"cuda:{dev}")
        one_cycle(be, dev, path)
        base, _ = settle(dev)
        seen = set()
        for i in range(40):
            prompt = [(PROMPT[j % len(PROMPT)] + i) % 256 for j in range(1 + i % 12)]
            one_cycle(be, dev, path, prompt)
            seen.add(settle(dev)[0])
        self.assertEqual(seen, {base}, f"allocated memory drifted: {sorted(seen)}")

    # -- negative controls: the detector can fail ----------------------------------------------------------
    def test_control_detector_sees_a_retained_tensor_and_a_retained_model(self) -> None:
        dev = self.devices[0]
        be = TorchCudaBackend(device=f"cuda:{dev}")
        one_cycle(be, dev, SOURCES["single_safetensors"])
        base, _ = settle(dev)
        leaked = [torch.empty(1 << 20, dtype=torch.uint8, device=f"cuda:{dev}")]
        self.assertEqual(settle(dev)[0] - base, 1 << 20)
        leaked.clear()
        self.assertEqual(settle(dev)[0], base)
        with open_tensor_source(SOURCES["single_safetensors"]) as src:
            h = be.load_model(src, {})
            kept = h.model  # a leak: someone keeps the model after "unload"
            be.unload_model(h)
            self.assertGreater(settle(dev)[0] - base, MODEL_BYTES * 0.9, "control failed: retained model not detected")
            del kept
        self.assertEqual(settle(dev)[0], base)


def main() -> int:
    if not CUDA:
        print("ATLAS-135 SKIP (no CUDA device; nothing was verified)")
        return 2
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GpuCleanup)
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    ok = result.wasSuccessful() and result.testsRun >= 8 and not result.skipped
    devs = usable_devices()
    print(f"ATLAS-135 {'PASS' if ok else 'FAIL'} ({result.testsRun} tests, {len(result.skipped)} skipped, devices={devs})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

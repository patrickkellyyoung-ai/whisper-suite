"""CPU fallback dispatcher tests use injected probes, never simulated inference."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.cpu_fallback import CpuFallbackDispatcher


class Backend:
    def __init__(self, label: str, available: bool = True):
        self.label, self.available = label, available

    def name(self):
        return self.label

    def is_available(self):
        return self.available

    def device_info(self):
        return {"name": self.label, "available": self.available}

    def load_model(self, source, profile):
        return (source, profile, self.label)


def test_no_gpu_selects_cpu_and_preserves_reason():
    cpu, cuda = Backend("cpu-native"), Backend("native-cuda")
    decision = CpuFallbackDispatcher(cpu_backend=cpu, cuda_backend=cuda,
                                     cuda_probe=lambda: (False, "no CUDA device")).select()
    assert decision.backend is cpu
    assert decision.reason == "CPU fallback: no CUDA device"
    assert not decision.cuda_available and decision.cpu_available


def test_cuda_selection_requires_bridge_and_real_backend():
    cpu, cuda = Backend("cpu-native"), Backend("native-cuda")
    dispatcher = CpuFallbackDispatcher(cpu_backend=cpu, cuda_backend=cuda,
                                       cuda_probe=lambda: (True, "NVRTC initialized"))
    decision = dispatcher.select(prefer="auto")
    assert decision.backend is cuda and decision.cuda_available
    cuda.available = False
    decision = dispatcher.select(prefer="cuda")
    assert decision.backend is cpu and not decision.cuda_available
    assert "native CUDA model backend is unavailable" in decision.reason


def test_explicit_cpu_and_environment_override_skip_cuda_probe():
    cpu, cuda = Backend("cpu-native"), Backend("native-cuda")
    def unexpected_probe():
        raise AssertionError("CUDA probe should be skipped")
    dispatcher = CpuFallbackDispatcher(cpu_backend=cpu, cuda_backend=cuda, cuda_probe=unexpected_probe)
    assert dispatcher.select(prefer="cpu").backend is cpu
    with patch.dict(os.environ, {"ATLAS_DISABLE_CUDA": "1"}):
        decision = dispatcher.select()
    assert decision.backend is cpu and "disabled" in decision.reason


def test_invalid_preference_and_model_load():
    cpu = Backend("cpu-native")
    dispatcher = CpuFallbackDispatcher(cpu_backend=cpu, cuda_backend=Backend("native-cuda"),
                                       cuda_probe=lambda: (False, "no device"))
    try:
        dispatcher.select(prefer="tpu")
    except ValueError as exc:
        assert "prefer" in str(exc)
    else:
        raise AssertionError("unsupported preference must be rejected")
    backend, handle, decision = dispatcher.load_model("model.gguf", {"threads": 2})
    assert backend is cpu and handle == ("model.gguf", {"threads": 2}, "cpu-native")
    assert decision.backend is cpu


def main() -> int:
    test_no_gpu_selects_cpu_and_preserves_reason()
    test_cuda_selection_requires_bridge_and_real_backend()
    test_explicit_cpu_and_environment_override_skip_cuda_probe()
    test_invalid_preference_and_model_load()
    print("SILICON-018 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

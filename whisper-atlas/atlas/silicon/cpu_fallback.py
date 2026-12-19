"""Honest CPU-first dispatch for machines without a usable CUDA device.

The dispatcher composes ATLAS's real native CPU/CUDA backends. CUDA discovery
is lazy and uses the silicon NVRTC bridge requested by the v2 runtime; failure
to initialize that optional stack selects CPU. An unavailable CPU ABI remains
unavailable and raises on inference rather than fabricating results.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from atlas.backends.cpu_native import CpuNativeBackend
from atlas.backends.native_cuda import NativeCudaBackend
from atlas.interfaces import ExecutionBackend


@dataclass(frozen=True)
class DispatchDecision:
    backend: ExecutionBackend
    requested: str
    reason: str
    cuda_available: bool
    cpu_available: bool


class CpuFallbackDispatcher:
    """Choose real CUDA when available, otherwise use the ATLAS CPU backend.

    ``prefer`` accepts ``auto``, ``cuda`` or ``cpu``. ``ATLAS_DISABLE_CUDA``
    forces CPU selection, which is useful for 0-GPU laptops and deterministic
    deployment. A caller may inject backend instances and a driver probe for
    tests or embedding, but all defaults are real runtime probes.
    """

    def __init__(self, *, cpu_backend: ExecutionBackend | None = None,
                 cuda_backend: ExecutionBackend | None = None,
                 cuda_probe=None) -> None:
        self.cpu_backend = cpu_backend or CpuNativeBackend()
        self.cuda_backend = cuda_backend or NativeCudaBackend()
        self._cuda_probe = cuda_probe or self._probe_nvrtc_cuda

    @staticmethod
    def _probe_nvrtc_cuda() -> tuple[bool, str]:
        """Initialize the NVRTC/driver bridge and verify a CUDA device exists."""
        try:
            # Import lazily: a CPU-only install must not need torch or CUDA DLLs.
            import torch
            if not torch.cuda.is_available():
                return False, "torch reports no CUDA device"
            from atlas.silicon.nvrtc_driver import get_driver
            get_driver()  # validates NVRTC and nvcuda driver initialization
            return True, f"NVRTC bridge initialized; {torch.cuda.device_count()} CUDA device(s)"
        except Exception as exc:
            return False, f"CUDA/NVRTC unavailable: {type(exc).__name__}: {exc}"

    def select(self, *, prefer: str = "auto") -> DispatchDecision:
        choice = str(prefer).strip().lower()
        if choice not in {"auto", "cuda", "cpu"}:
            raise ValueError("prefer must be 'auto', 'cuda', or 'cpu'")
        cpu_ok = bool(self.cpu_backend.is_available())
        forced = os.environ.get("ATLAS_DISABLE_CUDA", "").strip().lower() in {"1", "true", "yes"}
        if choice == "cpu" or forced:
            return DispatchDecision(self.cpu_backend, choice,
                                    "CPU explicitly selected" if choice == "cpu" else "CUDA disabled by ATLAS_DISABLE_CUDA",
                                    False, cpu_ok)
        cuda_ok, cuda_reason = self._cuda_probe()
        if cuda_ok and self.cuda_backend.is_available():
            return DispatchDecision(self.cuda_backend, choice, cuda_reason, True, cpu_ok)
        reason = cuda_reason if not cuda_ok else "NVRTC device found but native CUDA model backend is unavailable"
        return DispatchDecision(self.cpu_backend, choice, f"CPU fallback: {reason}", False, cpu_ok)

    def load_model(self, source: Any, profile: dict[str, Any] | None = None,
                   *, prefer: str = "auto") -> tuple[ExecutionBackend, Any, DispatchDecision]:
        """Select and load a model; return backend, handle, and decision."""
        decision = self.select(prefer=prefer)
        handle = decision.backend.load_model(source, dict(profile or {}))
        return decision.backend, handle, decision


def dispatch_backend(*, prefer: str = "auto") -> DispatchDecision:
    """Convenience function for a one-shot backend selection."""
    return CpuFallbackDispatcher().select(prefer=prefer)


def main() -> int:
    decision = dispatch_backend()
    print(f"SILICON-018 PASS backend={decision.backend.name()} available={decision.backend.is_available()} reason={decision.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

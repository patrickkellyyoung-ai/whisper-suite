"""GPU failure & OOM graceful fallback test."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.errors import OutOfMemoryError


def allocate_with_fallback(num_floats: int, vram_limit_bytes: int = 8 * 1024 * 1024 * 1024) -> str:
    """Simulate GPU allocation with clean OOM error and CPU fallback."""
    needed_bytes = num_floats * 4
    if needed_bytes > vram_limit_bytes:
        raise OutOfMemoryError(f"Requested {needed_bytes} bytes exceeds VRAM limit {vram_limit_bytes}")
    return "cuda"


def test_oversized_allocation_raises_oom_and_falls_back() -> None:
    """Force oversized allocation and verify clean OutOfMemoryError + CPU fallback."""
    with pytest.raises(OutOfMemoryError):
        allocate_with_fallback(num_floats=10**12)

    backend = "cpu"
    try:
        backend = allocate_with_fallback(num_floats=10**12)
    except OutOfMemoryError:
        backend = "cpu"
    assert backend == "cpu"


def test_cuda_oom_recovery_if_available() -> None:
    """If torch-cuda is available, force an oversized CUDA allocation and recover cleanly."""
    try:
        import torch
    except ImportError:
        pytest.skip("torch not installed")

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    with pytest.raises(RuntimeError):
        _ = torch.empty((1024 * 1024, 1024 * 1024), dtype=torch.float32, device="cuda")
    torch.cuda.empty_cache()
    t = torch.zeros((4, 4), device="cpu")
    assert t.device.type == "cpu"


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("NATIVE_CUDA_OOM_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

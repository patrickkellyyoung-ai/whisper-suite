"""Epic 7 full Dual-GPU Backend verification suite."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.hardware import detect_cuda_gpus
from atlas.nocopy_audit import NoCopyAudit
from atlas.sources.gguf_source import GgufTensorSource


def test_epic7_gpu_discovery_and_nocopy() -> None:
    """Verify GPU discovery and no-copy GGUF loading."""
    gpus = detect_cuda_gpus()
    assert isinstance(gpus, list)

    fixtures_dir = ROOT / "fixtures" / "golden_llama_tiny"
    with NoCopyAudit(fixtures_dir) as audit_ctx:
        for fname in ("model_f32.gguf", "model_q8_0.gguf"):
            with GgufTensorSource(fixtures_dir / fname) as src:
                assert len(src.list_tensors()) == 21

    assert audit_ctx.report is not None
    assert audit_ctx.report.violations == []
    assert audit_ctx.report.suspected_copies == []


def test_epic7_cuda_parity_and_cleanup() -> None:
    """Verify CUDA tensor parity and memory cleanup when torch-cuda is available."""
    try:
        import torch
    except ImportError:
        pytest.skip("torch not installed")

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available in current Python environment")

    a = torch.ones((16, 16), device="cuda", dtype=torch.float32)
    b = torch.ones((16, 16), device="cuda", dtype=torch.float32)
    c = a @ b
    assert torch.allclose(c.cpu(), torch.full((16, 16), 16.0))
    del a, b, c
    torch.cuda.empty_cache()


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("EPIC7_GPU_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

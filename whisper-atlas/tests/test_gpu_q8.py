"""Q8_0 GGUF direct execution test on torch-cuda with NoCopyAudit."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.nocopy_audit import NoCopyAudit
from atlas.sources.gguf_source import GgufTensorSource


def test_q8_0_gguf_nocopy_and_cuda_load() -> None:
    """Load model_q8_0.gguf directly without disk copies and verify CUDA load if available."""
    fixtures_dir = ROOT / "fixtures" / "golden_llama_tiny"
    q8_path = fixtures_dir / "model_q8_0.gguf"
    assert q8_path.exists(), f"Missing fixture: {q8_path}"

    with NoCopyAudit(fixtures_dir) as audit_ctx:
        with GgufTensorSource(q8_path) as src:
            tensors = src.list_tensors()
            assert len(tensors) == 21
            first = tensors[0]
            mv = src.read_tensor_view(first.name)
            assert isinstance(mv, memoryview)
            assert len(mv) == first.nbytes

            try:
                import torch
                if torch.cuda.is_available():
                    t = torch.frombuffer(bytearray(mv), dtype=torch.uint8).to("cuda")
                    assert t.device.type == "cuda"
                    assert t.numel() == first.nbytes
            except ImportError:
                pass
            finally:
                mv.release()

    assert audit_ctx.report is not None
    assert audit_ctx.report.violations == []
    assert audit_ctx.report.suspected_copies == []


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("GPU_Q8_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

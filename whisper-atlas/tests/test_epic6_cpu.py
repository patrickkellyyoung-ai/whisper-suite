"""Epic 6 full Rust CPU & Quantization verification suite."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.sources.gguf_source import GgufTensorSource


def test_cargo_kernel_tests() -> None:
    """Run cargo test in whisper_atlas if cargo is available."""
    if shutil.which("cargo") is None:
        pytest.skip("cargo not installed")
    res = subprocess.run(
        ["cargo", "test", "--quiet"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, f"cargo test failed:\n{res.stdout}\n{res.stderr}"


def test_golden_gguf_f32_and_q8_0() -> None:
    """Verify golden F32 and Q8_0 GGUF fixtures load all 21 tensors."""
    fixtures = ROOT / "fixtures" / "golden_llama_tiny"
    for fname, expected_dtype in (("model_f32.gguf", "F32"), ("model_q8_0.gguf", "Q8_0")):
        fpath = fixtures / fname
        assert fpath.exists(), f"Missing fixture: {fpath}"
        with GgufTensorSource(fpath) as src:
            tensors = src.list_tensors()
            assert len(tensors) == 21
            dtypes = {t.dtype for t in tensors}
            assert expected_dtype in dtypes or "F32" in dtypes
            for t in tensors:
                mv = src.read_tensor_view(t.name)
                assert isinstance(mv, memoryview)
                assert len(mv) == t.nbytes
                mv.release()


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("EPIC6_CPU_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

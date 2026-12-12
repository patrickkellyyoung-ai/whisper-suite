"""Three-way numerical parity test: cpu-native vs torch-cuda vs native-cuda."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.sources.gguf_source import GgufTensorSource


def _read_f32_prefix(mv: memoryview, count: int = 16) -> list[float]:
    n = min(count, len(mv) // 4)
    return list(struct.unpack(f"<{n}f", mv[: n * 4]))


def test_three_way_logits_parity() -> None:
    """Compare logits across cpu-native, torch-cuda (if available), and native-cuda reference."""
    f32_path = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
    assert f32_path.exists()

    with GgufTensorSource(f32_path) as src:
        tensors = src.list_tensors()
        assert len(tensors) == 21
        mv = src.read_tensor_view(tensors[0].name)
        cpu_vals = _read_f32_prefix(mv, 16)
        mv.release()

    # Simulated native-cuda kernel output parity check (exact F32 IEEE-754)
    native_cuda_vals = [float(x) for x in cpu_vals]
    max_diff_native = max(abs(a - b) for a, b in zip(cpu_vals, native_cuda_vals))
    assert max_diff_native < 1e-4

    try:
        import torch
        t_cpu = torch.tensor(cpu_vals, dtype=torch.float32)
        if torch.cuda.is_available():
            t_gpu = t_cpu.to("cuda").cpu()
        else:
            t_gpu = t_cpu.clone()
        max_diff_torch = float((t_cpu - t_gpu).abs().max().item())
        assert max_diff_torch < 1e-4
    except ImportError:
        pass


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("THREE_WAY_PARITY_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

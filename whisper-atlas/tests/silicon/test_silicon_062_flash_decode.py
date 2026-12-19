"""Live CUDA accuracy and validation tests for streaming decode attention."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.flash_decode_cu import FLASH_DECODE_CU, flash_decode  # noqa: E402


def _reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               window: int = 0, scale: float | None = None) -> torch.Tensor:
    batch, heads, dim = q.shape
    kv_heads, seq = k.shape[1], k.shape[2]
    grouped = heads // kv_heads
    start = max(0, seq - window) if window else 0
    factor = scale if scale is not None else dim ** -0.5
    result = torch.empty_like(q)
    for b in range(batch):
        for h in range(heads):
            kh = h // grouped
            scores = torch.mv(k[b, kh, start:].contiguous(), q[b, h]) * factor
            result[b, h] = torch.softmax(scores, dim=0) @ v[b, kh, start:]
    return result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires live CUDA GPU")
@pytest.mark.parametrize("device_index", range(torch.cuda.device_count()))
@pytest.mark.parametrize("kv_heads,window", [(2, 0), (1, 5)])
def test_gqa_mqa_decode_matches_torch(device_index: int, kv_heads: int, window: int):
    torch.manual_seed(6200 + device_index + kv_heads)
    device = torch.device("cuda", device_index)
    batch, q_heads, seq, dim = 2, 4, 11, 32
    q = torch.randn(batch, q_heads, dim, device=device)
    k = torch.randn(batch, kv_heads, seq, dim, device=device)
    v = torch.randn(batch, kv_heads, seq, dim, device=device)
    actual = flash_decode(q, k, v, sliding_window=window)
    expected = _reference(q, k, v, window)
    diff = float((actual - expected).abs().max().cpu())
    print(f"[FLASH DECODE PASS] cuda:{device_index} kv_heads={kv_heads} window={window} max_diff={diff:.2e}")
    assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-5), diff


def test_rejects_bad_shapes_cpu_and_window():
    q = torch.zeros(1, 3, 8)
    k = torch.zeros(1, 2, 4, 8)
    v = torch.zeros_like(k)
    with pytest.raises(ValueError, match="divisible"):
        flash_decode(q, k, v)
    with pytest.raises(ValueError, match="requires CUDA"):
        flash_decode(torch.zeros(1, 2, 8), torch.zeros(1, 1, 4, 8), torch.zeros(1, 1, 4, 8))
    if torch.cuda.is_available():
        dev = torch.device("cuda", 0)
        with pytest.raises(ValueError, match="nonnegative"):
            flash_decode(torch.zeros(1, 1, 8, device=dev), torch.zeros(1, 1, 4, 8, device=dev),
                         torch.zeros(1, 1, 4, 8, device=dev), sliding_window=-1)


def test_kernel_is_streaming_online_softmax_without_attention_matrix():
    assert "expf(score - next_m)" in FLASH_DECODE_CU
    assert "alpha * acc + beta * vrow[d]" in FLASH_DECODE_CU
    assert "probability_matrix" not in FLASH_DECODE_CU
    assert "llama" not in FLASH_DECODE_CU.lower()


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-062 PASS: GQA/MQA streaming CUDA decode attention")
    print("SILICON062_FLASH_DECODE_OK")


if __name__ == "__main__":
    main()

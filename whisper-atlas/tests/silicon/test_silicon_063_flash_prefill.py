"""Live CUDA accuracy tests for tiled online-softmax attention prefill."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.flash_prefill_cu import FLASH_PREFILL_CU, flash_prefill  # noqa: E402


def _reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               causal: bool, window: int) -> torch.Tensor:
    batch, heads, q_len, dim = q.shape
    kv_heads, kv_len = k.shape[1], k.shape[2]
    grouped = heads // kv_heads
    out = torch.empty_like(q)
    for b in range(batch):
        for h in range(heads):
            kh = h // grouped
            for qi in range(q_len):
                end = kv_len - q_len + qi if causal else kv_len - 1
                start = max(0, end - window + 1) if window else 0
                keys = k[b, kh, start:end + 1]
                values = v[b, kh, start:end + 1]
                score = torch.mv(keys.contiguous(), q[b, h, qi]) * (dim ** -0.5)
                out[b, h, qi] = torch.softmax(score, dim=0) @ values
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires live CUDA GPU")
@pytest.mark.parametrize("device_index", range(torch.cuda.device_count()))
@pytest.mark.parametrize("causal,window", [(True, 0), (True, 3), (False, 2)])
def test_prefill_matches_reference(device_index: int, causal: bool, window: int):
    torch.manual_seed(6300 + device_index + window)
    device = torch.device("cuda", device_index)
    batch, q_heads, kv_heads, q_len, kv_len, dim = 1, 4, 2, 5, 8, 16
    q = torch.randn(batch, q_heads, q_len, dim, device=device)
    k = torch.randn(batch, kv_heads, kv_len, dim, device=device)
    v = torch.randn(batch, kv_heads, kv_len, dim, device=device)
    actual = flash_prefill(q, k, v, causal=causal, sliding_window=window)
    expected = _reference(q, k, v, causal, window)
    diff = float((actual - expected).abs().max().cpu())
    print(f"[FLASH PREFILL PASS] cuda:{device_index} causal={causal} window={window} max_diff={diff:.2e}")
    assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-5), diff


def test_rejects_invalid_geometry_and_cpu():
    q = torch.zeros(1, 3, 2, 8)
    k = torch.zeros(1, 2, 2, 8)
    v = torch.zeros_like(k)
    with pytest.raises(ValueError, match="divisible"):
        flash_prefill(q, k, v)
    with pytest.raises(ValueError, match="kv_len >= q_len"):
        flash_prefill(torch.zeros(1, 2, 3, 8), torch.zeros(1, 1, 2, 8), torch.zeros(1, 1, 2, 8))
    with pytest.raises(ValueError, match="requires CUDA"):
        flash_prefill(torch.zeros(1, 2, 2, 8), torch.zeros(1, 1, 2, 8), torch.zeros(1, 1, 2, 8))


def test_kernel_uses_tiled_online_state_without_score_matrix():
    assert "tile += 16" in FLASH_PREFILL_CU
    assert "alpha * state[1] + beta" in FLASH_PREFILL_CU
    assert "alpha * acc + beta * vrow[d]" in FLASH_PREFILL_CU
    assert "probability_matrix" not in FLASH_PREFILL_CU
    assert "llama" not in FLASH_PREFILL_CU.lower()


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-063 PASS: tiled GQA/MQA CUDA prefill attention")
    print("SILICON063_FLASH_PREFILL_OK")


if __name__ == "__main__":
    main()

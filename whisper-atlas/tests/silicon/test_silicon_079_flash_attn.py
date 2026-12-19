"""Independent CPU-double PyTorch SDPA oracle for real CUDA attention."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch
from torch.nn import functional as F

from atlas.silicon.kernels.flash_decode_cu import flash_decode
from atlas.silicon.kernels.flash_prefill_cu import flash_prefill
from atlas.silicon.nvrtc_driver import get_driver


def _sdpa(q, k, v, *, causal, window, scale=None):
    q, k, v = (value.cpu().double() for value in (q, k, v))
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    queries, keys = q.shape[-2], k.shape[-2]
    end = torch.arange(queries) + keys - queries if causal else torch.full((queries,), keys - 1)
    positions = torch.arange(keys)[None, :]
    allowed = positions <= end[:, None]
    if window:
        allowed &= positions > end[:, None] - window
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0., scale=scale)


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_prefill_sdpa_causal_cached_prefix_and_noncausal(device):
    get_driver()
    generator = torch.Generator().manual_seed(79)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for batch, heads, kv_heads, queries, keys, width in ((2, 4, 2, 3, 19, 7),
                                                            (1, 4, 1, 17, 33, 33),
                                                            (1, 2, 2, 5, 5, 64)):
            q = torch.randn((batch, heads, queries, width), generator=generator)
            k = torch.randn((batch, kv_heads, keys, width), generator=generator)
            v = torch.randn(k.shape, generator=generator)
            for causal, window, scale in ((True, 0, None), (True, 5, .25), (False, 0, None)):
                expected = _sdpa(q, k, v, causal=causal, window=window, scale=scale)
                # Transposed storage forces owned contiguous kernel inputs.
                qc = q.transpose(-1, -2).contiguous().to(f"cuda:{device}").transpose(-1, -2)
                kc, vc = k.to(qc.device), v.to(qc.device)
                previous = torch.cuda.current_device()
                actual = flash_prefill(qc, kc, vc, causal=causal, sliding_window=window, scale=scale)
                assert torch.cuda.current_device() == previous
                torch.testing.assert_close(actual.cpu().double(), expected, atol=4e-6, rtol=4e-5)
    print(f"REAL_GPU_PREFILL_SDPA_OK device={device} shapes=3 causal_window_scale_modes=3")


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_decode_sdpa_and_final_prefill_row_agree(device):
    generator = torch.Generator().manual_seed(790)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for heads, kv_heads, keys, width in ((4, 2, 19, 7), (4, 1, 33, 33), (2, 2, 65, 256)):
            q = torch.randn((2, heads, 1, width), generator=generator)
            k = torch.randn((2, kv_heads, keys, width), generator=generator)
            v = torch.randn(k.shape, generator=generator)
            for window in (0, 1, 7):
                expected = _sdpa(q, k, v, causal=True, window=window, scale=.125)
                qc, kc, vc = (value.to(f"cuda:{device}") for value in (q, k, v))
                decoded = flash_decode(qc.squeeze(-2), kc, vc, sliding_window=window, scale=.125)
                prefilled = flash_prefill(qc, kc, vc, sliding_window=window, scale=.125).squeeze(-2)
                torch.testing.assert_close(decoded.cpu().double(), expected.squeeze(-2), atol=4e-6, rtol=4e-5)
                torch.testing.assert_close(decoded, prefilled, atol=1e-6, rtol=1e-6)
    print(f"REAL_GPU_DECODE_SDPA_OK device={device} shapes=3 windows=3 prefill_equivalence=True")


def test_zero_logits_have_analytical_causal_uniform_probabilities():
    assert torch.cuda.is_available(), "live CUDA required"
    q = torch.zeros((1, 2, 3, 7), device="cuda")
    k = torch.zeros((1, 1, 19, 7), device="cuda")
    v = torch.arange(19 * 7, device="cuda", dtype=torch.float32).reshape(1, 1, 19, 7)
    output = flash_prefill(q, k, v)
    expected = torch.stack([v[0, 0, :end].mean(0) for end in (17, 18, 19)]).expand(1, 2, 3, 7)
    torch.testing.assert_close(output, expected, atol=2e-5, rtol=2e-5)
    decoded = flash_decode(q[:, :, -1], k, v, sliding_window=1)
    torch.testing.assert_close(decoded, v[:, :, -1].expand_as(decoded), atol=0, rtol=0)


def test_invalid_float32_scale_and_window_rejected():
    q = torch.zeros((1, 1, 1, 7), device="cuda")
    k = torch.zeros((1, 1, 3, 7), device="cuda")
    for function, query in ((flash_prefill, q), (flash_decode, q.squeeze(-2))):
        for scale in (1e100, 1e-100, float("nan"), 0.):
            with pytest.raises(ValueError, match="scale"):
                function(query, k, k, scale=scale)
        for window in (True, 2**31):
            with pytest.raises(ValueError, match="window"):
                function(query, k, k, sliding_window=window)


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-079 acceptance requires live CUDA; no skip or mock")
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("SILICON_079_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())

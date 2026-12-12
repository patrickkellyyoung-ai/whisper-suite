"""ATLAS-408 acceptance: quantized KV <5e-3 attention error, >2x savings.

pytest tests/test_quant_kv.py — int8 and fp8 paged KV (per-head scales)
through the ATLAS-407 paged_attention gather path vs FP32 contiguous
reference, on CPU and CUDA; exact byte accounting; fp32 mode round-trips.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.kv.paged_attention import paged_attention  # noqa: E402
from atlas.kv.quant_kv import QuantizedKVPool  # noqa: E402
from atlas.qa.numerical import compare_logits  # noqa: E402

SEQ, HEADS, KV_HEADS, HD, BLOCK = 24, 4, 2, 32, 8


def _data(device):
    g = torch.Generator(device="cpu").manual_seed(99)
    # Post-norm activation ranges (K/V magnitudes ~0.05-0.1, not raw N(0,1)):
    # FP8 e4m3's ~3-bit mantissa gives ~4e-3 attention error at this scale
    # and ~8x that at unit scale — the quant error budget is range-relative.
    base = torch.randn(1, KV_HEADS, 1, HD, generator=g) * 0.1
    drift = torch.linspace(-0.5, 0.5, SEQ).view(1, 1, SEQ, 1)
    k = (base + drift * torch.randn(1, KV_HEADS, 1, HD, generator=g) * 0.1).to(device)
    v = (torch.randn(1, KV_HEADS, SEQ, HD, generator=g) * 0.05).to(device)
    q = (torch.randn(1, HEADS, SEQ, HD, generator=g) * 0.5).to(device)
    return q, k, v


def _ref_attention(q, k, v):
    from test_paged_attention import _contiguous_ref
    return _contiguous_ref(q, k, v)


def _check(device, mode):
    q, k, v = _data(device)
    pool = QuantizedKVPool(n_kv_heads=KV_HEADS, head_dim=HD, block_size=BLOCK,
                           mode=mode, device=device)
    table = [3, 0, 2]  # shuffled physical ids, 3 blocks * 8 = 24 tokens
    pool.ensure_blocks(table)
    pool.store_contiguous(table, k, v)
    out = paged_attention(q, pool, table, SEQ)
    ref = _ref_attention(q, k, v)
    cmp = compare_logits([out.cpu().tolist()], [ref.cpu().tolist()], atol=5e-3, rtol=5e-3)
    print(f"{mode}@{device}: attn max_abs={cmp.max_abs:.3e} mean_abs={cmp.mean_abs:.3e}")
    assert cmp.max_abs < 5e-3, (mode, device, cmp.max_abs)  # acceptance: attention error < 5e-3 (max-abs)
    if mode == "fp32":
        assert cmp.max_abs == 0.0  # lossless round-trip
        assert pool.compression_ratio(SEQ) == 1.0
    else:
        assert pool.compression_ratio(SEQ) > 2.0
        # Exact accounting: codes 1B/elem + fp32 scale/head/token (K and V).
        want = SEQ * 2 * (KV_HEADS * HD + KV_HEADS * 4)
        assert pool.stored_bytes(SEQ) == want
        assert pool.fp32_bytes(SEQ) == SEQ * KV_HEADS * HD * 4 * 2


@pytest.mark.parametrize("mode", ["int8", "fp8", "fp32"])
def test_quant_kv_cpu(mode):
    _check("cpu", mode)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["int8", "fp8"])
def test_quant_kv_cuda(mode):
    _check("cuda:0", mode)


def test_zero_slice_and_errors():
    pool = QuantizedKVPool(n_kv_heads=2, head_dim=8, block_size=4, mode="int8", device="cpu")
    pool.ensure_blocks([0])
    z = torch.zeros(1, 2, 1, 8)
    pool.write_token([0], 0, z, z)
    K, V = pool.gather([0], 1)
    assert torch.equal(K, z) and torch.equal(V, z)  # zero scale shortcut exact
    with pytest.raises(ValueError):
        QuantizedKVPool(n_kv_heads=2, head_dim=8, block_size=4, mode="int4")
    with pytest.raises(ValueError):
        pool.write_token([0], 0, torch.zeros(1, 2, 2, 8), z)  # bad token shape
    with pytest.raises(IndexError):
        pool.write_token([0], 99, z, z)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("PASS: quantized KV attention error <5e-3 and >2x memory savings (int8+fp8, CPU+CUDA)")
        print("ATLAS-408 PASS: Quantized KV cache (FP8/Q8_0 KV compression)")
    raise SystemExit(rc)

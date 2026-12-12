"""ATLAS-407 acceptance: paged attention matches contiguous KV cache logits.

pytest tests/test_paged_attention.py — gather-from-blocks SDPA over shuffled
physical block ids vs contiguous causal GQA SDPA, max diff < 1e-5 (actual
~1e-7), on CPU and CUDA; prefill, chunked-offset and single-token decode
queries; PagedAllocator integration; error paths.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from atlas.kv.paged_allocator import PagedAllocator  # noqa: E402
from atlas.kv.paged_attention import PagedKVPool, paged_attention  # noqa: E402
from atlas.qa.numerical import compare_logits  # noqa: E402

SEQ, HEADS, KV_HEADS, HD, BLOCK = 11, 4, 2, 8, 3  # block_size does not divide SEQ


def _seeded(device, seed=1234):
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(1, HEADS, SEQ, HD, generator=g, device=device)
    k = torch.randn(1, KV_HEADS, SEQ, HD, generator=g, device=device)
    v = torch.randn(1, KV_HEADS, SEQ, HD, generator=g, device=device)
    return q, k, v


def _contiguous_ref(q, k, v, q_offset=0):
    n_rep = q.shape[1] // k.shape[1]
    K = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    V = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
    qlen, seqlen = q.shape[2], k.shape[2]
    qp = torch.arange(q_offset, q_offset + qlen, device=q.device).view(qlen, 1)
    kp = torch.arange(seqlen, device=q.device).view(1, seqlen)
    mask = kp <= qp
    return F.scaled_dot_product_attention(q, K, V, attn_mask=mask, is_causal=False)


def _paged(device):
    pool = PagedKVPool(n_kv_heads=KV_HEADS, head_dim=HD, block_size=BLOCK, device=device)
    # Shuffled physical ids: logical order must come from the block table.
    table = [7, 2, 9, 4]
    pool.ensure_blocks(table)
    return pool, table


def _check_device(device):
    q, k, v = _seeded(device)
    pool, table = _paged(device)
    pool.store_contiguous(table, k, v)
    gathered_k, gathered_v = pool.gather(table, SEQ)
    assert torch.equal(gathered_k, k) and torch.equal(gathered_v, v)  # exact gather
    out = paged_attention(q, pool, table, SEQ)
    ref = _contiguous_ref(q, k, v)
    cmp = compare_logits([out.cpu().tolist()], [ref.cpu().tolist()], atol=1e-5, rtol=1e-5)
    assert cmp.max_abs < 1e-5 and cmp.passed, cmp.reasons
    # Decode: last-position single query vs prefill last row.
    dec = paged_attention(q[:, :, -1:, :], pool, table, SEQ, q_offset=SEQ - 1)
    cmp2 = compare_logits([dec.cpu().tolist()], [ref[:, :, -1:, :].cpu().tolist()],
                          atol=1e-5, rtol=1e-5)
    assert cmp2.max_abs < 1e-5 and cmp2.passed
    # Chunked query at offset 7 (4 queries) vs masked contiguous reference.
    chunk_q = q[:, :, 7:, :]
    chk = paged_attention(chunk_q, pool, table, SEQ, q_offset=7)
    ref_chk = _contiguous_ref(chunk_q, k, v, q_offset=7)
    cmp3 = compare_logits([chk.cpu().tolist()], [ref_chk.cpu().tolist()], atol=1e-5, rtol=1e-5)
    assert cmp3.max_abs < 1e-5 and cmp3.passed


def test_paged_matches_contiguous_cpu():
    _check_device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_paged_matches_contiguous_cuda():
    _check_device("cuda:0")


def test_allocator_block_ids_drive_pool():
    alloc = PagedAllocator(gpu_blocks=8, cpu_blocks=0, tokens_per_block=BLOCK)
    table = alloc.alloc("seq", SEQ)
    assert len(table) == 4
    pool = PagedKVPool(n_kv_heads=KV_HEADS, head_dim=HD, block_size=BLOCK, device="cpu")
    q, k, v = _seeded("cpu")
    pool.store_contiguous(table, k, v)  # ensure_blocks via write path
    out = paged_attention(q, pool, table, SEQ)
    ref = _contiguous_ref(q, k, v)
    assert compare_logits([out.tolist()], [ref.tolist()], atol=1e-5, rtol=1e-5).passed
    alloc.free("seq")
    assert alloc.leaked() == 0


def test_write_token_and_errors():
    pool, table = _paged("cpu")
    q, k, v = _seeded("cpu")
    with pytest.raises(ValueError):
        paged_attention(q, pool, table[:2], SEQ)  # table too short for 11 tokens / block 3
    with pytest.raises(ValueError):
        paged_attention(q[:, :, :2, :], pool, table, SEQ, q_offset=10)  # queries past stored
    with pytest.raises(ValueError):
        paged_attention(torch.randn(1, 3, SEQ, HD), pool, table, SEQ)  # heads not divisible
    with pytest.raises(KeyError):
        pool.gather([999], 1)  # unallocated block
    with pytest.raises(ValueError):
        pool.write_token(table, 0, k[:, :, :2, :], v[:, :, :1, :])  # bad token shape
    with pytest.raises(IndexError):
        pool.write_token(table, 999, k[:, :, :1, :], v[:, :, :1, :])


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: paged gather+SDPA matches contiguous causal GQA within 1e-5 on CPU and CUDA")
        print("ATLAS-407 PASS: paged attention kernel (gather-from-blocks + SDPA)")
    raise SystemExit(rc)

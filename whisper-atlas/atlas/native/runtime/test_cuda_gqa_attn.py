"""Tests for CUDA GQA attention, decode and prefill (ATLAS3-049).

GPU tests run the NVRTC-compiled kernels on a real CUDA device and compare with
the float64 oracle. Host tests cover the oracle semantics and input validation
and need no GPU.
"""

import os
import sys

import numpy as np
import pytest

WHISPER_ATLAS = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas"
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, WHISPER_ATLAS):
    if p not in sys.path:
        sys.path.insert(0, p)

import cuda_gqa_attn as ga  # noqa: E402

torch = pytest.importorskip("torch")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def rand(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def gpu(*arrays):
    return [torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in arrays]


def check(out_gpu, ref, atol=1e-4):
    got = out_gpu.cpu().numpy()
    np.testing.assert_allclose(got, ref, atol=atol, rtol=1e-4)


# ---- oracle semantics (host) ----------------------------------------------

def test_oracle_single_key_returns_that_value():
    q = rand((2, 1, 8), 1)
    k = rand((2, 1, 8), 2)
    v = rand((2, 1, 8), 3)
    out = ga.gqa_attention_reference(q, k, v, pos0=0, causal=False)
    np.testing.assert_allclose(out[:, 0, :], v[:, 0, :].astype(np.float64), rtol=1e-9)


def test_oracle_causal_first_token_sees_only_itself():
    q = rand((1, 4, 8), 4)
    k = rand((1, 4, 8), 5)
    v = rand((1, 4, 8), 6)
    out = ga.gqa_attention_reference(q, k, v, pos0=0, causal=True)
    np.testing.assert_allclose(out[0, 0], v[0, 0].astype(np.float64), rtol=1e-9)


def test_oracle_uniform_scores_average_values():
    q = np.zeros((1, 1, 4), dtype=np.float32)       # all scores equal -> uniform weights
    k = rand((1, 5, 4), 7)
    v = rand((1, 5, 4), 8)
    out = ga.gqa_attention_reference(q, k, v, causal=False)
    np.testing.assert_allclose(out[0, 0], v[0].mean(axis=0), rtol=1e-6)


def test_oracle_gqa_heads_in_a_group_share_kv():
    q = rand((4, 2, 8), 9)
    k = rand((2, 6, 8), 10)
    v = rand((2, 6, 8), 11)
    full = ga.gqa_attention_reference(q, k, v, causal=False)
    # heads 0,1 use kv 0 ; heads 2,3 use kv 1
    k_rep = np.repeat(k, 2, axis=0)
    v_rep = np.repeat(v, 2, axis=0)
    expanded = ga.gqa_attention_reference(q, k_rep, v_rep, causal=False)
    np.testing.assert_allclose(full, expanded, rtol=1e-12)


def test_oracle_rejects_bad_group_ratio():
    with pytest.raises(ga.GQAError):
        ga.gqa_attention_reference(rand((3, 1, 4), 1), rand((2, 2, 4), 2), rand((2, 2, 4), 3))


def test_oracle_decode_equals_last_row_of_prefill():
    H, Hkv, S, D = 4, 2, 7, 16
    q = rand((H, S, D), 12)
    k = rand((Hkv, S, D), 13)
    v = rand((Hkv, S, D), 14)
    prefill = ga.gqa_attention_reference(q, k, v, pos0=0, causal=True)
    decode = ga.gqa_attention_reference(q[:, -1:, :], k, v, pos0=S - 1, causal=True)
    np.testing.assert_allclose(decode[:, 0], prefill[:, -1], rtol=1e-12)


# ---- validation (host) -------------------------------------------------------

def test_validate_rejects_non_3d():
    t = torch.zeros(4)
    with pytest.raises(ga.GQAError, match="3-D"):
        ga._validate(t, t, t, True, 0)


def test_validate_rejects_cpu_tensor():
    t = torch.zeros(2, 3, 4)
    with pytest.raises(ga.GQAError, match="CUDA"):
        ga._validate(t, t, t, True, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA tensors")
def test_validate_rejects_negative_pos0_when_causal():
    t = torch.zeros(2, 3, 4, device="cuda")
    with pytest.raises(ga.GQAError, match="pos0"):
        ga._validate(t, t, t, True, -1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA tensors")
def test_validate_rejects_head_dim_mismatch():
    q = torch.zeros(2, 3, 8, device="cuda")
    k = torch.zeros(2, 5, 4, device="cuda")
    with pytest.raises(ga.GQAError, match="head dimension"):
        ga._validate(q, k, k.clone(), True, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA tensors")
def test_validate_rejects_non_group_multiple():
    q = torch.zeros(3, 1, 8, device="cuda")
    kv = torch.zeros(2, 4, 8, device="cuda")
    with pytest.raises(ga.GQAError, match="multiple"):
        ga._validate(q, kv, kv.clone(), True, 0)


# ---- GPU kernels --------------------------------------------------------------

@needs_cuda
def test_decode_single_query_matches_oracle():
    H, Hkv, S, D = 8, 2, 37, 64
    q = rand((H, 1, D), 21)
    k = rand((Hkv, S, D), 22)
    v = rand((Hkv, S, D), 23)
    ref = ga.gqa_attention_reference(q, k, v, pos0=S - 1, causal=True)
    out = ga.gqa_attention_cuda(*gpu(q, k, v), pos0=S - 1, causal=True)
    check(out, ref)


@needs_cuda
def test_prefill_causal_matches_oracle():
    H, Hkv, S, D = 4, 2, 24, 32
    q = rand((H, S, D), 31)
    k = rand((Hkv, S, D), 32)
    v = rand((Hkv, S, D), 33)
    ref = ga.gqa_attention_reference(q, k, v, pos0=0, causal=True)
    out = ga.gqa_attention_cuda(*gpu(q, k, v), pos0=0, causal=True)
    check(out, ref)


@needs_cuda
def test_prefill_non_causal_matches_oracle():
    H, Hkv, S, D = 2, 1, 10, 16
    q, k, v = rand((H, S, D), 41), rand((Hkv, S, D), 42), rand((Hkv, S, D), 43)
    ref = ga.gqa_attention_reference(q, k, v, causal=False)
    out = ga.gqa_attention_cuda(*gpu(q, k, v), causal=False)
    check(out, ref)


@needs_cuda
def test_chunked_prompt_with_offset_matches_oracle():
    # 6 new queries appended after 10 cached keys: pos0 = 10.
    H, Hkv, D = 4, 2, 32
    q = rand((H, 6, D), 51)
    k = rand((Hkv, 16, D), 52)
    v = rand((Hkv, 16, D), 53)
    ref = ga.gqa_attention_reference(q, k, v, pos0=10, causal=True)
    out = ga.gqa_attention_cuda(*gpu(q, k, v), pos0=10, causal=True)
    check(out, ref)


@needs_cuda
def test_more_keys_than_threads_exercises_strided_loops():
    H, Hkv, S, D = 2, 1, 300, 16     # 300 keys > 128 threads
    q = rand((H, 1, D), 61)
    k, v = rand((Hkv, S, D), 62), rand((Hkv, S, D), 63)
    ref = ga.gqa_attention_reference(q, k, v, pos0=S - 1, causal=True)
    out = ga.gqa_attention_cuda(*gpu(q, k, v), pos0=S - 1, causal=True)
    check(out, ref)


@needs_cuda
def test_single_key_returns_value_exactly():
    q, k, v = rand((2, 1, 8), 71), rand((2, 1, 8), 72), rand((2, 1, 8), 73)
    out = ga.gqa_attention_cuda(*gpu(q, k, v), causal=False)
    np.testing.assert_allclose(out.cpu().numpy(), v, atol=1e-6)


@needs_cuda
def test_custom_scale_is_applied():
    H, Hkv, S, D = 2, 1, 9, 8
    q, k, v = rand((H, 1, D), 81), rand((Hkv, S, D), 82), rand((Hkv, S, D), 83)
    ref = ga.gqa_attention_reference(q, k, v, causal=False, scale=0.5)
    out = ga.gqa_attention_cuda(*gpu(q, k, v), causal=False, scale=0.5)
    check(out, ref)


@needs_cuda
def test_gqa_group_matches_expanded_mha():
    H, Hkv, S, D = 4, 2, 12, 16
    q, k, v = rand((H, S, D), 91), rand((Hkv, S, D), 92), rand((Hkv, S, D), 93)
    grouped = ga.gqa_attention_cuda(*gpu(q, k, v), causal=True).cpu().numpy()
    expanded = ga.gqa_attention_cuda(*gpu(q, np.repeat(k, 2, 0), np.repeat(v, 2, 0)),
                                     causal=True).cpu().numpy()
    np.testing.assert_allclose(grouped, expanded, atol=1e-5)


@needs_cuda
def test_output_rows_sum_to_convex_combination_bounds():
    H, Hkv, S, D = 2, 1, 20, 8
    q, k = rand((H, 1, D), 101), rand((Hkv, S, D), 102)
    v = np.abs(rand((Hkv, S, D), 103))            # non-negative values
    out = ga.gqa_attention_cuda(*gpu(q, k, v), pos0=S - 1, causal=True).cpu().numpy()
    assert np.all(out >= -1e-6)
    assert np.all(out <= v.max() + 1e-5)


@needs_cuda
def test_repeated_launches_are_deterministic():
    H, Hkv, S, D = 4, 2, 15, 32
    q, k, v = rand((H, S, D), 111), rand((Hkv, S, D), 112), rand((Hkv, S, D), 113)
    a = ga.gqa_attention_cuda(*gpu(q, k, v), causal=True)
    b = ga.gqa_attention_cuda(*gpu(q, k, v), causal=True)
    assert torch.equal(a, b)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-049-R2 PASS")
    raise SystemExit(code)

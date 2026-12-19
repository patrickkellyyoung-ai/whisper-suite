"""Integration tests: 32-token native GPU decode (ATLAS3-080)."""

import os
import sys

import numpy as np
import pytest

RUNTIME = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\runtime"
for p in (RUNTIME, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

import pillar2_integration as p2  # noqa: E402

torch = pytest.importorskip("torch")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


@pytest.fixture(scope="module")
def model():
    return p2.make_model(seed=2026)


@needs_cuda
def test_generates_exactly_32_tokens(model):
    dec = p2.NativeDecoder(model, max_ctx=64)
    toks = dec.generate(p2.DEFAULT_PROMPT, 32)
    assert len(toks) == 32
    assert all(0 <= t < model["vocab"] for t in toks)


@needs_cuda
def test_gpu_decode_matches_float64_reference_tokens(model):
    dec = p2.NativeDecoder(model, max_ctx=64)
    gpu = dec.generate(p2.DEFAULT_PROMPT, 32)
    ref = p2.reference_generate(model, p2.DEFAULT_PROMPT, 32)
    assert gpu == ref


@needs_cuda
def test_prefill_logits_match_reference(model):
    dec = p2.NativeDecoder(model, max_ctx=64)
    dec.pos = 0
    got = dec.prefill(p2.DEFAULT_PROMPT).cpu().numpy().astype(np.float64)
    ref = p2.reference_logits(model, p2.DEFAULT_PROMPT)
    np.testing.assert_allclose(got, ref, atol=2e-3, rtol=2e-3)


@needs_cuda
def test_cached_decode_logits_equal_full_prefill(model):
    """Decoding token-by-token from the cache matches a single full-prefix prefill."""
    seq = p2.DEFAULT_PROMPT + [9, 21, 7]
    dec = p2.NativeDecoder(model, max_ctx=64)
    dec.pos = 0
    dec.prefill(p2.DEFAULT_PROMPT)
    last = None
    for tok in seq[len(p2.DEFAULT_PROMPT):]:
        last = dec.step(tok)
    full = p2.NativeDecoder(model, max_ctx=64)
    full.pos = 0
    ref_last = full.prefill(seq)
    np.testing.assert_allclose(last.cpu().numpy(), ref_last.cpu().numpy(), atol=2e-3, rtol=2e-3)


@needs_cuda
def test_generate_is_repeatable(model):
    dec = p2.NativeDecoder(model, max_ctx=64)
    a = dec.generate(p2.DEFAULT_PROMPT, 32)
    b = dec.generate(p2.DEFAULT_PROMPT, 32)
    assert a == b


@needs_cuda
def test_kv_cache_grows_by_one_per_decoded_token(model):
    dec = p2.NativeDecoder(model, max_ctx=64)
    dec.pos = 0
    dec.prefill(p2.DEFAULT_PROMPT)
    assert dec.pos == len(p2.DEFAULT_PROMPT)
    dec.step(5)
    assert dec.pos == len(p2.DEFAULT_PROMPT) + 1


@needs_cuda
def test_context_exhaustion_is_an_error(model):
    dec = p2.NativeDecoder(model, max_ctx=6)
    with pytest.raises(RuntimeError, match="exhausted"):
        dec.generate(p2.DEFAULT_PROMPT, 10)


@needs_cuda
def test_different_prompts_give_different_continuations(model):
    dec = p2.NativeDecoder(model, max_ctx=64)
    a = dec.generate([1, 2, 3], 8)
    b = dec.generate([60, 11, 30], 8)
    assert a != b


@needs_cuda
def test_second_model_seed_also_matches_reference():
    other = p2.make_model(seed=7, n_layers=3)
    dec = p2.NativeDecoder(other, max_ctx=64)
    assert dec.generate([4, 8], 16) == p2.reference_generate(other, [4, 8], 16)


def test_reference_generate_is_deterministic(model):
    a = p2.reference_generate(model, [1, 2], 5)
    b = p2.reference_generate(model, [1, 2], 5)
    assert a == b


def test_reference_logits_shape(model):
    assert p2.reference_logits(model, [1, 2, 3]).shape == (model["vocab"],)


def test_make_model_rejects_bad_head_ratio():
    with pytest.raises(ValueError, match="multiple"):
        p2.make_model(seed=1, n_heads=4, n_kv=3)


def test_make_model_rejects_bad_hidden_split():
    with pytest.raises(ValueError, match="divisible"):
        p2.make_model(seed=1, hidden=30, n_heads=4, n_kv=2)


@needs_cuda
def test_decoder_requires_cuda_device_string_is_cuda(model):
    dec = p2.NativeDecoder(model, max_ctx=8)
    assert dec.dev.startswith("cuda")


def test_script_entry_point_prints_pass_token(capsys):
    rc = p2.main() if torch.cuda.is_available() else None
    if rc is None:
        pytest.skip("no CUDA device")
    out = capsys.readouterr().out
    assert rc == 0
    assert p2.PASS_TOKEN in out


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-080-R2 PASS")
    raise SystemExit(code)

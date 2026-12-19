"""Tests for the bitmask logit filter (ATLAS3-093)."""

import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import grammar_mask as gm  # noqa: E402

torch = pytest.importorskip("torch")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


# ---- packing ----------------------------------------------------------------------

def test_pack_unpack_round_trip_random():
    rng = np.random.default_rng(0)
    for n in (1, 7, 8, 9, 63, 64, 65, 1000):
        a = rng.random(n) < 0.3
        assert np.array_equal(gm.unpack_bits(gm.pack_bits(a), n), a)


def test_bit_layout_is_little_endian_within_byte():
    a = np.zeros(10, dtype=bool)
    a[0] = True
    a[9] = True
    p = gm.pack_bits(a)
    assert p[0] == 0b00000001
    assert p[1] == 0b00000010


def test_packed_size_is_ceil_n_over_8():
    assert gm.pack_bits(np.ones(17, dtype=bool)).size == 3


def test_unpack_rejects_short_mask():
    with pytest.raises(gm.MaskError, match="too short"):
        gm.unpack_bits(np.zeros(1, np.uint8), 9)


def test_unpack_rejects_nonpositive_vocab():
    with pytest.raises(gm.MaskError):
        gm.unpack_bits(np.zeros(1, np.uint8), 0)


def test_pack_rejects_empty():
    with pytest.raises(gm.MaskError, match="empty"):
        gm.pack_bits(np.array([], dtype=bool))


# ---- allowed sets ----------------------------------------------------------------------

VOCAB = ["0", "1", "2", "a", "12", "3", "", "x"]


def digit_prefix_ok(s):
    return re.fullmatch(r"[0-9]{0,4}", s) is not None


def test_allowed_from_prefix_blocks_non_digits():
    a = gm.allowed_from_prefix(VOCAB, digit_prefix_ok, "")
    assert a[VOCAB.index("0")] and a[VOCAB.index("12")]
    assert not a[VOCAB.index("a")] and not a[VOCAB.index("x")]


def test_empty_token_text_is_never_allowed():
    a = gm.allowed_from_prefix(VOCAB, lambda s: True, "")
    assert not a[VOCAB.index("")]
    assert a[VOCAB.index("0")]


def test_prefix_context_restricts_further():
    # After "1234" no more digits fit the 4-digit prefix rule.
    a = gm.allowed_from_prefix(VOCAB, digit_prefix_ok, "1234", require_any=False)
    assert not a.any()


def test_dead_state_raises_by_default():
    with pytest.raises(gm.MaskError, match="dead state"):
        gm.allowed_from_prefix(VOCAB, digit_prefix_ok, "1234")


def test_allowed_matches_brute_force_check():
    rng = np.random.default_rng(3)
    vocab = ["".join(rng.choice(list("0123ab")) for _ in range(rng.integers(1, 4)))
             for _ in range(400)]
    for cur in ["", "1", "12", "4"]:
        a = gm.allowed_from_prefix(vocab, digit_prefix_ok, cur, require_any=False)
        expect = np.array([digit_prefix_ok(cur + t) for t in vocab])
        assert np.array_equal(a, expect)


# ---- masking ---------------------------------------------------------------------------

def test_apply_mask_sets_disallowed_to_minus_inf():
    logits = np.array([1.0, 2.0, 3.0, 4.0])
    allowed = np.array([True, False, True, False])
    out = gm.apply_mask(logits, allowed)
    assert out[0] == 1.0 and out[2] == 3.0
    assert np.isneginf(out[1]) and np.isneginf(out[3])


def test_apply_mask_does_not_modify_input():
    logits = np.array([1.0, 2.0])
    gm.apply_mask(logits, np.array([False, True]))
    assert logits.tolist() == [1.0, 2.0]


def test_apply_mask_shape_mismatch_rejected():
    with pytest.raises(gm.MaskError, match="shape"):
        gm.apply_mask(np.zeros(4), np.ones(5, dtype=bool))


def test_apply_mask_batched_rows_share_vocab_mask():
    logits = np.arange(12, dtype=float).reshape(3, 4)
    allowed = np.array([True, True, False, False])
    out = gm.apply_mask(logits, allowed)
    assert np.isneginf(out[:, 2:]).all()
    assert np.isfinite(out[:, :2]).all()


def test_constrained_argmax_ignores_higher_disallowed_logit():
    logits = np.array([10.0, 5.0, 1.0])
    allowed = np.array([False, True, True])
    assert gm.constrained_argmax(logits, allowed) == 1


def test_constrained_argmax_with_no_allowed_raises():
    with pytest.raises(gm.MaskError):
        gm.constrained_argmax(np.array([1.0, 2.0]), np.array([False, False]))


def test_unpacked_packed_mask_gives_same_argmax():
    rng = np.random.default_rng(5)
    logits = rng.standard_normal(257)
    allowed = rng.random(257) < 0.2
    allowed[42] = True
    direct = gm.constrained_argmax(logits, allowed)
    via_bits = gm.constrained_argmax(logits, gm.unpack_bits(gm.pack_bits(allowed), 257))
    assert direct == via_bits


# ---- torch / CUDA path ---------------------------------------------------------------

def test_torch_cpu_mask_matches_numpy():
    rng = np.random.default_rng(7)
    logits = rng.standard_normal(50).astype(np.float32)
    allowed = rng.random(50) < 0.4
    allowed[0] = True
    ref = gm.apply_mask(logits, allowed)
    got = gm.apply_mask(torch.as_tensor(logits), torch.as_tensor(allowed)).numpy()
    np.testing.assert_array_equal(np.isneginf(got), np.isneginf(ref))
    np.testing.assert_allclose(got[~np.isneginf(got)], ref[~np.isneginf(ref)], rtol=1e-6)


@needs_cuda
def test_cuda_mask_matches_cpu_mask():
    rng = np.random.default_rng(8)
    logits = rng.standard_normal(4096).astype(np.float32)
    allowed = rng.random(4096) < 0.1
    allowed[7] = True
    cpu = gm.apply_mask(torch.as_tensor(logits), torch.as_tensor(allowed)).numpy()
    gpu = gm.apply_mask(torch.as_tensor(logits, device="cuda"),
                        torch.as_tensor(allowed, device="cuda")).cpu().numpy()
    np.testing.assert_array_equal(np.isneginf(gpu), np.isneginf(cpu))
    np.testing.assert_allclose(gpu[~np.isneginf(gpu)], cpu[~np.isneginf(cpu)], rtol=1e-6)


@needs_cuda
def test_cuda_argmax_under_mask_is_allowed_token():
    rng = np.random.default_rng(9)
    logits = torch.as_tensor(rng.standard_normal(2048).astype(np.float32), device="cuda")
    allowed = torch.as_tensor(rng.random(2048) < 0.05, device="cuda")
    allowed[99] = True
    tok = int(torch.argmax(gm.apply_mask(logits, allowed)).item())
    assert bool(allowed[tok].item())


# ---- constrained decoding ----------------------------------------------------------------

def test_decode_produces_only_grammar_valid_text():
    vocab = ["1", "2", "3", "4", "0", "5", "a", "b", "<eos>"]
    eos = vocab.index("<eos>")
    rng = np.random.default_rng(11)

    def step(ids):
        return rng.standard_normal(len(vocab))

    def accepts(s):
        return re.fullmatch(r"[0-9]{0,3}", s) is not None

    def complete(s):
        return re.fullmatch(r"[0-9]{1,3}", s) is not None

    ids, text = gm.constrained_greedy_decode(step, vocab, accepts, complete, eos, 10)
    assert re.fullmatch(r"[0-9]{1,3}", text)
    assert vocab[eos] not in text


def test_decode_stops_on_eos_when_complete():
    vocab = ["7", "<eos>"]
    eos = 1

    def step(ids):
        return np.array([0.0, 5.0]) if ids else np.array([5.0, 0.0])

    ids, text = gm.constrained_greedy_decode(
        step, vocab, lambda s: re.fullmatch(r"7?", s) is not None,
        lambda s: s == "7", eos, 5)
    assert text == "7" and ids == [0]


def test_decode_never_emits_eos_on_empty_output():
    vocab = ["a", "<eos>"]
    eos = 1

    def step(ids):
        return np.array([0.0, 99.0])   # EOS strongly preferred

    ids, text = gm.constrained_greedy_decode(
        step, vocab, lambda s: s in ("", "a", "aa"), lambda s: s != "", eos, 2)
    assert text != ""


def test_decode_respects_token_budget():
    vocab = ["a", "<eos>"]

    def step(ids):
        return np.array([1.0, 0.0])

    ids, text = gm.constrained_greedy_decode(
        step, vocab, lambda s: True, lambda s: False, 1, 4)
    assert len(ids) == 4 and text == "aaaa"


def test_decode_dead_end_raises():
    vocab = ["x", "<eos>"]

    def step(ids):
        return np.array([0.0, 0.0])

    with pytest.raises(gm.MaskError):
        gm.constrained_greedy_decode(step, vocab, lambda s: False, lambda s: False, 1, 3)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-093-R2 PASS")
    raise SystemExit(code)

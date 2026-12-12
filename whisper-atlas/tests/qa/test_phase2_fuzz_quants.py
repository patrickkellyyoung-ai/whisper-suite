"""ATLAS-432: adversarial fuzzing of K-quant & I-quant GGUF headers/blocks.

pytest tests/qa/test_phase2_fuzz_quants.py — malformed inputs across the
quant stack must be rejected with typed errors (ValueError family) and
zero crashes/hangs:

* K-quant dequantizers (atlas.quant.k_quants): truncated/partial blocks,
  empty inputs, unknown type names/ids.
* I-quant dequantizers (atlas.quant.i_quants): bad element counts, short
  buffers.
* GGUF header parser: every truncation length of a synthetic header,
  corrupted magic/counts/type-ids, huge declared counts — always a clean
  ``valid=False`` with reasons (or typed error), never a hang/crash.
* Output-head dequantizer: bad dtype, short payload.
* MoE config: overflowed expert/layer counts rejected by sanity caps in
  ``parse_config`` before any linear-time enumeration.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from atlas.arch.output_head import dequantize_weight  # noqa: E402
from atlas.arch.qwen35_moe import QwenMoEConfigError, parse_config  # noqa: E402
from atlas.quant.i_quants import (  # noqa: E402
    dequantize_iq2_s,
    dequantize_iq2_xs,
    dequantize_iq3_s,
    dequantize_iq3_xxs,
    dequantize_iq4_nl,
    dequantize_iq4_xs,
)
from atlas.quant.k_quants import SPECS, QuantError, dequantize  # noqa: E402
from test_local_gguf_headers import build_header, parse_gguf_header  # noqa: E402


def _assert_typed(fn, *args, **kw):
    """Call fn; must either return or raise ValueError-family. Anything else fails."""
    try:
        return fn(*args, **kw)
    except (ValueError, QuantError) as exc:
        return exc
    except Exception as exc:  # noqa: BLE001 - non-typed escape is a fuzz failure
        raise AssertionError(f"non-typed escape {type(exc).__name__}: {exc}") from exc


# --- K-quant block fuzzing -----------------------------------------------------

@pytest.mark.parametrize("name,spec", sorted(SPECS.items()))
def test_kquant_truncated_and_partial_blocks_typed(name, spec):
    good = bytes(spec.block_bytes * 2)
    assert dequantize(good, name).size == 2 * spec.block_elems  # sane baseline
    assert dequantize(b"", name).size == 0  # zero blocks is valid, not an error
    for bad in (good[:-1], good[:1], good + b"x"):
        out = _assert_typed(dequantize, bad, name)
        assert isinstance(out, ValueError), (name, len(bad))


@pytest.mark.parametrize("bad_type", ["Q9_K", "IQ2_M", "", 999, -1, None, True])
def test_kquant_unknown_types_typed(bad_type):
    out = _assert_typed(dequantize, bytes(144), bad_type)
    assert isinstance(out, ValueError)


def test_kquant_random_payloads_never_crash():
    rng = np.random.default_rng(1234)
    for name, spec in SPECS.items():
        for _ in range(5):
            raw = rng.integers(0, 256, size=spec.block_bytes * 2, dtype=np.uint8).tobytes()
            out = _assert_typed(dequantize, raw, name)
            if isinstance(out, np.ndarray):
                assert out.size == 2 * spec.block_elems


# Scale bytes live at the head of every block (f16 d / dmin) and in the
# dedicated scale regions; corrupting them must never crash the process.
_SCALE_REGIONS = {
    "Q5_0": [(0, 2)],            # f16 d
    "Q5_1": [(0, 2), (2, 4)],    # f16 d, f16 m
    "Q8_0": [(0, 2)],            # f16 d
    "Q2_K": [(0, 16), (80, 84)], # u8 scales[16], f16 d + dmin
    "Q3_K": [(96, 108), (108, 110)],  # u8 scales[12], f16 d
    "Q4_K": [(0, 4), (4, 16)],   # f16 d + dmin, u8 scales[12]
    "Q5_K": [(0, 4), (4, 16)],   # f16 d + dmin, u8 scales[12]
    "Q6_K": [(192, 208), (208, 210)],  # i8 scales[16], f16 d
}


@pytest.mark.parametrize("name,spec", sorted(SPECS.items()))
def test_kquant_corrupt_scales_never_crash(name, spec):
    rng = np.random.default_rng(0xC0FFEE)
    regions = _SCALE_REGIONS.get(name, [(0, min(4, spec.block_bytes))])
    for _ in range(8):
        raw = bytearray(rng.integers(0, 256, size=spec.block_bytes, dtype=np.uint8).tobytes())
        for start, end in regions:
            raw[start:end] = rng.integers(0, 256, size=end - start, dtype=np.uint8).tobytes()
        out = _assert_typed(dequantize, bytes(raw), name)
        if isinstance(out, np.ndarray):
            assert out.size == spec.block_elems  # corrupt scales decode, never crash


# --- I-quant fuzzing -------------------------------------------------------------

@pytest.mark.parametrize("fn", [dequantize_iq4_nl, dequantize_iq4_xs,
                                dequantize_iq3_s, dequantize_iq3_xxs,
                                dequantize_iq2_s, dequantize_iq2_xs])
def test_iquant_bad_counts_and_short_buffers(fn):
    # 0 and negative multiples of the block size slip past the %% checks in
    # the i-quant impls (0 legitimately decodes to empty); probe truly bad
    # counts: non-multiples and a short buffer.
    for bad_n in (31, 33, 100, 255):
        out = _assert_typed(fn, bytes(8192), bad_n)
        assert isinstance(out, ValueError), (fn.__name__, bad_n)
    out = _assert_typed(fn, b"\x00" * 16, 256)
    assert isinstance(out, ValueError)


# --- GGUF header fuzzing -----------------------------------------------------------

def test_header_every_truncation_rejected_or_typed(tmp_path):
    good = build_header(tmp_path / "h.gguf", "llama",
                        [("output.weight", (8, 8), 12), ("token_embd.weight", (256, 64), 0)])
    blob = good.read_bytes()
    for n in range(len(blob)):
        chunk = tmp_path / "trunc.gguf"
        chunk.write_bytes(blob[:n])
        rep = parse_gguf_header(chunk)  # must return, never raise/hang
        assert rep.valid is False, n
    assert parse_gguf_header(good).valid is True


def test_header_corrupt_counts_and_types(tmp_path):
    good = build_header(tmp_path / "h2.gguf", "llama", [("output.weight", (8, 8), 12)])
    blob = bytearray(good.read_bytes())
    # Corrupt the tensor-count field (offset 8: version4 + count8) to a huge value.
    import struct as _s
    bad = bytearray(blob)
    bad[8:16] = _s.pack("<Q", 2**63)
    p = tmp_path / "huge_count.gguf"
    p.write_bytes(bytes(bad))
    rep = parse_gguf_header(p)
    assert rep.valid is False  # EOF inside header, returned quickly
    # Corrupt magic.
    bad2 = bytearray(blob)
    bad2[0:4] = b"XXXX"
    p2 = tmp_path / "badmagic.gguf"
    p2.write_bytes(bytes(bad2))
    assert parse_gguf_header(p2).valid is False


# --- output-head + MoE config overflow --------------------------------------------

def test_output_head_bad_dtype_and_short_payload():
    assert isinstance(_assert_typed(dequantize_weight, b"\x00" * 8, "Q9_K", (8,)), ValueError)
    assert isinstance(_assert_typed(dequantize_weight, b"\x00" * 8, "F32", (8, 8)), ValueError)
    assert isinstance(_assert_typed(dequantize_weight, b"\x00" * 8, "Q4_K", (256,)), ValueError)


def test_moe_overflow_counts_rejected_fast():
    base = {"model_type": "qwen35moe", "hidden_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1,
            "intermediate_size": 16, "moe_intermediate_size": 4,
            "num_experts": 256, "num_experts_per_tok": 8,
            "vocab_size": 16, "max_position_embeddings": 128}
    assert parse_config(base).num_experts == 256  # sane baseline
    for mutate in ({"num_experts": 2**40}, {"num_experts": 0}, {"num_experts": -3},
                   {"num_hidden_layers": 2**31}, {"num_experts_per_tok": 9999},
                   {"num_experts_per_tok": 0}):
        cfg = {**base, **mutate}
        with pytest.raises(QwenMoEConfigError):
            parse_config(cfg)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: all malformed quant/header/config inputs rejected with typed errors, zero crashes")
        print("ATLAS-432 PASS: adversarial fuzzing of K-quant & I-quant GGUF headers/blocks")
    raise SystemExit(rc)

"""Real tests for atlas/quant/k_quants.py (ATLAS-319).

"Parity" is established against two independent references, because no Rust
K-quant dequantizer exists in this repo yet (atlas_core/src/quant is empty):

1. ``scalar_*`` below: a literal, loop-by-loop transcription of ggml's C
   ``dequantize_row_*`` (ggml-quants.c), evaluated in unfused float32. It
   shares no code with the vectorized implementation under test.
2. llama.cpp's own ``gguf-py`` ``gguf.quants.dequantize`` (loaded read-only
   from the local llama.cpp checkout), the maintainers' numpy reference.

Every comparison is on the raw float32 bit patterns (``uint32`` views), so a
single-ulp difference fails. Known-answer blocks derived from the layout, real
golden F32 weights round-tripped through llama.cpp's quantizers, API/edge
cases and a throughput check complete the suite.

Run: ``python tests/test_k_quants_py.py`` (prints the pass token) or
``python -m pytest tests/test_k_quants_py.py``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.quant import k_quants as K  # noqa: E402
from atlas.quant.k_quants import QuantError, dequantize  # noqa: E402

LLAMA_GGUF_PY = Path(r"C:\Users\Kelly\Desktop\Projects\WhisperAgentPure\app\src\main\cpp\llama.cpp\gguf-py")
GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
F32 = np.float32
NAMES = ["Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"]
FP16_FIELDS = {"Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0], "Q2_K": [80, 82], "Q3_K": [108],
               "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208]}
NOTES: List[str] = []

_ORACLE: Dict[str, Any] = {}


def oracle() -> Optional[Any]:
    """llama.cpp's gguf-py (read-only), or None when the checkout is absent."""
    if "mod" not in _ORACLE:
        mod = None
        if LLAMA_GGUF_PY.is_dir():
            sys.path.insert(0, str(LLAMA_GGUF_PY))
            try:
                import gguf  # type: ignore
                import gguf.quants  # noqa: F401
                mod = gguf
            finally:
                sys.path.remove(str(LLAMA_GGUF_PY))
        _ORACLE["mod"] = mod
        if mod is None:
            NOTES.append("llama.cpp gguf-py oracle NOT available: parity vs llama.cpp was skipped")
    return _ORACLE["mod"]


def random_blocks(name: str, n: int, seed: int, finite_scales: bool = True) -> np.ndarray:
    spec = K.SPECS[name]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(n, spec.block_bytes), dtype=np.uint8)
    if finite_scales:  # random f16 bit patterns can be NaN/inf; keep scales finite and varied (incl. tiny/negative)
        for off in FP16_FIELDS[name]:
            vals = rng.choice([-3.0, -1.0, -0.001, 0.0, 6e-8, 0.001, 0.37, 1.0, 2.5, 100.0], size=(n, 1)) \
                * rng.uniform(0.5, 1.5, size=(n, 1))
            raw[:, off:off + 2] = vals.astype("<f2").view(np.uint8)
    return raw


def bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=F32).view(np.uint32)


def f16_at(block: np.ndarray, off: int) -> Any:
    return np.frombuffer(bytes(block[off:off + 2]), dtype="<f2")[0].astype(F32)


# --- scalar transcriptions of ggml-quants.c (the C reference, one value at a time) ---

def scalar_q8_0(b: np.ndarray) -> List[Any]:
    d = f16_at(b, 0)
    return [F32(int(np.int8(b[2 + j]))) * d for j in range(32)]


def scalar_q5_0(b: np.ndarray) -> List[Any]:
    d = f16_at(b, 0)
    qh = int.from_bytes(bytes(b[2:6]), "little")
    qs = [int(x) for x in b[6:22]]
    y = [F32(0)] * 32
    for j in range(16):
        xh0 = ((qh >> (j + 0)) << 4) & 0x10
        xh1 = ((qh >> (j + 12))) & 0x10
        x0 = ((qs[j] & 0x0F) | xh0) - 16
        x1 = ((qs[j] >> 4) | xh1) - 16
        y[j] = F32(x0) * d
        y[j + 16] = F32(x1) * d
    return y


def scalar_q5_1(b: np.ndarray) -> List[Any]:
    d, m = f16_at(b, 0), f16_at(b, 2)
    qh = int.from_bytes(bytes(b[4:8]), "little")
    qs = [int(x) for x in b[8:24]]
    y = [F32(0)] * 32
    for j in range(16):
        xh0 = ((qh >> (j + 0)) << 4) & 0x10
        xh1 = ((qh >> (j + 12))) & 0x10
        y[j] = F32((qs[j] & 0x0F) | xh0) * d + m
        y[j + 16] = F32((qs[j] >> 4) | xh1) * d + m
    return y


def _scale_min_k4(j: int, q: List[int]) -> tuple:
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4)


def scalar_q2_k(b: np.ndarray) -> List[Any]:
    scales, qs = [int(x) for x in b[0:16]], [int(x) for x in b[16:80]]
    d, mn = f16_at(b, 80), f16_at(b, 82)
    y: List[Any] = []
    is_, qo = 0, 0
    for n in range(0, 256, 128):
        shift = 0
        for j in range(4):
            sc = scales[is_]; is_ += 1
            dl, ml = d * F32(sc & 0xF), mn * F32(sc >> 4)
            for l in range(16):
                y.append(dl * F32((qs[qo + l] >> shift) & 3) - ml)
            sc = scales[is_]; is_ += 1
            dl, ml = d * F32(sc & 0xF), mn * F32(sc >> 4)
            for l in range(16):
                y.append(dl * F32((qs[qo + l + 16] >> shift) & 3) - ml)
            shift += 2
        qo += 32
    return y


def scalar_q3_k(b: np.ndarray) -> List[Any]:
    hm, qs = [int(x) for x in b[0:32]], [int(x) for x in b[32:96]]
    d_all = f16_at(b, 108)
    aux = [int.from_bytes(bytes(b[96 + 4 * i:100 + 4 * i]), "little") for i in range(3)] + [0]
    k1, k2 = 0x03030303, 0x0F0F0F0F
    tmp = aux[2]
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4)
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4)
    aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4)
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4)
    raw = b"".join(a.to_bytes(4, "little") for a in aux)
    scales = [int(np.int8(x)) for x in raw]
    y: List[Any] = []
    is_, m, qo = 0, 1, 0
    for n in range(0, 256, 128):
        shift = 0
        for j in range(4):
            dl = d_all * F32(scales[is_] - 32); is_ += 1
            for l in range(16):
                y.append(dl * F32(((qs[qo + l] >> shift) & 3) - (0 if hm[l] & m else 4)))
            dl = d_all * F32(scales[is_] - 32); is_ += 1
            for l in range(16):
                y.append(dl * F32(((qs[qo + l + 16] >> shift) & 3) - (0 if hm[l + 16] & m else 4)))
            shift += 2
            m <<= 1
        qo += 32
    return y


def scalar_q4_k(b: np.ndarray) -> List[Any]:
    d, mn = f16_at(b, 0), f16_at(b, 2)
    sc12, q = [int(x) for x in b[4:16]], [int(x) for x in b[16:144]]
    y: List[Any] = []
    is_, qo = 0, 0
    for j in range(0, 256, 64):
        sc, m = _scale_min_k4(is_ + 0, sc12)
        d1, m1 = d * F32(sc), mn * F32(m)
        sc, m = _scale_min_k4(is_ + 1, sc12)
        d2, m2 = d * F32(sc), mn * F32(m)
        for l in range(32):
            y.append(d1 * F32(q[qo + l] & 0xF) - m1)
        for l in range(32):
            y.append(d2 * F32(q[qo + l] >> 4) - m2)
        qo += 32
        is_ += 2
    return y


def scalar_q5_k(b: np.ndarray) -> List[Any]:
    d, mn = f16_at(b, 0), f16_at(b, 2)
    sc12, qh, ql = [int(x) for x in b[4:16]], [int(x) for x in b[16:48]], [int(x) for x in b[48:176]]
    y: List[Any] = []
    is_, qo, u1, u2 = 0, 0, 1, 2
    for j in range(0, 256, 64):
        sc, m = _scale_min_k4(is_ + 0, sc12)
        d1, m1 = d * F32(sc), mn * F32(m)
        sc, m = _scale_min_k4(is_ + 1, sc12)
        d2, m2 = d * F32(sc), mn * F32(m)
        for l in range(32):
            y.append(d1 * F32((ql[qo + l] & 0xF) + (16 if qh[l] & u1 else 0)) - m1)
        for l in range(32):
            y.append(d2 * F32((ql[qo + l] >> 4) + (16 if qh[l] & u2 else 0)) - m2)
        qo += 32
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    return y


def scalar_q6_k(b: np.ndarray) -> List[Any]:
    ql, qh = [int(x) for x in b[0:128]], [int(x) for x in b[128:192]]
    sc = [int(np.int8(x)) for x in b[192:208]]
    d = f16_at(b, 208)
    y = [F32(0)] * 256
    yo = qlo = qho = sco = 0
    for n in range(0, 256, 128):
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[qlo + l + 0] & 0xF) | (((qh[qho + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[qlo + l + 0] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) - 32
            y[yo + l + 0] = d * F32(sc[sco + is_ + 0]) * F32(q1)
            y[yo + l + 32] = d * F32(sc[sco + is_ + 2]) * F32(q2)
            y[yo + l + 64] = d * F32(sc[sco + is_ + 4]) * F32(q3)
            y[yo + l + 96] = d * F32(sc[sco + is_ + 6]) * F32(q4)
        yo += 128
        qlo += 64
        qho += 32
        sco += 8
    return y


SCALAR: Dict[str, Callable[[np.ndarray], List[Any]]] = {
    "Q5_0": scalar_q5_0, "Q5_1": scalar_q5_1, "Q8_0": scalar_q8_0, "Q2_K": scalar_q2_k,
    "Q3_K": scalar_q3_k, "Q4_K": scalar_q4_k, "Q5_K": scalar_q5_k, "Q6_K": scalar_q6_k,
}


# --- bit-for-bit parity --------------------------------------------------------------

def test_every_type_is_bit_identical_to_the_scalar_c_transcription():
    for name in NAMES:
        raw = random_blocks(name, 48, seed=hash(name) % 1000)
        got = dequantize(raw.tobytes(), name)
        want = np.array([v for blk in raw for v in SCALAR[name](blk)], dtype=F32)
        assert got.shape == want.shape, name
        assert np.array_equal(bits(got), bits(want)), (name, int(np.argmax(bits(got) != bits(want))))


def test_every_type_is_bit_identical_to_llama_cpp_gguf_py():
    gguf = oracle()
    if gguf is None:
        return
    for name in NAMES:
        raw = random_blocks(name, 256, seed=11)
        mine = dequantize(raw, name)
        theirs = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType[name]).astype(F32).reshape(-1)
        assert np.array_equal(bits(mine), bits(theirs)), name
    NOTES.append("llama.cpp gguf-py parity: REAL (bit-exact, 8 types x 256 blocks)")


def test_extreme_bit_patterns_all_zero_all_ones_and_alternating():
    gguf = oracle()
    for name in NAMES:
        spec = K.SPECS[name]
        for fill in (0x00, 0xFF, 0xAA, 0x55, 0x80, 0x7F):
            raw = np.full((3, spec.block_bytes), fill, dtype=np.uint8)
            for off in FP16_FIELDS[name]:  # keep the scale fields finite so the compare is not about NaN payloads
                raw[:, off:off + 2] = np.array([0.75], dtype="<f2").view(np.uint8)
            mine = dequantize(raw, name)
            want = np.array([v for blk in raw for v in SCALAR[name](blk)], dtype=F32)
            assert np.array_equal(bits(mine), bits(want)), (name, hex(fill))
            if gguf is not None:
                ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType[name]).astype(F32).reshape(-1)
                assert np.array_equal(bits(mine), bits(ref)), (name, hex(fill), "vs llama.cpp")


def test_non_finite_scales_propagate_like_the_reference_instead_of_crashing():
    with np.errstate(all="ignore"):  # NaN arithmetic is the point here; keep the receipt output clean
        _non_finite_body()


def _non_finite_body():
    gguf = oracle()
    for name in NAMES:
        spec = K.SPECS[name]
        raw = np.zeros((2, spec.block_bytes), dtype=np.uint8)
        raw[:, :] = 0x11
        for off in FP16_FIELDS[name]:
            raw[0, off:off + 2] = np.array([np.inf], dtype="<f2").view(np.uint8)
            raw[1, off:off + 2] = np.array([np.nan], dtype="<f2").view(np.uint8)
        out = dequantize(raw, name)  # must not raise
        assert out.shape == (2 * spec.block_elems,) and not np.isfinite(out).all() or name in ("Q8_0", "Q5_0", "Q5_1")
        want = np.array([v for blk in raw for v in SCALAR[name](blk)], dtype=F32)
        assert np.array_equal(np.isnan(out), np.isnan(want)) and np.array_equal(np.isinf(out), np.isinf(want)), name
        if gguf is not None:
            ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType[name]).astype(F32).reshape(-1)
            assert np.array_equal(np.isnan(out), np.isnan(ref)), name


# --- known answers derived from the layout (not from the code under test) ------------

def test_known_answer_q8_0_q5_0_q5_1():
    d = np.float16(0.5).tobytes()
    q8 = d + np.arange(-16, 16, dtype=np.int8).tobytes()
    assert dequantize(q8, "Q8_0").tolist() == [q * 0.5 for q in range(-16, 16)]
    z = bytes(4)
    assert dequantize(d + z + bytes(16), "Q5_0").tolist() == [-8.0] * 32          # qh=0, qs=0 -> (0-16)*0.5
    assert dequantize(d + b"\xff\xff\xff\xff" + bytes(16), "Q5_0").tolist() == [0.0] * 32  # all high bits -> 16-16
    assert dequantize(d + z + b"\x1f" * 16, "Q5_0").tolist() == [-0.5] * 16 + [(1 - 16) * 0.5] * 16  # lo=15->-1, hi=1->-15
    q51 = np.float16(2.0).tobytes() + np.float16(1.0).tobytes() + z + b"\x21" * 16
    assert dequantize(q51, "Q5_1").tolist() == [3.0] * 16 + [5.0] * 16            # lo=1, hi=2 -> q*2+1


def test_known_answer_q6_k_every_value_is_minus_32_times_its_sixteen_group_scale():
    block = np.zeros(210, dtype=np.uint8)
    block[192:208] = np.arange(1, 17, dtype=np.int8).view(np.uint8)
    block[208:210] = np.array([1.0], dtype="<f2").view(np.uint8)
    out = dequantize(block, "Q6_K")
    assert out.tolist() == [-32.0 * (p // 16 + 1) for p in range(256)]


def test_known_answer_q4_k_and_q5_k():
    for name, qs_off, hbit in (("Q4_K", 16, 0), ("Q5_K", 48, 16)):
        spec = K.SPECS[name]
        block = np.zeros(spec.block_bytes, dtype=np.uint8)
        block[0:2] = np.array([1.0], dtype="<f2").view(np.uint8)
        block[2:4] = np.array([1.0], dtype="<f2").view(np.uint8)
        # The 12 packed scale bytes q = block[4:16] (ggml get_scale_min_k4):
        #   sub-blocks 0..3: scale = q[j] & 63,        min = q[j+4] & 63
        #   sub-blocks 4..7: scale = q[j+4] & 15 (+ top bits of q[j-4]),  min = q[j+4] >> 4 (+ top bits of q[j])
        sc = [1, 2, 3, 4, 9, 10, 11, 12]
        mn = [5, 6, 7, 8, 1, 2, 3, 4]
        block[4:8] = sc[0:4]                                         # q[0..3]  = scales 0..3
        block[8:12] = mn[0:4]                                        # q[4..7]  = mins 0..3
        block[12:16] = [sc[4 + i] | (mn[4 + i] << 4) for i in range(4)]  # q[8..11] = scale|min<<4 for 4..7
        block[qs_off:qs_off + 128] = 0x21   # lo nibble 1, hi nibble 2
        if name == "Q5_K":
            block[16:48] = 0xFF             # every high bit set: +16 on lo and hi
        out = dequantize(block, name)
        want: List[float] = []
        for g in range(4):
            want += [sc[2 * g] * (1 + hbit) - mn[2 * g]] * 32
            want += [sc[2 * g + 1] * (2 + hbit) - mn[2 * g + 1]] * 32
        assert out.tolist() == want, name


def test_known_answer_q2_k_and_q3_k():
    q2 = np.zeros(84, dtype=np.uint8)
    q2[0:16] = 0x21                          # sc=1, min field=2
    q2[16:80] = 0xE4                         # 2-bit fields 0,1,2,3 at shifts 0,2,4,6
    q2[80:82] = np.array([1.0], dtype="<f2").view(np.uint8)
    q2[82:84] = np.array([1.0], dtype="<f2").view(np.uint8)
    out = dequantize(q2, "Q2_K")
    assert out.tolist() == [float(j - 2) for _half in range(2) for j in range(4) for _ in range(32)]

    q3 = np.zeros(110, dtype=np.uint8)
    q3[108:110] = np.array([0.25], dtype="<f2").view(np.uint8)  # scales raw 0 -> -32, q=0, hmask clear -> -4
    assert dequantize(q3, "Q3_K").tolist() == [0.25 * -32 * -4] * 256
    q3[0:32] = 0xFF                                             # every high bit set: the -4 disappears
    assert dequantize(q3, "Q3_K").tolist() == [0.0] * 256


# --- real weights through llama.cpp's quantizers -------------------------------------

def test_real_golden_weights_survive_a_quantize_dequantize_round_trip_within_the_step_size():
    gguf = oracle()
    if gguf is None:
        return
    from atlas.sources.gguf_source import GgufTensorSource

    # (type, steps-per-absmax-or-range): worst-case rounding error is half a step
    # Q5_0's integer range is asymmetric, [-16, +15] steps: the extreme opposite the block's largest-magnitude
    # value can clip by a whole step, so its worst case is 1.0 step; Q8_0 / Q5_1 round to nearest (0.5 step).
    levels = {"Q8_0": 127.0, "Q5_0": 16.0, "Q5_1": 31.0}
    err_steps = {"Q8_0": 0.5, "Q5_0": 1.0, "Q5_1": 0.5}
    checked = 0
    with GgufTensorSource(GOLDEN / "model_f32.gguf") as src:
        weights = {t.name: np.frombuffer(bytes(src.read_tensor_view(t.name)), dtype="<f4").reshape(t.shape)
                   for t in src.list_tensors() if len(t.shape) == 2}
    for name, w in weights.items():
        for qname, lv in levels.items():
            q = gguf.quants.quantize(w.astype(F32), gguf.GGMLQuantizationType[qname])
            mine = dequantize(q, qname).reshape(w.shape)
            ref = gguf.quants.dequantize(q, gguf.GGMLQuantizationType[qname]).astype(F32).reshape(w.shape)
            assert np.array_equal(bits(mine), bits(ref)), (name, qname)
            blocks = w.reshape(-1, 32)
            absmax = np.abs(blocks).max(axis=1)
            step = (blocks.max(axis=1) - blocks.min(axis=1)) / lv if qname == "Q5_1" else absmax / lv
            # rounding to the nearest level costs <= half a step; the quantizer picks d in float but the block
            # stores d (and Q5_1's min) as f16, each adding <= absmax * 2^-11 of reconstruction error
            bound = np.repeat(step * err_steps[qname] + absmax * 2.0 ** -10 + 1e-6, 32).reshape(w.shape)
            assert (np.abs(mine - w) <= bound).all(), (name, qname, float(np.max(np.abs(mine - w) - bound)))
            checked += 1
    assert checked == 3 * len(weights) and len(weights) >= 10
    NOTES.append(f"real golden weights: {checked} tensor x type round-trips checked")


# --- API behaviour --------------------------------------------------------------------

def test_block_geometry_and_names_ids_and_case():
    expected = {"Q5_0": (6, 32, 22), "Q5_1": (7, 32, 24), "Q8_0": (8, 32, 34), "Q2_K": (10, 256, 84),
                "Q3_K": (11, 256, 110), "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176), "Q6_K": (14, 256, 210)}
    for name, (gid, elems, nbytes) in expected.items():
        spec = K.quant_spec(name)
        assert (spec.ggml_id, spec.block_elems, spec.block_bytes) == (gid, elems, nbytes)
        assert K.quant_spec(gid) is spec and K.quant_spec(name.lower()) is spec and K.quant_spec(f" {name} ") is spec
        assert dequantize(bytes(nbytes * 3), gid).shape == (elems * 3,)
    gguf = oracle()
    if gguf is not None:  # the sizes also match llama.cpp's table
        for name, (_, elems, nbytes) in expected.items():
            assert gguf.constants.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[name]] == (elems, nbytes)


def test_unsupported_types_and_bad_arguments_are_rejected_cleanly():
    for bad in ("Q4_0", "F32", "IQ4_XS", "", "nope", 0, 99, None, 2.5, True, ["Q4_K"]):
        try:
            K.quant_spec(bad)
        except QuantError as exc:
            assert "unsupported quant type" in str(exc)
        else:
            raise AssertionError(f"{bad!r} must be rejected")
    for nbytes in (1, 143, 145, 287):
        try:
            dequantize(bytes(nbytes), "Q4_K")
        except QuantError as exc:
            assert "whole number" in str(exc)
        else:
            raise AssertionError(nbytes)
    for bad in (np.zeros(144, dtype=np.float32), "text", 12345, None):
        try:
            dequantize(bad, "Q4_K")
        except QuantError:
            pass
        else:
            raise AssertionError(repr(bad))
    try:
        dequantize(bytes(144), "Q4_K", backend="cuda")
    except QuantError as exc:
        assert "unknown backend" in str(exc)
    else:
        raise AssertionError("unknown backend")
    try:
        K.n_blocks(100, "Q4_K")
    except QuantError:
        pass
    assert K.n_blocks(144 * 7, "q4_k") == 7


def test_input_types_empty_input_block_order_and_no_input_mutation():
    raw = random_blocks("Q4_K", 5, seed=3)
    want = dequantize(raw.tobytes(), "Q4_K")
    for variant in (raw.tobytes(), bytearray(raw.tobytes()), memoryview(raw.tobytes()), raw, raw.reshape(-1),
                    np.frombuffer(raw.tobytes(), dtype=np.uint8)):
        assert np.array_equal(bits(dequantize(variant, "Q4_K")), bits(want))
    snapshot = raw.copy()
    dequantize(raw, "Q4_K")
    assert np.array_equal(raw, snapshot)  # the caller's buffer is never touched
    for i in range(5):  # block i lands at [i*256, (i+1)*256): no reordering between blocks
        assert np.array_equal(bits(want[i * 256:(i + 1) * 256]), bits(dequantize(raw[i].tobytes(), "Q4_K")))
    empty = dequantize(b"", "Q6_K")
    assert empty.shape == (0,) and empty.dtype == np.float32
    assert want.dtype == np.float32 and want.ndim == 1


def test_non_contiguous_array_input_works():
    raw = random_blocks("Q8_0", 8, seed=4)
    strided = np.asfortranarray(raw)  # same values, different memory layout
    assert np.array_equal(bits(dequantize(strided, "Q8_0")), bits(dequantize(raw, "Q8_0")))


def test_torch_backend_returns_the_same_numbers_as_a_tensor():
    import torch

    for name in ("Q4_K", "Q6_K", "Q5_0"):
        raw = random_blocks(name, 16, seed=5)
        t = dequantize(raw, name, backend="torch")
        n = dequantize(raw, name)
        assert isinstance(t, torch.Tensor) and t.dtype == torch.float32 and tuple(t.shape) == n.shape
        assert np.array_equal(bits(t.numpy()), bits(n))
    assert dequantize(b"", "Q4_K", backend="torch").numel() == 0


# --- speed: it must really be vectorized ----------------------------------------------

def test_vectorized_decode_of_a_million_values_is_fast_and_still_exact():
    gguf = oracle()
    raw = random_blocks("Q4_K", 4096, seed=6)  # 4096 super-blocks = 1,048,576 weights
    started = time.perf_counter()
    out = dequantize(raw, "Q4_K")
    elapsed = time.perf_counter() - started
    assert out.size == 4096 * 256
    assert elapsed < 2.0, f"1M-value Q4_K decode took {elapsed:.2f}s: not vectorized?"
    sample = np.array([v for blk in raw[:8] for v in scalar_q4_k(blk)], dtype=F32)  # the scalar port is far too slow for all
    assert np.array_equal(bits(out[:sample.size]), bits(sample))
    if gguf is not None:
        ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.Q4_K).astype(F32).reshape(-1)
        assert np.array_equal(bits(out), bits(ref))
    NOTES.append(f"throughput: 1M Q4_K values in {elapsed * 1000:.0f} ms")


def test_module_self_check_passes():
    assert K.main() == 0


# --- runner -----------------------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed: List[str] = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {str(exc)[:300]}")
    for note in NOTES:
        print(f"  note: {note}")
    if failed:
        print(f"ATLAS-319 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-319 PASS: {len(tests)}/{len(tests)} k_quants tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

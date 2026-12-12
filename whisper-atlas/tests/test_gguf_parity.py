"""GGUF vs Safetensors bit-for-bit parity check (ATLAS-053).

The golden fixture ships the same tiny Llama twice: ``model_f32.gguf`` and
``single_safetensors/model.safetensors``. If the zero-copy GGUF reader is
right, every one of the 21 tensors it serves must be byte-identical to the
safetensors copy, and the maximum absolute difference must be *exactly* 0.0.

Two independent readers keep the check honest: the GGUF side goes through the
production ``GgufTensorSource`` (mmap, zero-copy), the safetensors side
through a small separate parser defined here, so a bug in one reader cannot
quietly cancel a bug in the other.

Byte equality is the real bit-for-bit test. Max-abs-difference is reported
too (it is the acceptance number), but it alone is not enough: ``-0.0`` vs
``0.0`` and two different NaN payloads both have an abs-diff that is zero or
NaN while the bits differ. A tensor counts as IDENTICAL only if its bytes
match.

The helper is reusable: ``compare_gguf_to_safetensors(gguf_path, st_path)``
returns a ``ParityReport`` for any pair of files.

Run: ``python tests/test_gguf_parity.py`` (prints the pass token) or
``python -m pytest tests/test_gguf_parity.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
GGUF_F32 = GOLDEN / "model_f32.gguf"
GGUF_Q8 = GOLDEN / "model_q8_0.gguf"
SAFETENSORS = GOLDEN / "single_safetensors" / "model.safetensors"
EXPECTED_TENSORS = 21

IDENTICAL = "IDENTICAL"
DIFFERENT = "DIFFERENT"
DTYPE_MISMATCH = "DTYPE_MISMATCH"
SHAPE_MISMATCH = "SHAPE_MISMATCH"

# dtype -> (struct code, itemsize); BF16 is handled separately (no struct code)
_STRUCT = {"F64": ("d", 8), "F32": ("f", 4), "F16": ("e", 2),
           "I8": ("b", 1), "I16": ("h", 2), "I32": ("i", 4), "I64": ("q", 8)}


# --- independent safetensors reader / writer ---------------------------------

def read_safetensors(path: Path) -> Dict[str, Tuple[str, Tuple[int, ...], bytes]]:
    """name -> (dtype, shape, raw bytes), parsed straight from the file format."""
    raw = Path(path).read_bytes()
    (hlen,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + hlen])
    base = 8 + hlen
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        out[name] = (info["dtype"], tuple(info["shape"]), raw[base + start: base + end])
    return out


def write_safetensors(path: Path, tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]]) -> Path:
    header, blobs, offset = {}, [], 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    head += b" " * ((-len(head)) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))
    return Path(path)


# --- comparison --------------------------------------------------------------

def _bf16_to_f32(data: bytes) -> List[float]:
    return [struct.unpack("<f", b"\x00\x00" + data[i:i + 2])[0] for i in range(0, len(data), 2)]


def _values(dtype: str, data: bytes) -> Optional[List[float]]:
    if dtype == "BF16":
        return _bf16_to_f32(data)
    if dtype in _STRUCT:
        code, size = _STRUCT[dtype]
        return list(struct.unpack(f"<{len(data) // size}{code}", data))
    return None  # unknown/quantized dtype: bytes only


def max_abs_diff(dtype: str, a: bytes, b: bytes) -> Optional[float]:
    """Largest |a_i - b_i|. 0.0 when bytes are equal; inf if a NaN/inf pairing differs."""
    if a == b:
        return 0.0
    va, vb = _values(dtype, a), _values(dtype, b)
    if va is None or vb is None or len(va) != len(vb):
        return None
    worst = 0.0
    for x, y in zip(va, vb):
        if x == y or (math.isnan(x) and math.isnan(y)):
            continue
        d = abs(x - y)
        worst = max(worst, math.inf if math.isnan(d) else d)
    return worst


def first_diff_index(dtype: str, a: bytes, b: bytes) -> Optional[int]:
    """Element index of the first differing byte (element = itemsize bytes)."""
    size = _STRUCT[dtype][1] if dtype in _STRUCT else (2 if dtype == "BF16" else 1)
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i // size
    return None if len(a) == len(b) else min(len(a), len(b)) // size


@dataclass(frozen=True)
class TensorParity:
    name: str
    status: str
    dtype_gguf: str
    dtype_st: str
    shape_gguf: Tuple[int, ...]
    shape_st: Tuple[int, ...]
    nbytes: int
    max_abs_diff: Optional[float]
    first_diff_index: Optional[int] = None


@dataclass
class ParityReport:
    tensors: List[TensorParity] = field(default_factory=list)
    missing_in_safetensors: List[str] = field(default_factory=list)
    extra_in_safetensors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (not self.missing_in_safetensors and not self.extra_in_safetensors
                and all(t.status == IDENTICAL for t in self.tensors))

    @property
    def compared(self) -> int:
        return len(self.tensors)

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    @property
    def max_diff(self) -> Optional[float]:
        """Largest per-tensor max-abs-diff; None if any tensor had no numeric diff."""
        diffs = [t.max_abs_diff for t in self.tensors]
        if not diffs or any(d is None for d in diffs):
            return None
        return max(diffs)

    def by_status(self, status: str) -> List[TensorParity]:
        return [t for t in self.tensors if t.status == status]


def compare_gguf_to_safetensors(gguf_path: Path, safetensors_path: Path) -> ParityReport:
    """Compare every GGUF tensor with the same-named safetensors tensor, byte for byte."""
    st = read_safetensors(Path(safetensors_path))
    report = ParityReport()
    with GgufTensorSource(gguf_path) as src:
        infos = {t.name: t for t in src.list_tensors()}
        report.missing_in_safetensors = sorted(set(infos) - set(st))
        report.extra_in_safetensors = sorted(set(st) - set(infos))
        for name in sorted(set(infos) & set(st)):
            info = infos[name]
            st_dtype, st_shape, st_bytes = st[name]
            if info.dtype != st_dtype:
                status, diff, where = DTYPE_MISMATCH, None, None
            elif tuple(info.shape) != st_shape:
                status, diff, where = SHAPE_MISMATCH, None, None
            else:
                view = src.read_tensor_view(name)
                try:
                    g_bytes = bytes(view)
                finally:
                    view.release()
                if g_bytes == st_bytes:
                    status, diff, where = IDENTICAL, 0.0, None
                else:
                    status = DIFFERENT
                    diff = max_abs_diff(info.dtype, g_bytes, st_bytes)
                    where = first_diff_index(info.dtype, g_bytes, st_bytes)
            report.tensors.append(TensorParity(
                name=name, status=status, dtype_gguf=info.dtype, dtype_st=st_dtype,
                shape_gguf=tuple(info.shape), shape_st=st_shape, nbytes=info.nbytes,
                max_abs_diff=diff, first_diff_index=where))
    return report


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _flip_bit(data: bytes, byte_index: int, bit: int = 0) -> bytes:
    out = bytearray(data)
    out[byte_index] ^= 1 << bit
    return bytes(out)


# --- the acceptance test: real golden fixtures -------------------------------

def test_all_21_golden_tensors_are_bit_identical_with_zero_max_abs_diff():
    report = compare_gguf_to_safetensors(GGUF_F32, SAFETENSORS)
    assert report.compared == EXPECTED_TENSORS == 21
    assert report.ok, [(t.name, t.status) for t in report.tensors if t.status != IDENTICAL]
    assert all(t.status == IDENTICAL for t in report.tensors)
    assert report.max_diff == 0.0  # exactly zero, not "close to zero"
    assert all(t.max_abs_diff == 0.0 for t in report.tensors)


def test_both_files_hold_the_same_21_names_with_nothing_missing_or_extra():
    st = read_safetensors(SAFETENSORS)
    with GgufTensorSource(GGUF_F32) as src:
        gguf_names = {t.name for t in src.list_tensors()}
    assert len(gguf_names) == 21 and len(st) == 21
    assert gguf_names == set(st)
    report = compare_gguf_to_safetensors(GGUF_F32, SAFETENSORS)
    assert report.missing_in_safetensors == [] and report.extra_in_safetensors == []


def test_every_tensor_is_f32_with_matching_shape_and_nonzero_size():
    report = compare_gguf_to_safetensors(GGUF_F32, SAFETENSORS)
    for t in report.tensors:
        assert t.dtype_gguf == t.dtype_st == "F32", t.name
        assert t.shape_gguf == t.shape_st and len(t.shape_gguf) >= 1, t.name
        n = 1
        for dim in t.shape_gguf:
            n *= dim
        assert t.nbytes == 4 * n > 0, t.name


def test_the_parity_is_not_vacuous_tensors_hold_real_varied_data():
    """A file of all zeros would be 'identical' to anything; prove the data is real."""
    st = read_safetensors(SAFETENSORS)
    total = sum(len(b) for _, _, b in st.values())
    assert total == 427264  # the bytes the safetensors header declares
    constant = set()
    for name, (dtype, shape, data) in st.items():
        values = struct.unpack(f"<{len(data) // 4}f", data)
        if len(set(values)) == 1:
            constant.add(name)
    # RMSNorm scales are initialised to a constant; every other tensor must carry
    # varied data. So the constant tensors are exactly the norm vectors (5 here).
    norm_vectors = {n for n in st if "norm" in n}
    assert len(norm_vectors) == 5
    assert constant == norm_vectors, sorted(constant ^ norm_vectors)
    assert len(st) - len(constant) == 16  # 16 genuinely varied weight tensors
    report = compare_gguf_to_safetensors(GGUF_F32, SAFETENSORS)
    assert report.total_bytes == total


def test_comparison_never_modifies_the_fixtures_or_writes_files():
    before = {p: _sha(p) for p in (GGUF_F32, SAFETENSORS)}
    listing = sorted(p.name for p in GOLDEN.rglob("*"))
    for _ in range(2):
        compare_gguf_to_safetensors(GGUF_F32, SAFETENSORS)
    assert {p: _sha(p) for p in before} == before
    assert sorted(p.name for p in GOLDEN.rglob("*")) == listing


# --- negative controls: the detector must catch every kind of difference ------

def _real_tensors():
    return read_safetensors(SAFETENSORS)


def test_single_bit_flip_in_one_tensor_is_caught_with_exact_location_and_diff():
    tensors = _real_tensors()
    name = "model.layers.1.self_attn.k_proj.weight"
    dtype, shape, data = tensors[name]
    elem = 17
    mutated = _flip_bit(data, elem * 4 + 3, bit=6)  # flip a high exponent bit of element 17
    tensors[name] = (dtype, shape, mutated)
    with tempfile.TemporaryDirectory() as tmp:
        bad = write_safetensors(Path(tmp) / "bad.safetensors", tensors)
        report = compare_gguf_to_safetensors(GGUF_F32, bad)
    assert not report.ok
    differing = report.by_status(DIFFERENT)
    assert [t.name for t in differing] == [name]  # exactly that tensor, no others
    assert len(report.by_status(IDENTICAL)) == 20
    t = differing[0]
    assert t.first_diff_index == elem
    original = struct.unpack("<f", data[elem * 4:elem * 4 + 4])[0]
    changed = struct.unpack("<f", mutated[elem * 4:elem * 4 + 4])[0]
    expected = math.inf if math.isnan(abs(original - changed)) else abs(original - changed)
    assert t.max_abs_diff == expected and t.max_abs_diff > 0.0


def test_lowest_mantissa_bit_flip_is_still_caught():
    tensors = _real_tensors()
    name = "lm_head.weight"
    dtype, shape, data = tensors[name]
    tensors[name] = (dtype, shape, _flip_bit(data, 0, bit=0))  # 1 ULP-ish change
    with tempfile.TemporaryDirectory() as tmp:
        report = compare_gguf_to_safetensors(GGUF_F32, write_safetensors(Path(tmp) / "b.safetensors", tensors))
    assert not report.ok and [t.name for t in report.by_status(DIFFERENT)] == [name]
    assert report.by_status(DIFFERENT)[0].max_abs_diff > 0.0


def test_missing_extra_and_renamed_tensors_are_reported():
    tensors = _real_tensors()
    with tempfile.TemporaryDirectory() as tmp:
        missing = dict(tensors)
        missing.pop("model.norm.weight")
        r = compare_gguf_to_safetensors(GGUF_F32, write_safetensors(Path(tmp) / "m.safetensors", missing))
        assert not r.ok and r.missing_in_safetensors == ["model.norm.weight"] and r.extra_in_safetensors == []
        assert r.compared == 20

        extra = dict(tensors)
        extra["model.extra.weight"] = ("F32", (2,), struct.pack("<2f", 1.0, 2.0))
        r = compare_gguf_to_safetensors(GGUF_F32, write_safetensors(Path(tmp) / "e.safetensors", extra))
        assert not r.ok and r.extra_in_safetensors == ["model.extra.weight"] and r.missing_in_safetensors == []
        assert r.compared == 21 and r.max_diff == 0.0  # the 21 shared ones are still perfect

        renamed = dict(tensors)
        renamed["model.norm.weight2"] = renamed.pop("model.norm.weight")
        r = compare_gguf_to_safetensors(GGUF_F32, write_safetensors(Path(tmp) / "r.safetensors", renamed))
        assert not r.ok
        assert r.missing_in_safetensors == ["model.norm.weight"]
        assert r.extra_in_safetensors == ["model.norm.weight2"]


def test_dtype_and_shape_mismatches_are_reported_not_silently_compared():
    tensors = _real_tensors()
    name = "model.embed_tokens.weight"
    dtype, shape, data = tensors[name]
    with tempfile.TemporaryDirectory() as tmp:
        wrong_dtype = dict(tensors)
        wrong_dtype[name] = ("F16", shape, data)
        r = compare_gguf_to_safetensors(GGUF_F32, write_safetensors(Path(tmp) / "d.safetensors", wrong_dtype))
        assert [t.name for t in r.by_status(DTYPE_MISMATCH)] == [name] and not r.ok
        assert r.by_status(DTYPE_MISMATCH)[0].max_abs_diff is None
        assert r.max_diff is None  # cannot claim a numeric diff when one tensor was not comparable

        wrong_shape = dict(tensors)
        wrong_shape[name] = (dtype, (shape[1], shape[0]), data)  # same bytes, transposed shape
        r = compare_gguf_to_safetensors(GGUF_F32, write_safetensors(Path(tmp) / "s.safetensors", wrong_shape))
        assert [t.name for t in r.by_status(SHAPE_MISMATCH)] == [name] and not r.ok


def test_real_q8_0_gguf_is_not_bit_identical_to_the_f32_safetensors():
    """The quantized sibling must NOT pass: proves the check can fail on real files."""
    report = compare_gguf_to_safetensors(GGUF_Q8, SAFETENSORS)
    assert not report.ok
    bad = [t for t in report.tensors if t.status != IDENTICAL]
    assert bad, "a Q8_0 file cannot be bit-identical to the F32 weights"
    assert any(t.status == DTYPE_MISMATCH and t.dtype_gguf != "F32" for t in bad)


# --- comparator unit tests: bit-level edge cases a numeric diff would miss ---

def test_negative_zero_vs_zero_has_zero_diff_but_is_not_identical():
    a, b = struct.pack("<f", 0.0), struct.pack("<f", -0.0)
    assert a != b
    assert max_abs_diff("F32", a, b) == 0.0  # numerically equal ...
    tensors = {"t": ("F32", (1,), b)}
    with tempfile.TemporaryDirectory() as tmp:
        st = write_safetensors(Path(tmp) / "z.safetensors", tensors)
        # ... but a byte-level comparison (what the report uses) still flags it
        assert read_safetensors(st)["t"][2] != a


def test_nan_payloads_and_nan_vs_number_are_handled():
    nan_a = struct.pack("<I", 0x7FC00000)
    nan_b = struct.pack("<I", 0x7FC00001)  # different payload, still NaN
    assert nan_a != nan_b and max_abs_diff("F32", nan_a, nan_b) == 0.0
    assert max_abs_diff("F32", nan_a, struct.pack("<f", 1.0)) == math.inf
    assert max_abs_diff("F32", nan_a, nan_a) == 0.0


def test_max_abs_diff_for_other_dtypes_and_quantized_returns_none():
    assert max_abs_diff("F64", struct.pack("<d", 1.0), struct.pack("<d", 1.5)) == 0.5
    assert max_abs_diff("I32", struct.pack("<i", 7), struct.pack("<i", -3)) == 10
    assert max_abs_diff("F16", struct.pack("<e", 2.0), struct.pack("<e", 2.5)) == 0.5
    one, two = b"\x80\x3f", b"\x00\x40"  # BF16 1.0 and 2.0 (top 16 bits of the f32)
    assert max_abs_diff("BF16", one, two) == 1.0
    assert max_abs_diff("Q8_0", b"\x01" * 34, b"\x02" * 34) is None
    assert max_abs_diff("F32", b"\x00" * 4, b"\x00" * 8) is None  # length mismatch is not a number


def test_first_diff_index_reports_element_not_byte():
    a = struct.pack("<4f", 1, 2, 3, 4)
    b = struct.pack("<4f", 1, 2, 9, 4)
    assert first_diff_index("F32", a, b) == 2
    assert first_diff_index("F32", a, a) is None


def test_safetensors_writer_round_trips_through_the_independent_reader():
    tensors = _real_tensors()
    with tempfile.TemporaryDirectory() as tmp:
        copy = write_safetensors(Path(tmp) / "c.safetensors", tensors)
        assert read_safetensors(copy) == tensors
        # and a rewritten byte-identical copy is still bit-identical to the GGUF
        assert compare_gguf_to_safetensors(GGUF_F32, copy).ok


# --- runner -----------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
    report = compare_gguf_to_safetensors(GGUF_F32, SAFETENSORS)
    print(f"parity: {report.compared} tensors, {report.total_bytes} bytes compared, "
          f"identical={len(report.by_status(IDENTICAL))}, max_abs_diff={report.max_diff!r}")
    if failed:
        print(f"ATLAS-053 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-053 PASS: {len(tests)}/{len(tests)} GGUF-vs-Safetensors parity tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

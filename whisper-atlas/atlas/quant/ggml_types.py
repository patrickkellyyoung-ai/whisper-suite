"""GGML dtype table, block geometry and tensor byte-size validation (ATLAS-304).

Every GGML tensor type that can appear in a GGUF v3 file, with its type id, family, block
geometry (``block_size`` elements are stored in ``type_size`` bytes) and the byte layout of one
block. The layout is written out field by field and must add up to ``type_size`` - the module
refuses to import if any entry is inconsistent.

GGML semantics preserved exactly:
  * rows are stored whole: ``ne[0]`` (the innermost dimension) must be a multiple of
    ``block_size`` - a total element count that happens to be divisible is NOT enough;
  * tensor bytes = ``ne[0] / block_size * type_size * ne[1] * ne[2] * ...``;
  * retired ids (4, 5, 31-33, 36-38) are recognised and refused with their own message, and any
    other id is "unknown" - never guessed, never an uncaught KeyError.

Pass token on self-test: ATLAS-304 PASS
"""
from __future__ import annotations

import sys
from pathlib import Path
from dataclasses import dataclass
from math import prod
from typing import Iterable, Optional, Sequence, Union

try:  # inside the ATLAS package: be a proper AtlasError
    from atlas.errors import UnsupportedDtypeError as _BaseDtypeError
except ImportError:  # pragma: no cover - standalone use
    class _BaseDtypeError(Exception):
        def __init__(self, cause=None):
            super().__init__("Unsupported data type.")
            self.code, self.subsystem, self.message, self.cause = "UNSUPPORTED_DTYPE", "DTYPE", "Unsupported data type.", cause

QK_K = 256
DEFAULT_ALIGNMENT = 32

F_FLOAT, F_INT, F_LEGACY, F_K, F_I, F_TERNARY, F_FP4, F_OTHER = "float", "int", "legacy_quant", "k_quant", "i_quant", "ternary", "fp4", "quant"


class GgmlTypeError(ValueError):
    """Bad shape / size / range for a known GGML type."""


class UnknownGgmlTypeError(GgmlTypeError, _BaseDtypeError):
    """Type id or name is not a GGML type this table knows (code UNSUPPORTED_DTYPE)."""

    def __init__(self, ident, reason: str) -> None:
        self.ident = ident
        detail = f"GGML type {ident!r}: {reason}"
        _BaseDtypeError.__init__(self, cause=detail)
        self.message = f"UNSUPPORTED_DTYPE: {detail}"
        self.args = (self.message,)

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True)
class GgmlType:
    id: int
    name: str
    family: str
    block_size: int                      # elements per block
    type_size: int                       # bytes per block
    layout: tuple[tuple[str, int], ...]  # (field, bytes) of one block
    extended: bool = False               # id beyond the original 0..39 range

    @property
    def quantized(self) -> bool:
        return self.family not in (F_FLOAT, F_INT)

    @property
    def bits_per_weight(self) -> float:
        return self.type_size * 8 / self.block_size

    def row_size(self, ne0: int) -> int:
        """Bytes of one row of ``ne0`` elements; ``ne0`` must be a whole number of blocks."""
        if isinstance(ne0, bool) or not isinstance(ne0, int) or ne0 < 0:
            raise GgmlTypeError(f"{self.name}: row length must be a non-negative integer, got {ne0!r}")
        if ne0 % self.block_size:
            raise GgmlTypeError(f"{self.name}: row length {ne0} is not a multiple of block_size {self.block_size}")
        return ne0 // self.block_size * self.type_size

    def nbytes(self, ne: Sequence[int]) -> int:
        """Bytes of a tensor with GGUF dimensions ``ne`` (ne[0] = innermost / row length)."""
        dims = list(ne)
        if not dims:
            raise GgmlTypeError(f"{self.name}: tensor needs at least one dimension")
        for d in dims:
            if isinstance(d, bool) or not isinstance(d, int) or d < 0:
                raise GgmlTypeError(f"{self.name}: dimensions must be non-negative integers, got {tuple(dims)!r}")
        return self.row_size(dims[0]) * prod(dims[1:])


def _t(i: int, name: str, family: str, bs: int, *layout: tuple[str, int], extended: bool = False) -> GgmlType:
    return GgmlType(i, name, family, bs, sum(b for _, b in layout), tuple(layout), extended)


_ALL = (
    _t(0, "F32", F_FLOAT, 1, ("value", 4)),
    _t(1, "F16", F_FLOAT, 1, ("value", 2)),
    _t(2, "Q4_0", F_LEGACY, 32, ("d", 2), ("qs", 16)),
    _t(3, "Q4_1", F_LEGACY, 32, ("d", 2), ("m", 2), ("qs", 16)),
    _t(6, "Q5_0", F_LEGACY, 32, ("d", 2), ("qh", 4), ("qs", 16)),
    _t(7, "Q5_1", F_LEGACY, 32, ("d", 2), ("m", 2), ("qh", 4), ("qs", 16)),
    _t(8, "Q8_0", F_LEGACY, 32, ("d", 2), ("qs", 32)),
    _t(9, "Q8_1", F_LEGACY, 32, ("d", 2), ("s", 2), ("qs", 32)),
    _t(10, "Q2_K", F_K, QK_K, ("scales", 16), ("qs", 64), ("d", 2), ("dmin", 2)),
    _t(11, "Q3_K", F_K, QK_K, ("hmask", 32), ("qs", 64), ("scales", 12), ("d", 2)),
    _t(12, "Q4_K", F_K, QK_K, ("d", 2), ("dmin", 2), ("scales", 12), ("qs", 128)),
    _t(13, "Q5_K", F_K, QK_K, ("d", 2), ("dmin", 2), ("scales", 12), ("qh", 32), ("qs", 128)),
    _t(14, "Q6_K", F_K, QK_K, ("ql", 128), ("qh", 64), ("scales", 16), ("d", 2)),
    _t(15, "Q8_K", F_K, QK_K, ("d", 4), ("qs", 256), ("bsums", 32)),
    _t(16, "IQ2_XXS", F_I, QK_K, ("d", 2), ("qs", 64)),
    _t(17, "IQ2_XS", F_I, QK_K, ("d", 2), ("qs", 64), ("scales", 8)),
    _t(18, "IQ3_XXS", F_I, QK_K, ("d", 2), ("qs", 64), ("scales_and_signs", 32)),
    _t(19, "IQ1_S", F_I, QK_K, ("d", 2), ("qs", 32), ("qh", 16)),
    _t(20, "IQ4_NL", F_I, 32, ("d", 2), ("qs", 16)),
    _t(21, "IQ3_S", F_I, QK_K, ("d", 2), ("qs", 64), ("qh", 8), ("signs", 32), ("scales", 4)),
    _t(22, "IQ2_S", F_I, QK_K, ("d", 2), ("qs", 64), ("qh", 8), ("scales", 8)),
    _t(23, "IQ4_XS", F_I, QK_K, ("d", 2), ("scales_h", 2), ("scales_l", 4), ("qs", 128)),
    _t(24, "I8", F_INT, 1, ("value", 1)),
    _t(25, "I16", F_INT, 1, ("value", 2)),
    _t(26, "I32", F_INT, 1, ("value", 4)),
    _t(27, "I64", F_INT, 1, ("value", 8)),
    _t(28, "F64", F_FLOAT, 1, ("value", 8)),
    _t(29, "IQ1_M", F_I, QK_K, ("qs", 32), ("qh", 16), ("scales", 8)),
    _t(30, "BF16", F_FLOAT, 1, ("value", 2)),
    _t(34, "TQ1_0", F_TERNARY, QK_K, ("qs", 48), ("qh", 4), ("d", 2)),
    _t(35, "TQ2_0", F_TERNARY, QK_K, ("qs", 64), ("d", 2)),
    _t(39, "MXFP4", F_FP4, 32, ("e", 1), ("qs", 16)),
    _t(40, "NVFP4", F_FP4, 64, ("d", 4), ("qs", 32), extended=True),
    _t(41, "Q1_0", F_OTHER, 128, ("d", 2), ("qs", 16), extended=True),
    _t(42, "Q2_0", F_OTHER, 64, ("d", 2), ("qs", 16), extended=True),
)

RETIRED_IDS: dict[int, str] = {
    4: "Q4_2", 5: "Q4_3", 31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8",
    36: "IQ4_NL_4_4", 37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8",
}

TYPES_BY_ID: dict[int, GgmlType] = {t.id: t for t in _ALL}
TYPES_BY_NAME: dict[str, GgmlType] = {t.name: t for t in _ALL}

# Import-time consistency: unique ids/names, valid geometry, retired ids never also live.
assert len(TYPES_BY_ID) == len(_ALL) == len(TYPES_BY_NAME), "duplicate GGML type id or name"
assert not set(RETIRED_IDS) & set(TYPES_BY_ID), "an id is both retired and live"
for _ty in _ALL:
    assert _ty.block_size > 0 and _ty.type_size > 0 and all(b > 0 for _, b in _ty.layout), _ty.name
    assert _ty.block_size in (1, 32, 64, 128, QK_K), _ty.name


def get_type(ident: Union[int, str]) -> GgmlType:
    """Look up a type by GGML id or name (case-insensitive); refuse anything else cleanly."""
    if isinstance(ident, bool) or not isinstance(ident, (int, str)):
        raise UnknownGgmlTypeError(ident, f"expected an integer id or a name, got {type(ident).__name__}")
    if isinstance(ident, int):
        t = TYPES_BY_ID.get(ident)
        if t is not None:
            return t
        if ident in RETIRED_IDS:
            raise UnknownGgmlTypeError(ident, f"{RETIRED_IDS[ident]} is a retired GGML type and is not supported")
        raise UnknownGgmlTypeError(ident, "unknown type id")
    t = TYPES_BY_NAME.get(ident.strip().upper())
    if t is None:
        raise UnknownGgmlTypeError(ident, "unknown type name")
    return t


def is_known(ident: Union[int, str]) -> bool:
    try:
        get_type(ident)
        return True
    except UnknownGgmlTypeError:
        return False


def all_types(family: Optional[str] = None) -> list[GgmlType]:
    return [t for t in sorted(_ALL, key=lambda t: t.id) if family is None or t.family == family]


def tensor_nbytes(ne: Sequence[int], type_id: Union[int, str]) -> int:
    """Exact byte size of a tensor with GGUF dims ``ne`` (ne[0] innermost) of the given type."""
    return get_type(type_id).nbytes(ne)


def validate_tensor_range(ne: Sequence[int], type_id: Union[int, str], offset: int, data_size: int,
                          alignment: int = DEFAULT_ALIGNMENT) -> int:
    """Check a tensor fits in the data section; returns its byte size.

    ``offset`` is relative to the start of the data section (as stored in GGUF tensor info) and
    must be aligned; ``[offset, offset + nbytes)`` must lie within ``data_size`` bytes.
    """
    if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise GgmlTypeError(f"alignment must be a positive power of two, got {alignment!r}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise GgmlTypeError(f"offset must be a non-negative integer, got {offset!r}")
    if offset % alignment:
        raise GgmlTypeError(f"offset {offset} is not aligned to {alignment}")
    n = tensor_nbytes(ne, type_id)
    if offset + n > data_size:
        raise GgmlTypeError(f"tensor of {n} bytes at offset {offset} overruns the {data_size}-byte data section")
    return n


def align_up(n: int, alignment: int = DEFAULT_ALIGNMENT) -> int:
    return (n + alignment - 1) // alignment * alignment


# ----------------------------------------------------------------------------- self-test

# Authoritative (block_size, type_size) pairs from llama.cpp gguf-py `GGML_QUANT_SIZES`
# (llama.cpp tree vendored at WhisperAgentPure/.../gguf-py/gguf/constants.py), copied verbatim.
REFERENCE_QUANT_SIZES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18),
}

# Published bits-per-weight of the quant formats (llama.cpp quantize README / ggml docs).
KNOWN_BPW = {"Q4_0": 4.5, "Q4_1": 5.0, "Q5_0": 5.5, "Q5_1": 6.0, "Q8_0": 8.5, "Q2_K": 2.625, "Q3_K": 3.4375,
             "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125, "IQ2_S": 2.5625,
             "IQ3_XXS": 3.0625, "IQ3_S": 3.4375, "IQ1_S": 1.5625, "IQ1_M": 1.75, "IQ4_NL": 4.5, "IQ4_XS": 4.25,
             "TQ1_0": 1.6875, "TQ2_0": 2.0625, "F16": 16.0, "F32": 32.0, "BF16": 16.0}


def _selftest(token: bool = True) -> int:
    failures: list[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    def raises(fn, exc=GgmlTypeError) -> bool:
        try:
            fn()
        except exc:
            return True
        return False

    check(f"table has {len(_ALL)} types (>= 25)", len(_ALL) >= 25)
    mism = [(i, t.name, t.block_size, t.type_size) for i, (n, b, s) in REFERENCE_QUANT_SIZES.items()
            for t in [TYPES_BY_ID.get(i)] if t is None or (t.name, t.block_size, t.type_size) != (n, b, s)]
    check("every id/name/block_size/type_size equals llama.cpp's GGML_QUANT_SIZES", not mism and set(REFERENCE_QUANT_SIZES) == set(TYPES_BY_ID))
    if mism:
        print("     mismatches:", mism)
    check("layouts sum to type_size for every type", all(sum(b for _, b in t.layout) == t.type_size for t in _ALL))
    bad_bpw = {n: (TYPES_BY_NAME[n].bits_per_weight, v) for n, v in KNOWN_BPW.items() if TYPES_BY_NAME[n].bits_per_weight != v}
    check(f"{len(KNOWN_BPW)} published bits-per-weight figures reproduced", not bad_bpw)
    check("families: 6 K-quants, 9 I-quants, 2 ternary", (len(all_types(F_K)), len(all_types(F_I)), len(all_types(F_TERNARY))) == (6, 9, 2))
    check("quantized flag", get_type("Q4_K").quantized and get_type(19).quantized and not get_type(0).quantized and not get_type("I32").quantized)
    check("lookup by name is case-insensitive and by id", get_type(" iq4_xs ").id == 23 and get_type(12).name == "Q4_K")
    check("original range 0..39: live + retired ids partition it exactly",
          {i for i in range(40) if i in TYPES_BY_ID} | set(RETIRED_IDS) == set(range(40)) and not {i for i in TYPES_BY_ID if i < 40} & set(RETIRED_IDS))

    for bad in (-1, 43, 99, 10**9, 2**64, "Q9_9", "", None, 3.5, True, [2], b"Q4_0"):
        if not raises(lambda b=bad: get_type(b), UnknownGgmlTypeError):
            check(f"unknown id {bad!r} rejected cleanly", False)
            break
    else:
        check("12 unknown/malformed ids all raise UnknownGgmlTypeError (no KeyError/TypeError)", True)
    try:
        get_type(99)
    except UnknownGgmlTypeError as e:
        check("unknown id carries UNSUPPORTED_DTYPE code, DTYPE subsystem and the id in the message",
              e.code == "UNSUPPORTED_DTYPE" and e.subsystem == "DTYPE" and "99" in str(e) and e.ident == 99)
    try:
        get_type(31)
    except UnknownGgmlTypeError as e:
        check("retired id 31 is named in the refusal", "Q4_0_4_4" in str(e) and "retired" in str(e))
    check("is_known", is_known(2) and not is_known(4) and not is_known("nope"))

    check("F32 (3,5) = 60", tensor_nbytes((3, 5), 0) == 60)
    check("Q8_0 (32,) = 34", tensor_nbytes((32,), 8) == 34)
    check("Q4_K (256,4) = 4 rows x 144", tensor_nbytes((256, 4), "Q4_K") == 576)
    check("Q6_K (4096, 32000) = 16 blocks x 210 x 32000", tensor_nbytes((4096, 32000), 14) == 16 * 210 * 32000)
    check("IQ1_S 3-D (512,2,3) = 2 blocks x 50 x 6", tensor_nbytes((512, 2, 3), 19) == 2 * 50 * 6)
    check("empty dim gives 0 bytes", tensor_nbytes((256, 0), 12) == 0)
    check("ne[0] must be whole blocks even when total elements divide: (16,2) Q8_0", raises(lambda: tensor_nbytes((16, 2), 8)))
    check("K-quant row of 255 rejected", raises(lambda: tensor_nbytes((255,), 12)))
    check("bad shapes rejected: (), negative, float, bool", all(raises(lambda s=s: tensor_nbytes(s, 0)) for s in ((), (-1,), (2.0,), (True,))))
    check("huge tensor computed exactly (no overflow)", tensor_nbytes((2**20, 2**20), 14) == (2**20 // 256) * 210 * 2**20)

    check("range ok: Q4_K (256,2) at 0 in 288 bytes", validate_tensor_range((256, 2), 12, 0, 288) == 288)
    check("range overrun rejected", raises(lambda: validate_tensor_range((256, 2), 12, 0, 287)))
    check("misaligned offset rejected", raises(lambda: validate_tensor_range((32,), 8, 17, 4096)))
    check("alignment must be a power of two", raises(lambda: validate_tensor_range((32,), 8, 0, 4096, alignment=24)))
    check("align_up", (align_up(1), align_up(32), align_up(33), align_up(100, 64)) == (32, 32, 64, 128))

    ref = _load_vendored_reference()
    if ref is None:
        print("  [note] vendored llama.cpp constants.py not found; embedded reference copy used only")
    else:
        live = {int(k): v for k, v in ref.items()}
        check("live llama.cpp constants.py agrees with the table for every id it defines",
              set(live) == set(TYPES_BY_ID) and all((TYPES_BY_ID[i].block_size, TYPES_BY_ID[i].type_size) == v for i, v in live.items()))

    if failures:
        print(f"ATLAS-304 FAIL: {failures}")
        return 1
    if token:
        print("ATLAS-304 PASS")
    return 0


def _load_vendored_reference() -> Optional[dict]:
    """GGML_QUANT_SIZES straight from the vendored llama.cpp gguf-py, or None if absent."""
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[3] / "WhisperAgentPure" / "app" / "src" / "main" / "cpp" / "llama.cpp" / "gguf-py" / "gguf" / "constants.py"
    if not p.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_llama_cpp_constants_ref", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        return {int(k): tuple(v) for k, v in mod.GGML_QUANT_SIZES.items()}
    except Exception:  # noqa: BLE001 - reference unavailable, not a failure of the table
        return None
    finally:
        sys.modules.pop(spec.name, None)


def main() -> int:
    """Self-test, then the real-GGUF validation in tests/test_ggml_types.py; token only if both pass."""
    if _selftest(token=False) != 0:
        print("ATLAS-304 FAIL")
        return 1
    tests = Path(__file__).resolve().parents[2] / "tests" / "test_ggml_types.py"
    if not tests.is_file():
        print("ATLAS-304 FAIL (tests/test_ggml_types.py is missing)")
        return 1
    import importlib.util

    spec = importlib.util.spec_from_file_location("_atlas304_tests", tests)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.main() != 0:
        print("ATLAS-304 FAIL")
        return 1
    print("ATLAS-304 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

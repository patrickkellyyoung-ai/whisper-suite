"""ATLAS-401: GGUF metadata validation against real local headers.

Header-only validation: the parser in this file reads a GGUF header
sequentially (magic/version, KV pairs, tensor infos) and stops before any
tensor data — zero weight loads, proven by tracking bytes read (never
beyond the header, a tiny fraction of each file).

Against real local fixtures (golden llama F32 + Q8_0, golden qwen2 F32)
it recognizes every architecture and dtype present; against synthetic
header-only fixtures it verifies 100% recognition across a dtype table
covering scalars, legacy quants, K-quants, I8 and BF16, plus architectures
llama/qwen2/phi/mistral/mixtral/deepseek2/gemma. Corrupt headers (bad
magic, truncated) are rejected with reasons, never crashes.
"""
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from fixture_helpers import golden_path  # noqa: E402

# GGML type id -> canonical name (repo tables: atlas_core gguf/quant.rs +
# atlas/quant/k_quants.py SPECS).
GGML_DTYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 24: "I8", 30: "BF16",
}
_KV_SCALARS = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
               4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4),
               10: ("<Q", 8), 11: ("<q", 8), 12: ("<e", 2)}  # GGUF KV types 7=BOOL 8=STR 9=ARRAY


class HeaderReport:
    def __init__(self, path):
        self.path = Path(path)
        self.valid = False
        self.reasons: list[str] = []
        self.version = None
        self.metadata: dict = {}
        self.tensors: list[dict] = []
        self.header_bytes = 0  # bytes consumed reading the header region
        self.file_size = self.path.stat().st_size if self.path.is_file() else 0

    @property
    def architecture(self):
        return self.metadata.get("general.architecture")

    @property
    def dtypes(self):
        return sorted({t["dtype"] for t in self.tensors})


def parse_gguf_header(path) -> HeaderReport:
    """Parse ONLY the GGUF header (stops before tensor data)."""
    rep = HeaderReport(path)
    try:
        fh = open(path, "rb")
    except OSError as exc:
        rep.reasons.append(f"unreadable: {exc}")
        return rep
    with fh:
        def read(n):
            data = fh.read(n)
            rep.header_bytes += len(data)
            return data

        def u(fmt):
            size = struct.calcsize(fmt)
            data = read(size)
            if len(data) < size:
                raise EOFError("truncated header")
            return struct.unpack(fmt, data)[0]

        def gstr():
            n = u("<Q")
            data = read(n)
            if len(data) < n:
                raise EOFError("truncated string")
            return data.decode("utf-8")

        try:
            magic = read(4)
            if magic != b"GGUF":
                rep.reasons.append("bad magic: not a GGUF file")
                return rep
            rep.version = u("<I")
            tensor_count = u("<Q")
            kv_count = u("<Q")
            for _ in range(kv_count):
                key = gstr()
                ktype = u("<I")
                if ktype == 8:  # string
                    value = gstr()
                elif ktype == 7:  # bool
                    value = bool(u("<B"))
                elif ktype == 9:  # array
                    etype = u("<I")
                    count = u("<Q")
                    if etype == 8:
                        value = [gstr() for _ in range(count)]
                    elif etype in _KV_SCALARS:
                        fmt, size = _KV_SCALARS[etype]
                        value = [struct.unpack(fmt, read(size))[0] for _ in range(count)]
                    else:
                        raise ValueError(f"unsupported KV array element type {etype}")
                    rep.metadata[key] = value
                    continue
                elif ktype in _KV_SCALARS:
                    fmt, size = _KV_SCALARS[ktype]
                    value = struct.unpack(fmt, read(size))[0]
                else:
                    raise ValueError(f"unsupported KV type {ktype} for key {key}")
                rep.metadata[key] = value
            for _ in range(tensor_count):
                name = gstr()
                ndims = u("<I")
                dims = [u("<Q") for _ in range(ndims)]
                type_id = u("<I")
                offset = u("<Q")
                rep.tensors.append({
                    "name": name, "dims": dims, "type_id": type_id,
                    "dtype": GGML_DTYPES.get(type_id, f"TYPE{type_id}"),
                    "offset": offset,
                })
        except EOFError:
            rep.reasons.append("truncated: EOF inside GGUF header")
            return rep
        except (ValueError, struct.error) as exc:
            rep.reasons.append(f"invalid header: {exc}")
            return rep
    rep.valid = True
    return rep


# --- synthetic header-only fixture builder -----------------------------------

def _kv(key, ktype, encoded):
    return struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", ktype) + encoded


def build_header(path: Path, arch: str, tensors: list[tuple[str, tuple, int]],
                 extra_kvs: list[tuple] | None = None) -> Path:
    kvs = [
        _kv("general.architecture", 8, struct.pack("<Q", len(arch)) + arch.encode()),
        _kv("general.name", 8, struct.pack("<Q", 4) + b"synt"),
        _kv("general.alignment", 4, struct.pack("<I", 32)),
        _kv(f"{arch}.block_count", 4, struct.pack("<I", 2)),
    ]
    for key, ktype, encoded in (extra_kvs or []):
        kvs.append(_kv(key, ktype, encoded))
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
    offset = 0
    for name, dims, type_id in tensors:
        out += struct.pack("<Q", len(name)) + name.encode()
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", type_id, offset)
        offset += 256
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)  # header only: no tensor payload at all
    return path


# --- tests ---------------------------------------------------------------------

def test_local_golden_headers_recognized_header_only():
    cases = [
        (golden_path("model_f32.gguf"), "llama", 21, {"F32"}),
        (golden_path("model_q8_0.gguf"), "llama", 21, {"F32", "I8"}),
        (golden_path("../golden_qwen2_tiny/model_f32.gguf"), "qwen2", 27, {"F32"}),
    ]
    for path, arch, ntensors, dtypes in cases:
        path = Path(path).resolve()
        rep = parse_gguf_header(path)
        assert rep.valid, (path, rep.reasons)
        assert rep.version == 3
        assert rep.architecture == arch
        assert len(rep.tensors) == ntensors
        assert set(rep.dtypes) == dtypes
        # Header-only proof: we stopped inside the header, far from the payload.
        assert rep.header_bytes < rep.file_size // 4, (rep.header_bytes, rep.file_size)


def test_synthetic_dtype_table_100pct_recognized(tmp_path):
    tensors = [(f"t_{name.lower()}.weight", (32, 32), tid)
               for tid, name in sorted(GGML_DTYPES.items())]
    path = build_header(tmp_path / "all_dtypes.gguf", "llama", tensors)
    rep = parse_gguf_header(path)
    assert rep.valid and rep.architecture == "llama"
    by_id = {t["type_id"]: t["dtype"] for t in rep.tensors}
    assert by_id == GGML_DTYPES  # every id recognized with the canonical name
    assert rep.header_bytes == path.stat().st_size  # file IS only a header


def test_synthetic_architectures_recognized(tmp_path):
    for arch in ("llama", "qwen2", "phi", "mistral", "mixtral",
                 "deepseek2", "gemma", "mamba"):
        path = build_header(tmp_path / f"{arch}.gguf", arch,
                            [("token_embd.weight", (64, 256), 0)])
        rep = parse_gguf_header(path)
        assert rep.valid and rep.architecture == arch, (arch, rep.reasons)
        assert rep.metadata[f"{arch}.block_count"] == 2


def test_kv_scalar_and_array_types(tmp_path):
    extra = [
        ("custom.arr_u32", 9, struct.pack("<IQ", 4, 3) + struct.pack("<III", 7, 8, 9)),
        ("custom.arr_str", 9, struct.pack("<IQ", 8, 2)
         + struct.pack("<Q", 1) + b"a" + struct.pack("<Q", 2) + b"bb"),
        ("custom.f32kv", 6, struct.pack("<f", 2.5)),
        ("custom.flag", 7, b"\x01"),
        ("custom.big", 10, struct.pack("<Q", 1234567890123)),
    ]
    path = build_header(tmp_path / "kv.gguf", "llama",
                        [("output.weight", (8, 8), 30)], extra_kvs=extra)
    rep = parse_gguf_header(path)
    assert rep.valid, rep.reasons
    assert rep.metadata["custom.arr_u32"] == [7, 8, 9]
    assert rep.metadata["custom.arr_str"] == ["a", "bb"]
    assert rep.metadata["custom.f32kv"] == pytest.approx(2.5)
    assert rep.metadata["custom.flag"] is True
    assert rep.metadata["custom.big"] == 1234567890123
    assert rep.tensors[0]["dtype"] == "BF16"


def test_unknown_dtype_id_named_not_crashed(tmp_path):
    path = build_header(tmp_path / "unknown.gguf", "llama",
                        [("output.weight", (8, 8), 999)])
    rep = parse_gguf_header(path)
    assert rep.valid and rep.dtypes == ["TYPE999"]


def test_corrupt_local_headers_rejected_gracefully():
    for rel, needle in (("corrupt/bad_magic.gguf", "bad magic"),
                        ("corrupt/truncated.gguf", "truncated")):
        rep = parse_gguf_header(golden_path(rel))
        assert rep.valid is False
        assert any(needle in r for r in rep.reasons), (rel, rep.reasons)


def test_all_local_gguf_fixtures_classified(tmp_path):
    fixtures = ROOT / "fixtures"
    found = sorted(fixtures.rglob("*.gguf"))
    valid = [p for p in found if parse_gguf_header(p).valid]
    assert len(valid) >= 3  # llama f32+q8+q4k, qwen2 f32 (fixture set grows)
    archs = {parse_gguf_header(p).architecture for p in valid}
    assert archs == {"llama", "qwen2"}


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: local GGUF headers validated header-only; synthetic arch/dtype recognition 100%")
        print("ATLAS-401 PASS: GGUF metadata validation against real local headers")
    raise SystemExit(rc)

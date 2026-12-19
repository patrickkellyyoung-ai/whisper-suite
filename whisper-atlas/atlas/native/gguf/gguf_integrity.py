"""GGUF checksum & corrupted-block detector on load (ATLAS3-032).

Pillar 1 of Whisper ATLAS v3.0 Zero-Wrapper: native GGUF loading.

Before a GGUF file is mapped for inference, :func:`verify_gguf_file` checks:

  * header magic/version, metadata and tensor-table parse within bounds
  * alignment sanity and tensor offsets aligned to the data alignment
  * every tensor's byte size (from its GGML quant type and shape)
  * tensor ranges stay inside the file and never overlap
  * optional block-level manifest: SHA-256 of the file plus, for each tensor,
    BLAKE2b digests of fixed-size blocks so a flipped byte is localised to the
    exact tensor and block index
  * optional heuristic scan for all-zero / all-0xFF blocks that usually signal
    a corrupted or uninitialised tensor

A manifest is produced with :func:`build_manifest` and stored as JSON next to
the model (``.integrity.json``). A passing self-test prints ATLAS3_032_OK.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, BinaryIO, Union

PASS_TOKEN = "ATLAS3_032_OK"
MANIFEST_SCHEMA = "gguf_integrity/v1"
DEFAULT_BLOCK_SIZE = 1024 * 1024  # 1 MiB per checksummed block

GGUF_MAGIC = b"GGUF"
GGUF_VERSIONS = (2, 3)

# GGML tensor type -> (elements per block, bytes per block)
GGML_TYPES: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}

_ISSUE_TRUNCATED = "truncated"
_ISSUE_BAD_MAGIC = "bad_magic"
_ISSUE_BAD_VERSION = "bad_version"
_ISSUE_BAD_ALIGNMENT = "bad_alignment"
_ISSUE_TENSOR_UNALIGNED = "tensor_unaligned"
_ISSUE_TENSOR_OOB = "tensor_out_of_bounds"
_ISSUE_TENSOR_OVERLAP = "tensor_overlap"
_ISSUE_BAD_TYPE = "unknown_ggml_type"
_ISSUE_BAD_SIZE = "bad_tensor_size"
_ISSUE_BAD_SHAPE = "bad_tensor_shape"
_ISSUE_FILE_SHA = "file_sha256_mismatch"
_ISSUE_TENSOR_SHA = "tensor_sha256_mismatch"
_ISSUE_CORRUPT_BLOCK = "corrupted_block"
_ISSUE_MISSING_TENSOR = "missing_tensor"
_ISSUE_EXTRA_TENSOR = "unexpected_tensor"
_ISSUE_ZERO_BLOCK = "zero_block"
_ISSUE_FF_BLOCK = "filled_block"
_ISSUE_BAD_MANIFEST = "bad_manifest"


class GGUFIntegrityError(Exception):
    """Raised when an integrity check fails in strict mode."""

    def __init__(self, report: "IntegrityReport"):
        self.report = report
        first = report.issues[0] if report.issues else None
        detail = f"{first.code}: {first.message}" if first else "checksum mismatch"
        super().__init__(f"GGUF integrity check failed ({len(report.issues)} issues): {detail}")


@dataclass(frozen=True)
class IntegrityIssue:
    code: str
    message: str
    tensor: Optional[str] = None
    block_index: Optional[int] = None
    offset: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"code": self.code, "message": self.message}
        if self.tensor is not None:
            out["tensor"] = self.tensor
        if self.block_index is not None:
            out["block_index"] = self.block_index
        if self.offset is not None:
            out["offset"] = self.offset
        return out


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: Tuple[int, ...]
    ggml_type: int
    rel_offset: int

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        if self.ggml_type not in GGML_TYPES:
            raise ValueError(f"unknown ggml type {self.ggml_type}")
        block_n, block_bytes = GGML_TYPES[self.ggml_type]
        numel = self.n_elements
        if numel % block_n != 0:
            raise ValueError(
                f"tensor {self.name!r} has {numel} elements, not a multiple of "
                f"block size {block_n} for type {self.ggml_type}")
        return (numel // block_n) * block_bytes


@dataclass(frozen=True)
class TensorCheck:
    name: str
    ggml_type: int
    n_elements: int
    n_bytes: int
    file_offset: int
    sha256: str
    blocks: Tuple[str, ...]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ggml_type": self.ggml_type,
            "n_elements": self.n_elements,
            "n_bytes": self.n_bytes,
            "file_offset": self.file_offset,
            "sha256": self.sha256,
            "blocks": list(self.blocks),
        }


@dataclass
class IntegrityReport:
    ok: bool
    file_size: int
    file_sha256: str
    version: int = 0
    alignment: int = 0
    data_offset: int = 0
    tensor_count: int = 0
    tensors: List[TensorCheck] = field(default_factory=list)
    issues: List[IntegrityIssue] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "file_size": self.file_size,
            "file_sha256": self.file_sha256,
            "version": self.version,
            "alignment": self.alignment,
            "data_offset": self.data_offset,
            "tensor_count": self.tensor_count,
            "tensors": [t.as_dict() for t in self.tensors],
            "issues": [i.as_dict() for i in self.issues],
        }

    def raise_for_status(self) -> "IntegrityReport":
        if not self.ok:
            raise GGUFIntegrityError(self)
        return self


class _ParseError(Exception):
    pass


class _Cursor:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise _ParseError(f"unexpected end of file at byte {self.pos} (need {n})")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str, size: int) -> Any:
        return struct.unpack(fmt, self.take(size))[0]

    def u32(self) -> int:
        return self.unpack("<I", 4)

    def u64(self) -> int:
        return self.unpack("<Q", 8)

    def string(self) -> str:
        n = self.u64()
        if n > 64 * 1024 * 1024:
            raise _ParseError(f"string length {n} is implausible")
        return self.take(n).decode("utf-8", errors="replace")

    def skip_kv_value(self, vtype: int) -> None:
        if vtype in (0, 1, 7):
            self.take(1)
        elif vtype in (2, 3):
            self.take(2)
        elif vtype in (4, 5, 6):
            self.take(4)
        elif vtype in (10, 11, 12):
            self.take(8)
        elif vtype == 8:
            self.string()
        elif vtype == 9:
            elem_type = self.u32()
            count = self.u64()
            if count > 1_000_000_000:
                raise _ParseError(f"array length {count} is implausible")
            for _ in range(count):
                self.skip_kv_value(elem_type)
        else:
            raise _ParseError(f"unsupported metadata value type {vtype}")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def block_digest(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=8).hexdigest()


def _tensor_blocks(data: bytes, start: int, n_bytes: int,
                   block_size: int) -> Tuple[str, ...]:
    end = start + n_bytes
    blocks = []
    for pos in range(start, end, block_size):
        blocks.append(block_digest(data[pos:min(pos + block_size, end)]))
    return tuple(blocks)


def parse_tensor_table(data: bytes) -> Tuple[int, int, int, int, List[TensorInfo]]:
    """Parse header/metadata/tensor table. Returns (version, alignment, kv_count, data_offset, tensors)."""
    cur = _Cursor(data)
    magic = cur.take(4)
    if magic != GGUF_MAGIC:
        raise _ParseError(f"invalid magic {magic!r}")
    version = cur.u32()
    if version not in GGUF_VERSIONS:
        raise _ParseError(f"unsupported version {version}")
    tensor_count = cur.u64()
    kv_count = cur.u64()
    if tensor_count > 10_000_000 or kv_count > 10_000_000:
        raise _ParseError("implausible tensor/kv count")
    alignment = 32
    for _ in range(kv_count):
        key = cur.string()
        vtype = cur.u32()
        if key == "general.alignment" and vtype == 4:
            alignment = cur.u32()
        else:
            cur.skip_kv_value(vtype)
    if alignment <= 0 or alignment & (alignment - 1) != 0:
        raise _ParseError(f"invalid alignment {alignment}")
    tensors: List[TensorInfo] = []
    for _ in range(tensor_count):
        name = cur.string()
        n_dims = cur.u32()
        if n_dims == 0 or n_dims > 8:
            raise _ParseError(f"invalid ndim {n_dims} for tensor {name!r}")
        dims = tuple(cur.u64() for _ in range(n_dims))
        ggml_type = cur.u32()
        rel_offset = cur.u64()
        tensors.append(TensorInfo(name, dims, ggml_type, rel_offset))
    data_offset = (cur.pos + alignment - 1) // alignment * alignment
    return version, alignment, kv_count, data_offset, tensors


class GGUFManifest:
    """Serialisable checksum manifest for a GGUF file."""

    def __init__(self, data: Mapping[str, Any]):
        if not isinstance(data, Mapping) or data.get("schema") != MANIFEST_SCHEMA:
            raise ValueError(f"manifest schema must be {MANIFEST_SCHEMA!r}")
        self.schema = MANIFEST_SCHEMA
        self.block_size = int(data.get("block_size", DEFAULT_BLOCK_SIZE))
        if self.block_size <= 0:
            raise ValueError("manifest block_size must be positive")
        self.file_size = int(data.get("file_size", 0))
        self.file_sha256 = str(data.get("file_sha256", ""))
        self.tensor_count = int(data.get("tensor_count", 0))
        tensors = data.get("tensors", {})
        if not isinstance(tensors, Mapping):
            raise ValueError("manifest 'tensors' must be an object")
        self.tensors: Dict[str, Dict[str, Any]] = {
            str(k): dict(v) for k, v in tensors.items() if isinstance(v, Mapping)
        }

    @classmethod
    def from_json_file(cls, path: Union[str, os.PathLike[str]]) -> "GGUFManifest":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(json.load(fh))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "block_size": self.block_size,
            "file_size": self.file_size,
            "file_sha256": self.file_sha256,
            "tensor_count": self.tensor_count,
            "tensors": dict(self.tensors),
        }

    def save(self, path: Union[str, os.PathLike[str]]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.as_dict(), fh, indent=2, sort_keys=True)


def build_manifest_bytes(data: bytes, block_size: int = DEFAULT_BLOCK_SIZE) -> GGUFManifest:
    """Build a checksum manifest for an in-memory GGUF image."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    version, alignment, _kv_count, data_offset, infos = parse_tensor_table(data)
    problems: List[IntegrityIssue] = []
    _structural_checks(data, alignment, data_offset, infos, problems)
    if problems:
        raise GGUFIntegrityError(IntegrityReport(
            ok=False, file_size=len(data), file_sha256=sha256_hex(data),
            version=version, alignment=alignment, data_offset=data_offset,
            tensor_count=len(infos), issues=problems,
        ))
    tensors: Dict[str, Dict[str, Any]] = {}
    for info in infos:
        start = data_offset + info.rel_offset
        n_bytes = info.n_bytes
        blob = data[start:start + n_bytes]
        tensors[info.name] = {
            "ggml_type": info.ggml_type,
            "n_elements": info.n_elements,
            "n_bytes": n_bytes,
            "rel_offset": info.rel_offset,
            "sha256": sha256_hex(blob),
            "blocks": list(_tensor_blocks(data, start, n_bytes, block_size)),
        }
    return GGUFManifest({
        "schema": MANIFEST_SCHEMA,
        "block_size": block_size,
        "file_size": len(data),
        "file_sha256": sha256_hex(data),
        "tensor_count": len(infos),
        "tensors": tensors,
    })


def build_manifest(path: Union[str, os.PathLike[str]],
                   block_size: int = DEFAULT_BLOCK_SIZE) -> GGUFManifest:
    data = Path(path).read_bytes()
    return build_manifest_bytes(data, block_size=block_size)


def _structural_checks(data: bytes, alignment: int, data_offset: int,
                       infos: Sequence[TensorInfo],
                       issues: List[IntegrityIssue]) -> None:
    ranges: List[Tuple[int, int, str]] = []
    for info in infos:
        if info.ggml_type not in GGML_TYPES:
            issues.append(IntegrityIssue(
                _ISSUE_BAD_TYPE,
                f"unknown ggml type {info.ggml_type}", tensor=info.name))
            continue
        if any(d == 0 for d in info.dims):
            issues.append(IntegrityIssue(
                _ISSUE_BAD_SHAPE, f"zero dimension in shape {info.dims}", tensor=info.name))
            continue
        if info.rel_offset % alignment != 0:
            issues.append(IntegrityIssue(
                _ISSUE_TENSOR_UNALIGNED,
                f"offset {info.rel_offset} is not aligned to {alignment}",
                tensor=info.name, offset=data_offset + info.rel_offset))
        try:
            n_bytes = info.n_bytes
        except ValueError as exc:
            issues.append(IntegrityIssue(_ISSUE_BAD_SIZE, str(exc), tensor=info.name))
            continue
        start = data_offset + info.rel_offset
        end = start + n_bytes
        if end > len(data):
            issues.append(IntegrityIssue(
                _ISSUE_TENSOR_OOB,
                f"tensor needs bytes {start}..{end} but file is {len(data)} bytes",
                tensor=info.name, offset=start))
        ranges.append((start, end, info.name))
    ranges.sort()
    prev_end = -1
    prev_name = ""
    for start, end, name in ranges:
        if start < prev_end:
            issues.append(IntegrityIssue(
                _ISSUE_TENSOR_OVERLAP,
                f"tensor overlaps previous tensor {prev_name!r}",
                tensor=name, offset=start))
        if end > prev_end:
            prev_end = end
            prev_name = name


def verify_gguf_bytes(
    data: bytes,
    manifest: Optional[GGUFManifest] = None,
    *,
    block_size: Optional[int] = None,
    scan_heuristics: bool = False,
    strict: bool = False,
) -> IntegrityReport:
    """Verify a GGUF image in memory. Works without a manifest for structural checks."""
    issues: List[IntegrityIssue] = []
    file_sha = sha256_hex(data)
    report = IntegrityReport(ok=False, file_size=len(data), file_sha256=file_sha)
    if manifest is not None and not isinstance(manifest, GGUFManifest):
        try:
            manifest = GGUFManifest(manifest)
        except (ValueError, TypeError) as exc:
            report.issues = [IntegrityIssue(_ISSUE_BAD_MANIFEST, str(exc))]
            if strict:
                report.raise_for_status()
            return report
    if len(data) < 24:
        report.issues = [IntegrityIssue(_ISSUE_TRUNCATED, "file is too short to hold a GGUF header")]
        if strict:
            report.raise_for_status()
        return report
    try:
        version, alignment, _kv, data_offset, infos = parse_tensor_table(data)
    except _ParseError as exc:
        msg = str(exc)
        code = _ISSUE_TRUNCATED if "end of file" in msg else (
            _ISSUE_BAD_MAGIC if "magic" in msg else (
                _ISSUE_BAD_VERSION if "version" in msg else (
                    _ISSUE_BAD_ALIGNMENT if "alignment" in msg else _ISSUE_TRUNCATED)))
        report.issues = [IntegrityIssue(code, msg)]
        if strict:
            report.raise_for_status()
        return report

    report.version = version
    report.alignment = alignment
    report.data_offset = data_offset
    report.tensor_count = len(infos)
    if data_offset > len(data):
        issues.append(IntegrityIssue(
            _ISSUE_TRUNCATED, f"data section starts at {data_offset} beyond file size {len(data)}"))

    _structural_checks(data, alignment, data_offset, infos, issues)

    # Per-tensor digests of what is actually on disk.
    checks: List[TensorCheck] = []
    disk_blocks: Dict[str, Tuple[str, ...]] = {}
    for info in infos:
        origin = data_offset + info.rel_offset
        if info.ggml_type not in GGML_TYPES or any(d == 0 for d in info.dims):
            continue
        try:
            n_bytes = info.n_bytes
        except ValueError:
            continue
        if origin + n_bytes > len(data):
            continue
        blob = data[origin:origin + n_bytes]
        bs = block_size if block_size is not None else (
            manifest.block_size if manifest is not None else DEFAULT_BLOCK_SIZE)
        blocks = _tensor_blocks(data, origin, n_bytes, bs)
        disk_blocks[info.name] = blocks
        checks.append(TensorCheck(
            name=info.name, ggml_type=info.ggml_type, n_elements=info.n_elements,
            n_bytes=n_bytes, file_offset=origin, sha256=sha256_hex(blob), blocks=blocks,
        ))
        if scan_heuristics:
            # Scan every block for the two classic corruption patterns.
            for idx, pos in enumerate(range(origin, origin + n_bytes, bs)):
                chunk = data[pos:min(pos + bs, origin + n_bytes)]
                if len(chunk) >= 32 and all(b == 0 for b in chunk):
                    issues.append(IntegrityIssue(
                        _ISSUE_ZERO_BLOCK,
                        f"block {idx} is entirely zero ({len(chunk)} bytes)",
                        tensor=info.name, block_index=idx, offset=pos))
                elif len(chunk) >= 32 and all(b == 0xFF for b in chunk):
                    issues.append(IntegrityIssue(
                        _ISSUE_FF_BLOCK,
                        f"block {idx} is entirely 0xFF ({len(chunk)} bytes)",
                        tensor=info.name, block_index=idx, offset=pos))
    report.tensors = checks

    if manifest is not None:
        if manifest.file_sha256 and manifest.file_sha256.lower() != file_sha.lower():
            issues.append(IntegrityIssue(
                _ISSUE_FILE_SHA,
                f"file sha256 {file_sha[:16]}... does not match manifest {manifest.file_sha256[:16]}...",
                offset=0))
        disk_by_name = {c.name: c for c in checks}
        for name, expected in manifest.tensors.items():
            actual = disk_by_name.get(name)
            if actual is None:
                issues.append(IntegrityIssue(
                    _ISSUE_MISSING_TENSOR, "tensor listed in manifest is missing or unreadable",
                    tensor=name))
                continue
            exp_sha = str(expected.get("sha256", ""))
            if exp_sha and exp_sha.lower() != actual.sha256.lower():
                issues.append(IntegrityIssue(
                    _ISSUE_TENSOR_SHA, "tensor sha256 differs from manifest",
                    tensor=name, offset=actual.file_offset))
            exp_blocks = expected.get("blocks")
            if isinstance(exp_blocks, (list, tuple)):
                n_cmp = min(len(exp_blocks), len(actual.blocks))
                mismatch = [i for i in range(n_cmp)
                            if str(exp_blocks[i]).lower() != actual.blocks[i].lower()]
                if mismatch:
                    first = mismatch[0]
                    issues.append(IntegrityIssue(
                        _ISSUE_CORRUPT_BLOCK,
                        f"{len(mismatch)} block(s) differ from manifest; first at block {first}",
                        tensor=name, block_index=first,
                        offset=actual.file_offset + first * (
                            block_size if block_size is not None else manifest.block_size)))
                elif len(exp_blocks) != len(actual.blocks):
                    issues.append(IntegrityIssue(
                        _ISSUE_CORRUPT_BLOCK,
                        f"manifest has {len(exp_blocks)} blocks but tensor has {len(actual.blocks)}",
                        tensor=name, block_index=n_cmp))
        for name in disk_by_name:
            if name not in manifest.tensors:
                issues.append(IntegrityIssue(
                    _ISSUE_EXTRA_TENSOR, "tensor on disk is not present in manifest", tensor=name))

    report.issues = issues
    report.ok = not issues
    if strict:
        report.raise_for_status()
    return report


def verify_gguf_file(
    path: Union[str, os.PathLike[str]],
    manifest: Optional[Union[GGUFManifest, Mapping[str, Any], str, os.PathLike[str]]] = None,
    *,
    auto_manifest: bool = False,
    block_size: Optional[int] = None,
    scan_heuristics: bool = False,
    strict: bool = False,
) -> IntegrityReport:
    """Verify a GGUF file on disk, optionally against a manifest.

    ``manifest`` may be a :class:`GGUFManifest`, a plain mapping, or a path to a
    JSON manifest. With ``auto_manifest=True`` a sidecar ``<file>.integrity.json``
    is used when present. ``strict=True`` raises :class:`GGUFIntegrityError` on
    the first report with issues.
    """
    p = Path(path)
    data = p.read_bytes()
    man: Optional[GGUFManifest] = None
    if manifest is not None:
        try:
            if isinstance(manifest, GGUFManifest):
                man = manifest
            elif isinstance(manifest, Mapping):
                man = GGUFManifest(manifest)
            else:
                man = GGUFManifest.from_json_file(manifest)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            report = IntegrityReport(ok=False, file_size=len(data),
                                     file_sha256=sha256_hex(data),
                                     issues=[IntegrityIssue(_ISSUE_BAD_MANIFEST, str(exc))])
            if strict:
                report.raise_for_status()
            return report
    elif auto_manifest:
        sidecar = sidecar_manifest_path(p)
        if sidecar.exists():
            try:
                man = GGUFManifest.from_json_file(sidecar)
            except (ValueError, OSError, json.JSONDecodeError) as exc:
                report = IntegrityReport(ok=False, file_size=len(data),
                                         file_sha256=sha256_hex(data),
                                         issues=[IntegrityIssue(_ISSUE_BAD_MANIFEST, str(exc))])
                if strict:
                    report.raise_for_status()
                return report
    return verify_gguf_bytes(data, man, block_size=block_size,
                             scan_heuristics=scan_heuristics, strict=strict)


def sidecar_manifest_path(path: Union[str, os.PathLike[str]]) -> Path:
    p = Path(path)
    return p.with_name(p.name + ".integrity.json")


def write_manifest(path: Union[str, os.PathLike[str]],
                   block_size: int = DEFAULT_BLOCK_SIZE) -> Path:
    """Build and store the sidecar manifest for a GGUF file; returns its path."""
    p = Path(path)
    manifest = build_manifest(p, block_size=block_size)
    out = sidecar_manifest_path(p)
    manifest.save(out)
    return out


def load_checked(path: Union[str, os.PathLike[str]],
                 manifest: Optional[Union[GGUFManifest, Mapping[str, Any], str, os.PathLike[str]]] = None,
                 *,
                 auto_manifest: bool = True,
                 block_size: Optional[int] = None,
                 scan_heuristics: bool = False) -> IntegrityReport:
    """Strict load-time gate: verify and raise :class:`GGUFIntegrityError` on corruption."""
    return verify_gguf_file(path, manifest, auto_manifest=auto_manifest,
                            block_size=block_size, scan_heuristics=scan_heuristics,
                            strict=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Self-test entry point: run the pytest suite, then print the pass token."""
    import subprocess

    suite = Path(__file__).resolve().parent / "test_gguf_integrity.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

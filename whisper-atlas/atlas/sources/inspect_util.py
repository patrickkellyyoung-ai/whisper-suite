"""ATLAS-075: universal tensor inspection CLI helper.

Dumps a tensor table - ``name``, ``shape``, ``dtype``, ``mb``, ``shard`` - with
one schema for every tensor format ATLAS reads, so a GGUF file and a
Safetensors checkpoint can be listed, diffed, and audited with the same tool
and the same output contract.

Supported inputs
----------------
* ``*.gguf``                                 - metadata through ``GgufTensorSource``
* ``model.safetensors``                      - header-only, zero-copy mmap
* ``*.safetensors.index.json`` or a directory  - sharded checkpoint, lazy shards

Nothing here reads tensor data pages: GGUF goes through the existing source,
single-file Safetensors parses the 8-byte length + JSON header, and sharded
checkpoints go through ``ShardedSafetensorsSource.get_tensor_info`` which reads
one shard's header and no bytes. Inspection is therefore cheap on multi-GB
files and never writes to the model.

Schema
------
``SCHEMA`` is the frozen column list. It is identical for every format; only
the ``shard`` value differs (the GGUF file name, the shard file name, or the
single-file name). ``schema_lines()`` renders the column header so two
inspections can be compared for identical schema output.

CLI
---
    python -m atlas.sources.inspect_util PATH [--output text|json|csv]
                                            [--sort name|size|none]
                                            [--filter PATTERN] [--limit N]
    python -m atlas.sources.inspect_util --selftest
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import mmap
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.errors import InvalidModelError  # noqa: E402

# The one schema every format is normalised into. Order is part of the contract.
SCHEMA: tuple[str, ...] = ("name", "shape", "dtype", "mb", "shard")

# Safetensors dtype -> item size in bytes.
_SAFETENSORS_ITEMSIZE: dict[str, int] = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1,
}

_INDEX_FILENAME = "model.safetensors.index.json"
_BYTES_PER_MB = 1024 * 1024


@dataclass(frozen=True)
class TensorRow:
    """One row of the tensor table, format-independent."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    shard: str

    @property
    def mb(self) -> float:
        return round(self.nbytes / _BYTES_PER_MB, 4)

    def shape_text(self) -> str:
        return "x".join(str(d) for d in self.shape) if self.shape else "scalar"

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe row with the frozen SCHEMA keys in order."""
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "mb": self.mb,
            "shard": self.shard,
        }


@dataclass
class Inspection:
    """Result of inspecting one model path."""

    path: str
    format: str
    tensors: list[TensorRow]
    metadata: dict[str, Any]

    def rows(self, sort: str = "name", pattern: str | None = None,
             limit: int | None = None) -> list[TensorRow]:
        rows = list(self.tensors)
        if pattern:
            needle = pattern.lower()
            rows = [r for r in rows if needle in r.name.lower()]
        if sort == "name":
            rows.sort(key=lambda r: r.name)
        elif sort == "size":
            rows.sort(key=lambda r: (-r.nbytes, r.name))
        elif sort != "none":
            raise ValueError(f"unknown sort {sort!r} (use name, size or none)")
        if limit is not None:
            rows = rows[:limit]
        return rows

    @property
    def total_bytes(self) -> int:
        return sum(r.nbytes for r in self.tensors)

    def schema(self) -> tuple[str, ...]:
        return SCHEMA

    def schema_line(self) -> str:
        return " ".join(SCHEMA)


# ---------------------------------------------------------------------------
# format adapters
# ---------------------------------------------------------------------------

def _require_file(path: Path) -> Path:
    if not path.exists():
        raise InvalidModelError(f"model path not found: {path}")
    if path.is_dir():
        raise InvalidModelError(f"{path} is a directory; pass its {_INDEX_FILENAME}")
    return path


def _inspect_gguf(path: Path) -> Inspection:
    from atlas.sources.gguf_source import GgufTensorSource  # local: heavy import chain

    with GgufTensorSource(path) as src:
        rows = [
            TensorRow(name=t.name, shape=tuple(t.shape), dtype=t.dtype,
                      nbytes=t.nbytes, shard=path.name)
            for t in src.list_tensors()
        ]
        metadata = src.metadata()
    return Inspection(path=str(path), format="gguf", tensors=rows, metadata=metadata)


def _safetensors_header(path: Path) -> tuple[dict[str, Any], int, int]:
    """Return (header, data_start, file_size) without copying tensor bytes."""
    size = path.stat().st_size
    if size < 8:
        raise InvalidModelError(f"{path}: shorter than the 8-byte header length")
    fh = open(path, "rb")
    try:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    finally:
        fh.close()
    try:
        (header_len,) = struct.unpack_from("<Q", mm, 0)
        data_start = 8 + header_len
        if data_start > size:
            raise InvalidModelError(f"{path}: header length {header_len} exceeds file size {size}")
        try:
            header = json.loads(bytes(mm[8:data_start]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidModelError(f"{path}: malformed JSON header: {exc}") from exc
        if not isinstance(header, dict):
            raise InvalidModelError(f"{path}: header is not a JSON object")
        return header, data_start, size
    finally:
        mm.close()


def _inspect_safetensors(path: Path) -> Inspection:
    header, data_start, size = _safetensors_header(path)
    rows: list[TensorRow] = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise InvalidModelError(f"{path}: tensor {name!r} metadata is not an object")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in _SAFETENSORS_ITEMSIZE:
            raise InvalidModelError(f"{path}: tensor {name!r} unknown dtype {dtype!r}")
        if (not isinstance(shape, list)
                or any(not isinstance(d, int) or d < 0 for d in shape)):
            raise InvalidModelError(f"{path}: tensor {name!r} bad shape {shape!r}")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(not isinstance(v, int) or v < 0 for v in offsets)):
            raise InvalidModelError(f"{path}: tensor {name!r} bad data_offsets {offsets!r}")
        start, end = offsets
        if end < start or data_start + end > size:
            raise InvalidModelError(
                f"{path}: tensor {name!r} range [{start},{end}) exceeds the data section")
        count = 1
        for d in shape:
            count *= d
        expected = count * _SAFETENSORS_ITEMSIZE[dtype]
        if end - start != expected:
            raise InvalidModelError(
                f"{path}: tensor {name!r} occupies {end - start} bytes, "
                f"shape/dtype imply {expected}")
        rows.append(TensorRow(name=name, shape=tuple(shape), dtype=dtype,
                              nbytes=end - start, shard=path.name))
    meta_block = header.get("__metadata__") or {}
    return Inspection(path=str(path), format="safetensors", tensors=rows,
                      metadata=dict(meta_block))


def _inspect_sharded(path: Path) -> Inspection:
    from atlas.sources.sharded_safetensors import ShardedSafetensorsSource  # local import

    index_path = path / _INDEX_FILENAME if path.is_dir() else path
    with ShardedSafetensorsSource(index_path) as src:
        rows = []
        for name in src.tensor_names():
            info = src.get_tensor_info(name)  # header only; no tensor bytes read
            rows.append(TensorRow(name=info.name, shape=tuple(info.shape),
                                  dtype=info.dtype, nbytes=info.nbytes,
                                  shard=info.shard))
        metadata = dict(src.metadata)
        shards = src.shards()
    metadata.setdefault("shards", shards)
    return Inspection(path=str(index_path), format="safetensors-sharded",
                      tensors=rows, metadata=metadata)


def _looks_like_shard_index(path: Path) -> bool:
    if path.is_dir():
        return (path / _INDEX_FILENAME).is_file()
    return path.name.endswith(".index.json")


def _is_gguf(path: Path) -> bool:
    if path.suffix.lower() == ".gguf":
        return True
    with open(path, "rb") as fh:
        return fh.read(4) == b"GGUF"


def inspect_path(path: str | os.PathLike[str]) -> Inspection:
    """Inspect any supported model path and normalise it into one schema."""
    p = Path(path)
    if not p.exists():
        raise InvalidModelError(f"model path not found: {p}")
    if p.is_dir():
        if _looks_like_shard_index(p):
            return _inspect_sharded(p)
        raise InvalidModelError(
            f"{p} is a directory without {_INDEX_FILENAME}; pass a file")
    if _looks_like_shard_index(p):
        return _inspect_sharded(p)
    if _is_gguf(p):
        return _inspect_gguf(p)
    if p.suffix.lower() == ".safetensors":
        return _inspect_safetensors(p)
    raise InvalidModelError(f"{p}: unrecognised model format")


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def render_table(rows: Sequence[TensorRow]) -> str:
    """Fixed-width table with the frozen SCHEMA columns (plus a totals line)."""
    header = [c for c in SCHEMA]
    body = [[r.name, r.shape_text(), r.dtype, f"{r.mb:.4f}", r.shard] for r in rows]
    widths = [len(h) for h in header]
    for line in body:
        for i, cell in enumerate(line):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells: Iterable[str]) -> str:
        out = []
        for i, cell in enumerate(cells):
            # Numeric column is right-aligned; everything else left-aligned.
            out.append(cell.rjust(widths[i]) if i == 3 else cell.ljust(widths[i]))
        return "  ".join(out).rstrip()

    lines = [fmt(header), fmt(["-" * w for w in widths])]
    lines.extend(fmt(line) for line in body)
    total_mb = sum(r.nbytes for r in rows) / _BYTES_PER_MB
    lines.append("")
    lines.append(f"{len(rows)} tensors  {total_mb:.4f} MB")
    return "\n".join(lines)


def render_csv(rows: Sequence[TensorRow]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(SCHEMA)
    for r in rows:
        writer.writerow([r.name, r.shape_text(), r.dtype, f"{r.mb:.4f}", r.shard])
    return buf.getvalue().rstrip("\n")


def render_json(inspection: Inspection, rows: Sequence[TensorRow]) -> str:
    return json.dumps({
        "path": inspection.path,
        "format": inspection.format,
        "schema": list(SCHEMA),
        "count": len(rows),
        "total_mb": round(sum(r.nbytes for r in rows) / _BYTES_PER_MB, 4),
        "tensors": [r.as_dict() for r in rows],
    }, indent=2)


def render(inspection: Inspection, output: str = "text", sort: str = "name",
           pattern: str | None = None, limit: int | None = None) -> str:
    rows = inspection.rows(sort=sort, pattern=pattern, limit=limit)
    if output == "text":
        return render_table(rows)
    if output == "csv":
        return render_csv(rows)
    if output == "json":
        return render_json(inspection, rows)
    raise ValueError(f"unknown output {output!r} (use text, csv or json)")


def comparison_keys(inspection: Inspection) -> list[tuple]:
    """Per-tensor identity independent of container format and shard layout."""
    return sorted((r.name, tuple(r.shape), r.dtype, r.nbytes) for r in inspection.tensors)


def compare(left: Inspection, right: Inspection) -> dict[str, Any]:
    """Schema + tensor identity diff between two inspections."""
    a, b = comparison_keys(left), comparison_keys(right)
    only_left = sorted(set(a) - set(b))
    only_right = sorted(set(b) - set(a))
    return {
        "schema_identical": left.schema() == right.schema(),
        "schema": list(SCHEMA),
        "tensor_count": {"left": len(a), "right": len(b)},
        "identical_tensors": not only_left and not only_right and a == b,
        "only_in_left": [t[0] for t in only_left],
        "only_in_right": [t[0] for t in only_right],
    }


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------

def _fixtures_root() -> Path:
    return _ROOT / "fixtures" / "golden_llama_tiny"


def _selftest() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    fx = _fixtures_root()
    gguf_path = fx / "model_f32.gguf"
    st_path = fx / "single_safetensors" / "model.safetensors"
    shard_dir = fx / "sharded_safetensors"

    if not gguf_path.is_file() or not st_path.is_file():
        print(f"ATLAS-075 FAIL: golden fixtures missing under {fx}")
        return 1

    before = {p: (p.stat().st_size, p.stat().st_mtime_ns)
              for p in (gguf_path, st_path, shard_dir / _INDEX_FILENAME)}

    gguf = inspect_path(gguf_path)
    st = inspect_path(st_path)
    sharded = inspect_path(shard_dir)

    # --- the acceptance criterion: identical schema output -------------------
    check("GGUF and Safetensors share the same schema",
          gguf.schema() == st.schema() == SCHEMA)
    check("schema line is byte-identical across formats",
          gguf.schema_line() == st.schema_line() == " ".join(SCHEMA))
    cmp_result = compare(gguf, st)
    check("GGUF and Safetensors expose the same tensors (name/shape/dtype/bytes)",
          cmp_result["identical_tensors"] and cmp_result["tensor_count"]["left"] == 21,
          json.dumps(cmp_result))
    check("GGUF metadata is exposed", gguf.metadata.get("general.architecture") == "llama")

    # Text output: identical column structure, shard column differs only in value.
    gt = render_table(gguf.rows()).splitlines()
    stt = render_table(st.rows()).splitlines()
    check("text output has the same header and column layout",
          gt[0].split() == list(SCHEMA) and stt[0].split() == list(SCHEMA)
          and len(gt[0]) == len(stt[0]))
    check("text output has one line per tensor plus header/rule/totals",
          len(gt) == len(stt) == 21 + 4)

    # CSV / JSON keep the frozen schema too.
    gt_csv = render(gguf, "csv").splitlines()
    st_csv = render(st, "csv").splitlines()
    check("CSV header is identical across formats",
          gt_csv[0] == st_csv[0] == ",".join(SCHEMA))
    payload = json.loads(render(st, "json"))
    check("JSON carries the schema and one object per tensor",
          payload["schema"] == list(SCHEMA) and payload["count"] == 21
          and list(payload["tensors"][0]) == list(SCHEMA))

    # --- sharded checkpoint ------------------------------------------------
    check("sharded index resolves to the sharded reader",
          sharded.format == "safetensors-sharded" and len(sharded.tensors) == 21)
    check("shard column names the shard file each tensor lives in",
          {r.shard for r in sharded.tensors} == {"model-00001-of-00002.safetensors",
                                                 "model-00002-of-00002.safetensors"})
    check("sharded and single-file tensors agree",
          compare(st, sharded)["identical_tensors"])

    # --- sorting / filtering / limiting ------------------------------------
    names = [r.name for r in st.rows()]
    check("default sort is by name", names == sorted(names))
    biggest = st.rows(sort="size")[0]
    check("size sort puts the largest tensor first",
          biggest.nbytes == max(r.nbytes for r in st.tensors))
    check("filter matches substrings", all("embed" in r.name for r in st.rows(pattern="embed"))
          and len(st.rows(pattern="embed")) == 1)
    check("limit truncates after sorting", len(st.rows(limit=3)) == 3)
    check("source order is preserved with sort=none",
          [r.name for r in st.rows(sort="none")] == [r.name for r in st.tensors])

    # --- MB accounting ------------------------------------------------------
    row = next(r for r in st.tensors if r.name == "model.embed_tokens.weight")
    check("mb is MiB with 4 decimals", row.mb == round(65536 / (1024 * 1024), 4) == 0.0625)
    check("totals sum every tensor", st.total_bytes == sum(r.nbytes for r in st.tensors))

    # --- refusals are loud --------------------------------------------------
    import tempfile

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        bad = root / "bad.safetensors"
        bad.write_bytes(struct.pack("<Q", 4) + b"nope")
        try:
            inspect_path(bad)
            check("garbage header is rejected", False)
        except InvalidModelError:
            check("garbage header is rejected", True)

        lying = root / "lying.safetensors"
        header = json.dumps({"a": {"dtype": "F32", "shape": [4],
                                   "data_offsets": [0, 16]}}).encode()
        lying.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)
        try:
            inspect_path(lying)
            check("truncated data section is rejected", False)
        except InvalidModelError:
            check("truncated data section is rejected", True)

        empty_dir = root / "empty_dir"
        empty_dir.mkdir()
        try:
            inspect_path(empty_dir)
            check("directory without an index is rejected", False)
        except InvalidModelError:
            check("directory without an index is rejected", True)

        try:
            inspect_path(root / "nope.gguf")
            check("missing path is rejected", False)
        except InvalidModelError:
            check("missing path is rejected", True)

    after = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in before}
    check("inspection left the fixtures untouched", before == after)

    if failures:
        print(f"ATLAS-075 FAIL: {failures}")
        return 1
    print("ATLAS-075 PASS")
    print("TENSOR_TABLE_OK")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="inspect_util",
        description="Dump a tensor table (name, shape, dtype, mb, shard) for GGUF, "
                    "Safetensors and sharded Safetensors checkpoints.")
    ap.add_argument("path", nargs="?", help="model file, index JSON, or shard directory")
    ap.add_argument("--output", choices=("text", "json", "csv"), default="text")
    ap.add_argument("--sort", choices=("name", "size", "none"), default="name")
    ap.add_argument("--filter", default=None, help="only tensors whose name contains this")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--compare", metavar="OTHER", default=None,
                    help="compare against another model path and report identity")
    ap.add_argument("--selftest", action="store_true", help="run the built-in verification")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.path:
        ap.error("path is required unless --selftest is given")

    inspection = inspect_path(args.path)
    print(render(inspection, args.output, args.sort, args.filter, args.limit))
    if args.compare:
        print(json.dumps(compare(inspection, inspect_path(args.compare)), indent=2))
    return 0


if __name__ == "__main__":
    # Bare `python inspect_util.py` verifies itself; anything else is the CLI.
    raise SystemExit(_selftest() if len(sys.argv) == 1 else main())

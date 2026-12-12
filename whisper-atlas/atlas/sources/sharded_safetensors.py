"""ATLAS-065: sharded safetensors loader with lazy per-shard mmap opening.

Resolves logical tensor names across N shard files through a
``model.safetensors.index.json`` weight map, without merging shards and
without opening any shard file until a tensor that lives in it is actually
read.

Design notes
------------
* The constructor reads ONLY the index JSON. ``opened_shards`` stays empty
  until the first tensor on a shard is requested (``get_tensor`` /
  ``get_tensor_info`` / ``iter_tensors`` touch only the needed shard).
* Each shard is opened once: the file handle and its ``mmap`` are cached,
  the safetensors header is parsed and fully validated at open time, and the
  index claims for that shard are cross-checked against the header so an
  index/shard disagreement fails loudly instead of returning wrong bytes.
* Tensor bytes are copied out of the mmap into a NumPy array, so callers can
  close the source (or keep using the array) without dangling views.
* Shard file names from the index must be plain basenames - a weight map
  pointing outside the checkpoint directory (``../elsewhere``) is rejected.

Standard safetensors layout per shard: 8-byte little-endian header length,
JSON header (``__metadata__`` plus per-tensor ``dtype`` / ``shape`` /
``data_offsets``), then raw tensor bytes at ``header_end + start``.
"""
from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

INDEX_FILENAME = "model.safetensors.index.json"

# Safetensors dtype -> NumPy dtype (BF16 handled specially: no native NumPy type).
_DTYPES: dict[str, np.dtype] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("<i1"),
    "U64": np.dtype("<u8"),
    "U32": np.dtype("<u4"),
    "U16": np.dtype("<u2"),
    "U8": np.dtype("<u1"),
    "BOOL": np.dtype("?"),
}


class ShardedSafetensorsError(ValueError):
    """Malformed index, shard header, or tensor range in a sharded checkpoint."""


class ShardDiagnosticError(ShardedSafetensorsError):
    """ATLAS-066: structured shard failure naming the exact shard and affected tensors."""

    code = "SHARD_ERROR"

    def __init__(self, shard: str, path, tensors, detail: str = "") -> None:
        self.shard = shard
        self.path = str(path)
        self.tensors = list(tensors)
        self.detail = detail
        super().__init__(self._format())

    def _format(self) -> str:
        shown = ", ".join(self.tensors[:5]) + (f", ... (+{len(self.tensors) - 5} more)" if len(self.tensors) > 5 else "")
        base = self._headline()
        extra = f" - {self.detail}" if self.detail else ""
        return f"{self.code}: {base}{extra}; {len(self.tensors)} affected tensor(s): {shown}"

    def _headline(self) -> str:
        return f"shard {self.shard!r} failed ({self.path})"

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "shard": self.shard,
            "path": self.path,
            "detail": self.detail,
            "affected_tensors": list(self.tensors),
            "affected_count": len(self.tensors),
        }


class MissingShardError(ShardDiagnosticError, FileNotFoundError):
    """A shard named by the index is absent from disk (also a FileNotFoundError)."""

    code = "MISSING_SHARD"

    def _headline(self) -> str:
        return f"shard listed in index is missing: {self.path} (shard {self.shard!r})"


class CorruptShardError(ShardDiagnosticError):
    """A shard exists but its header/ranges are unreadable or disagree with the index."""

    code = "CORRUPT_SHARD"

    def _headline(self) -> str:
        return f"shard {self.shard!r} is corrupt ({self.path})"


@dataclass(frozen=True)
class TensorInfo:
    """Where one logical tensor lives, without reading any of its bytes."""

    name: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    start: int          # byte offset relative to the shard's data section
    end: int            # exclusive
    nbytes: int


@dataclass
class _Shard:
    path: Path
    header: dict
    data_start: int
    file_obj: object = None
    mm: mmap.mmap | None = None


def _validate_header(header: dict, data_start: int, file_size_hint: int,
                     shard_name: str) -> None:
    """Bounds/size/overlap validation for one shard header."""
    ranges: list[tuple[int, int, str]] = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ShardedSafetensorsError(f"{shard_name}: tensor {name!r} metadata is not an object")
        dtype_name = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype_name == "BF16":
            itemsize = 2
        elif dtype_name in _DTYPES:
            itemsize = _DTYPES[dtype_name].itemsize
        else:
            raise ShardedSafetensorsError(f"{shard_name}: tensor {name!r} unknown dtype {dtype_name!r}")
        if not isinstance(shape, list) or any(not isinstance(d, int) or d < 0 for d in shape):
            raise ShardedSafetensorsError(f"{shard_name}: tensor {name!r} bad shape {shape!r}")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(not isinstance(v, int) or v < 0 for v in offsets)):
            raise ShardedSafetensorsError(f"{shard_name}: tensor {name!r} bad data_offsets {offsets!r}")
        start, end = offsets
        count = 1
        for d in shape:
            count *= d
        expected = count * itemsize
        if end - start != expected:
            raise ShardedSafetensorsError(
                f"{shard_name}: tensor {name!r} occupies {end - start} bytes, "
                f"shape/dtype imply {expected}")
        if data_start + end > file_size_hint:
            raise ShardedSafetensorsError(
                f"{shard_name}: tensor {name!r} range [{start},{end}) exceeds shard bytes")
        ranges.append((start, end, name))
    ranges.sort()
    for (_, prev_end, prev_name), (start, _, name) in zip(ranges, ranges[1:]):
        if start < prev_end:
            raise ShardedSafetensorsError(
                f"{shard_name}: tensors {prev_name!r} and {name!r} overlap in the data section")


class ShardedSafetensorsSource:
    """Lazy random access to logical tensors spread over safetensors shards."""

    def __init__(self, index_path: str | Path):
        self.index_path = Path(index_path)
        if self.index_path.is_dir():
            self.index_path = self.index_path / INDEX_FILENAME
        if not self.index_path.is_file():
            raise FileNotFoundError(f"safetensors index not found: {self.index_path}")
        self.directory = self.index_path.parent
        try:
            index = json.loads(self.index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ShardedSafetensorsError(f"{self.index_path}: invalid JSON index: {exc}") from exc
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ShardedSafetensorsError(f"{self.index_path}: index has no weight_map")
        self.metadata: dict = index.get("metadata") or {}
        self._weight_map: dict[str, str] = {}
        for tensor_name, shard_name in weight_map.items():
            if (not isinstance(shard_name, str) or not shard_name
                    or Path(shard_name).name != shard_name or shard_name in (".", "..")):
                raise ShardedSafetensorsError(
                    f"index maps {tensor_name!r} to unsafe shard name {shard_name!r}")
            self._weight_map[str(tensor_name)] = shard_name
        self._expected_total = self.metadata.get("total_size")
        self._shards: dict[str, _Shard] = {}

    # -- construction helpers -------------------------------------------------
    @classmethod
    def from_directory(cls, directory: str | Path) -> "ShardedSafetensorsSource":
        return cls(Path(directory) / INDEX_FILENAME)

    # -- index-only queries (open nothing) ------------------------------------
    def tensor_names(self) -> list[str]:
        """All logical tensor names, in index order."""
        return list(self._weight_map)

    def __len__(self) -> int:
        return len(self._weight_map)

    def __contains__(self, name: str) -> bool:
        return name in self._weight_map

    def shard_for(self, name: str) -> str:
        try:
            return self._weight_map[name]
        except KeyError:
            raise KeyError(f"unknown tensor {name!r}") from None

    def shards(self) -> list[str]:
        """Distinct shard filenames in first-use index order."""
        seen: list[str] = []
        for shard_name in self._weight_map.values():
            if shard_name not in seen:
                seen.append(shard_name)
        return seen

    def tensors_on_shard(self, shard_name: str) -> list[str]:
        return [n for n, s in self._weight_map.items() if s == shard_name]

    @property
    def opened_shards(self) -> list[str]:
        """Shards mmap-opened so far (empty until first real tensor read)."""
        return list(self._shards)

    # -- lazy shard opening -----------------------------------------------------
    def _open_shard(self, shard_name: str) -> _Shard:
        if shard_name in self._shards:
            return self._shards[shard_name]
        path = self.directory / shard_name
        if not path.is_file():
            raise MissingShardError(shard_name, path, self.tensors_on_shard(shard_name))
        fh = open(path, "rb")
        try:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            if len(mm) < 8:
                raise ShardedSafetensorsError(f"{shard_name}: file shorter than the 8-byte header length")
            (header_len,) = struct.unpack_from("<Q", mm, 0)
            data_start = 8 + header_len
            if data_start > len(mm):
                raise ShardedSafetensorsError(f"{shard_name}: header length {header_len} exceeds file size")
            try:
                header = json.loads(bytes(mm[8:data_start]).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ShardedSafetensorsError(f"{shard_name}: malformed JSON header: {exc}") from exc
            if not isinstance(header, dict):
                raise ShardedSafetensorsError(f"{shard_name}: header is not a JSON object")
            _validate_header(header, data_start, len(mm), shard_name)
            indexed = set(self.tensors_on_shard(shard_name))
            in_header = set(header) - {"__metadata__"}
            if indexed != in_header:
                raise ShardedSafetensorsError(
                    f"{shard_name}: index/header disagree "
                    f"(only in index: {sorted(indexed - in_header)}, "
                    f"only in header: {sorted(in_header - indexed)})")
            shard = _Shard(path=path, header=header, data_start=data_start, file_obj=fh, mm=mm)
        except ShardDiagnosticError:
            fh.close()
            raise
        except ShardedSafetensorsError as exc:
            fh.close()
            raise CorruptShardError(shard_name, path, self.tensors_on_shard(shard_name), str(exc)) from exc
        except (ValueError, OSError) as exc:  # e.g. empty file cannot be mmapped
            fh.close()
            raise CorruptShardError(shard_name, path, self.tensors_on_shard(shard_name), f"unreadable: {exc}") from exc
        except Exception:
            fh.close()
            raise
        self._shards[shard_name] = shard
        return shard

    def diagnose_shards(self) -> list[ShardDiagnosticError]:
        """Check every shard named by the index; return structured errors, never raise.

        Healthy shards that were not open before the call are closed again, so a
        diagnosis leaves no extra handles behind.
        """
        problems: list[ShardDiagnosticError] = []
        for shard_name in self.shards():
            was_open = shard_name in self._shards
            try:
                self._open_shard(shard_name)
            except ShardDiagnosticError as exc:
                problems.append(exc)
                continue
            if not was_open:
                shard = self._shards.pop(shard_name)
                try:
                    if shard.mm is not None:
                        shard.mm.close()
                finally:
                    if shard.file_obj is not None:
                        shard.file_obj.close()
        return problems

    # -- tensor access ------------------------------------------------------------
    def get_tensor_info(self, name: str) -> TensorInfo:
        shard_name = self.shard_for(name)
        shard = self._open_shard(shard_name)
        meta = shard.header[name]
        start, end = meta["data_offsets"]
        return TensorInfo(
            name=name, shard=shard_name, dtype=meta["dtype"],
            shape=tuple(meta["shape"]), start=start, end=end, nbytes=end - start)

    def get_tensor(self, name: str) -> np.ndarray:
        """Copy one tensor out of its shard's mmap as a NumPy array."""
        shard_name = self.shard_for(name)
        shard = self._open_shard(shard_name)
        meta = shard.header[name]
        start, end = meta["data_offsets"]
        raw = bytes(shard.mm[shard.data_start + start: shard.data_start + end])
        shape = tuple(meta["shape"])
        if meta["dtype"] == "BF16":
            widened = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
            return widened.reshape(shape).copy()
        arr = np.frombuffer(raw, dtype=_DTYPES[meta["dtype"]])
        return arr.reshape(shape).copy()

    def iter_tensors(self) -> Iterator[tuple[str, np.ndarray]]:
        """Yield (name, array) in index order, opening shards lazily as needed."""
        for name in self._weight_map:
            yield name, self.get_tensor(name)

    def validate_total_size(self) -> int:
        """Sum every tensor's bytes (opening each shard once) vs index metadata."""
        total = 0
        for shard_name in self.shards():
            shard = self._open_shard(shard_name)
            for name in self.tensors_on_shard(shard_name):
                start, end = shard.header[name]["data_offsets"]
                total += end - start
        if self._expected_total is not None and total != self._expected_total:
            raise ShardedSafetensorsError(
                f"index total_size={self._expected_total} but tensors occupy {total} bytes")
        return total

    # -- lifecycle ------------------------------------------------------------
    def close(self) -> None:
        for shard in self._shards.values():
            try:
                if shard.mm is not None:
                    shard.mm.close()
            finally:
                if shard.file_obj is not None:
                    shard.file_obj.close()
        self._shards.clear()

    def __enter__(self) -> "ShardedSafetensorsSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):  # best effort; explicit close() is the contract
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "INDEX_FILENAME",
    "ShardDiagnosticError",
    "MissingShardError",
    "CorruptShardError",
    "ShardedSafetensorsError",
    "ShardedSafetensorsSource",
    "TensorInfo",
]


# ----------------------------------------------------------------------------- self-test
# ATLAS-066: missing-shard & corrupted-shard diagnostics. Test shards are tiny
# synthetic files written to a temp dir; the golden fixture is only read.

def _write_shard(path: Path, tensors: dict[str, "np.ndarray"]) -> None:
    header: dict = {}
    blobs: list[bytes] = []
    pos = 0
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [pos, pos + len(raw)]}
        blobs.append(raw)
        pos += len(raw)
    hbytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + b"".join(blobs))


def _make_checkpoint(root: Path, extra_in_index: dict[str, str] | None = None) -> tuple[str, str]:
    s1, s2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    _write_shard(root / s1, {"a": np.arange(4, dtype="f4"), "b": np.ones((2, 2), dtype="f4")})
    _write_shard(root / s2, {"c": np.full(3, 7, dtype="f4"), "d": np.zeros(5, dtype="f4")})
    wmap = {"a": s1, "b": s1, "c": s2, "d": s2}
    wmap.update(extra_in_index or {})
    (root / INDEX_FILENAME).write_text(
        json.dumps({"metadata": {"total_size": 4 * (4 + 4 + 3 + 5)}, "weight_map": wmap}), encoding="utf-8")
    return s1, s2


def _selftest() -> int:
    import tempfile

    failures: list[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        s1, s2 = _make_checkpoint(root)

        with ShardedSafetensorsSource(root) as src:
            check("healthy checkpoint diagnoses clean", src.diagnose_shards() == [] and src.opened_shards == [])
            check("healthy tensor reads", src.get_tensor("c").tolist() == [7.0, 7.0, 7.0])

        # --- remove shard 2 -> structured MISSING_SHARD ---------------------
        (root / s2).unlink()
        with ShardedSafetensorsSource(root) as src:
            check("shard 1 tensors still readable (lazy)", src.get_tensor("a").tolist() == [0.0, 1.0, 2.0, 3.0])
            try:
                src.get_tensor("c")
                check("removing shard 2 raises", False)
            except MissingShardError as exc:
                d = exc.to_dict()
                check("removing shard 2 produces MISSING_SHARD", exc.code == "MISSING_SHARD" and d["code"] == "MISSING_SHARD")
                check("reports exact missing shard filename", exc.shard == s2 and d["shard"] == s2 and s2 in str(exc))
                check("reports affected tensor names", exc.tensors == ["c", "d"] and d["affected_tensors"] == ["c", "d"] and d["affected_count"] == 2)
                check("error is also FileNotFoundError and ShardedSafetensorsError",
                      isinstance(exc, FileNotFoundError) and isinstance(exc, ShardedSafetensorsError))
                check("to_dict is JSON serializable", json.loads(json.dumps(d)) == d)
            probs = src.diagnose_shards()
            check("diagnose_shards lists exactly the missing shard", [(p.code, p.shard) for p in probs] == [("MISSING_SHARD", s2)])
            check("diagnosis leaves only the previously-read shard open", src.opened_shards == [s1])

        # --- corrupt shards -> CORRUPT_SHARD ----------------------------------
        def corrupt_case(label: str, mutate, expect_tensors: list[str], shard: str) -> None:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t2:
                r2 = Path(t2)
                _make_checkpoint(r2)
                mutate(r2 / shard)
                with ShardedSafetensorsSource(r2) as s:
                    try:
                        s.get_tensor(expect_tensors[0])
                        check(f"{label}: raises CORRUPT_SHARD", False)
                    except CorruptShardError as exc:
                        check(f"{label}: CORRUPT_SHARD names shard + tensors",
                              exc.code == "CORRUPT_SHARD" and exc.shard == shard and exc.tensors == expect_tensors and bool(exc.detail))
                    except Exception as exc:  # noqa: BLE001
                        check(f"{label}: raised {type(exc).__name__} instead", False)
                    check(f"{label}: diagnose reports it", [p.shard for p in s.diagnose_shards()] == [shard])

        corrupt_case("truncated to 5 bytes", lambda p: p.write_bytes(b"\x01\x02\x03\x04\x05"), ["a", "b"], s1)
        corrupt_case("empty file", lambda p: p.write_bytes(b""), ["c", "d"], s2)
        corrupt_case("header length lies", lambda p: p.write_bytes(struct.pack("<Q", 10**9) + b"{}"), ["a", "b"], s1)
        corrupt_case("garbage JSON header", lambda p: p.write_bytes(struct.pack("<Q", 4) + b"nope"), ["c", "d"], s2)
        corrupt_case("data truncated past offsets", lambda p: p.write_bytes(p.read_bytes()[:-6]), ["c", "d"], s2)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t3:
            r3 = Path(t3)
            _make_checkpoint(r3, extra_in_index={"ghost": "model-00001-of-00002.safetensors"})
            with ShardedSafetensorsSource(r3) as s:
                probs = s.diagnose_shards()
                check("index/header disagreement flagged as CORRUPT_SHARD",
                      len(probs) == 1 and probs[0].code == "CORRUPT_SHARD" and "ghost" in probs[0].detail)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t4:
            r4 = Path(t4)
            names = {f"t{i}": "gone.safetensors" for i in range(12)}
            (r4 / INDEX_FILENAME).write_text(json.dumps({"weight_map": names}), encoding="utf-8")
            with ShardedSafetensorsSource(r4) as s:
                msg = str(s.diagnose_shards()[0])
                check("long affected-tensor lists are truncated in message but complete in data",
                      "+7 more" in msg and len(s.diagnose_shards()[0].tensors) == 12)

    # --- real golden fixture: read-only -----------------------------------------
    fx = Path(__file__).resolve().parents[2] / "fixtures" / "golden_llama_tiny" / "sharded_safetensors"
    if (fx / INDEX_FILENAME).is_file():
        before_fx = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in fx.iterdir())
        with ShardedSafetensorsSource(fx) as g:
            check("golden sharded fixture diagnoses clean", g.diagnose_shards() == [] and g.opened_shards == [])
            real_s2 = g.shards()[1]
            real_s2_tensors = g.tensors_on_shard(real_s2)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t5:
            r5 = Path(t5)
            (r5 / INDEX_FILENAME).write_text((fx / INDEX_FILENAME).read_text(encoding="utf-8"), encoding="utf-8")
            with ShardedSafetensorsSource(r5) as g2:
                by_shard = {p.shard: p for p in g2.diagnose_shards()}
                check("real index: both absent shards reported with exact tensors",
                      set(by_shard) == set(g2.shards()) and by_shard[real_s2].tensors == real_s2_tensors and len(real_s2_tensors) > 0
                      and all(p.code == "MISSING_SHARD" for p in by_shard.values()))
        after_fx = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in fx.iterdir())
        check("golden fixture untouched (names/sizes/mtimes identical)", after_fx == before_fx and len(before_fx) >= 3)
    else:
        check("golden sharded fixture present", False)

    if failures:
        print(f"ATLAS-066 FAIL: {failures}")
        return 1
    print("ATLAS-066 PASS")
    return 0


def main() -> int:
    return _selftest()


if __name__ == "__main__":
    raise SystemExit(main())

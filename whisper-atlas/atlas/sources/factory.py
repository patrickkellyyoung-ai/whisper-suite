"""ATLAS-067: universal ``open_tensor_source(path)`` factory.

One entry point that turns "some path to a model" into a ``TensorSource``, whatever the
container.  Callers write inspection / loading code once against the ABC and it runs
identically on all three layouts ATLAS supports:

    SourceKind.GGUF                 one ``.gguf`` file          -> GgufTensorSource
    SourceKind.SAFETENSORS_SINGLE   one ``.safetensors`` file   -> SafetensorsTensorSource
    SourceKind.SAFETENSORS_SHARDED  ``*.index.json`` + shards   -> ShardedTensorSource

Detection never trusts a file extension: GGUF and safetensors are recognised by magic
bytes / header shape (``atlas.format_detect``), and a sharded checkpoint by the
``weight_map`` inside its index JSON.  A directory is resolved by convention:

    index json present            -> sharded (an index wins over a stray model.safetensors,
                                     which is how Hugging Face checkpoints behave)
    model.safetensors present     -> single safetensors
    exactly one *.gguf present    -> that GGUF  (several *.gguf is ambiguous: pass the file)

``ShardedTensorSource`` is built from one zero-copy ``SafetensorsTensorSource`` per shard,
so sharded reads copy nothing either and shard files are never merged.  Shards are opened
lazily: constructing it only reads the index and checks the shard files exist; a shard is
mapped (and cross-checked against the index) the first time one of its tensors is needed,
and ``list_tensors()`` opens them all because it must report shapes.

Every failure surfaces as an ``atlas.errors.AtlasError`` subclass, never a bare
``struct.error`` / ``JSONDecodeError`` / ``OSError``.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas import format_detect  # noqa: E402
from atlas.errors import AtlasError, InvalidModelError  # noqa: E402
from atlas.interfaces import TensorInfo, TensorSource  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402
from atlas.sources.safetensors_source import (  # noqa: E402
    CONFIG_FILENAME,
    INDEX_FILENAME,
    WEIGHTS_FILENAME,
    SafetensorsTensorSource,
)

PASS_TOKEN = "ATLAS_067_FACTORY_PASS"
_MAX_INDEX_BYTES = 64 * 1024 * 1024


class SourceKind(str, Enum):
    GGUF = "GGUF"
    SAFETENSORS_SINGLE = "SAFETENSORS_SINGLE"
    SAFETENSORS_SHARDED = "SAFETENSORS_SHARDED"


class Resolved(NamedTuple):
    kind: SourceKind
    path: Path  # the concrete file to open (the .gguf / .safetensors / index json)


def _bad(msg: str) -> InvalidModelError:
    return InvalidModelError(cause=msg)


# --------------------------------------------------------------------------- detection
def _read_index(path: Path) -> dict | None:
    """Return the parsed index if ``path`` is a safetensors index json, else None."""
    try:
        if path.stat().st_size > _MAX_INDEX_BYTES:
            return None
        with path.open("rb") as fh:
            if fh.read(1) != b"{":
                return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and isinstance(data.get("weight_map"), dict):
        return data
    return None


def resolve_source(path: str | os.PathLike[str]) -> Resolved:
    """Classify ``path`` and name the concrete file that should be opened."""
    try:
        p = Path(path)
    except TypeError as exc:
        raise _bad(f"not a path: {path!r}") from exc
    if not p.exists():
        raise _bad(f"path not found: {p}")

    if p.is_dir():
        index = p / INDEX_FILENAME
        if index.is_file():
            return Resolved(SourceKind.SAFETENSORS_SHARDED, index)
        weights = p / WEIGHTS_FILENAME
        if weights.is_file():
            return Resolved(SourceKind.SAFETENSORS_SINGLE, weights)
        ggufs = sorted(c for c in p.iterdir() if c.is_file() and c.suffix.lower() == ".gguf")
        if len(ggufs) == 1:
            return Resolved(SourceKind.GGUF, ggufs[0])
        if len(ggufs) > 1:
            names = ", ".join(c.name for c in ggufs[:4])
            raise _bad(f"{p}: {len(ggufs)} .gguf files ({names}...) is ambiguous; pass one file")
        raise _bad(f"{p}: no {INDEX_FILENAME}, {WEIGHTS_FILENAME} or .gguf file found")

    if _read_index(p) is not None:
        return Resolved(SourceKind.SAFETENSORS_SHARDED, p)
    try:
        detected = format_detect.detect(p)
    except (format_detect.FormatDetectError, OSError) as exc:
        raise _bad(f"{p}: cannot inspect file ({exc})") from exc
    if detected == "GGUF":
        return Resolved(SourceKind.GGUF, p)
    if detected == format_detect.SAFETENSORS:
        return Resolved(SourceKind.SAFETENSORS_SINGLE, p)
    raise _bad(f"{p.name}: not a GGUF, safetensors or safetensors-index file")


def detect_source_kind(path: str | os.PathLike[str]) -> SourceKind:
    return resolve_source(path).kind


# --------------------------------------------------------------------------- sharded
class ShardedTensorSource(TensorSource):
    """``TensorSource`` over N safetensors shards, zero-copy, shards never merged."""

    def __init__(self, index: str | os.PathLike[str]) -> None:
        self._shards: dict[str, SafetensorsTensorSource] = {}
        self._closed = False
        p = Path(index)
        if p.is_dir():
            p = p / INDEX_FILENAME
        if not p.is_file():
            raise _bad(f"safetensors index not found: {p}")
        self.index_path = p
        self.directory = p.parent
        self.config_path = self.directory / CONFIG_FILENAME
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _bad(f"{p.name}: invalid JSON index ({exc})") from exc
        wmap = raw.get("weight_map") if isinstance(raw, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise _bad(f"{p.name}: index has no weight_map")
        self._index_meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        self._weight_map: dict[str, str] = {}
        for tname, shard in wmap.items():
            if (not isinstance(shard, str) or not shard or shard in (".", "..")
                    or Path(shard).name != shard or "/" in shard or "\\" in shard):
                raise _bad(f"{p.name}: tensor {tname!r} maps to unsafe shard name {shard!r}")
            self._weight_map[str(tname)] = shard
        self._shard_names = list(dict.fromkeys(self._weight_map.values()))

        missing = [s for s in self._shard_names if not (self.directory / s).is_file()]
        if missing:
            affected = [t for t, s in self._weight_map.items() if s in missing]
            raise _bad(f"MISSING_SHARD: {', '.join(missing)} not found in {self.directory}; "
                       f"{len(affected)} tensors affected, e.g. {', '.join(affected[:3])}")

        self._config: dict[str, Any] | None = None
        if self.config_path.is_file():
            try:
                cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _bad(f"{CONFIG_FILENAME}: malformed JSON ({exc})") from exc
            if not isinstance(cfg, dict):
                raise _bad(f"{CONFIG_FILENAME}: top level is not a JSON object")
            self._config = cfg

    # -- lazy shard access
    @property
    def opened_shards(self) -> list[str]:
        return list(self._shards)

    @property
    def shard_names(self) -> list[str]:
        return list(self._shard_names)

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise ValueError("ShardedTensorSource is closed")

    def _shard(self, name: str) -> SafetensorsTensorSource:
        self._require_open()
        if name in self._shards:
            return self._shards[name]
        src = SafetensorsTensorSource(self.directory / name)
        try:
            indexed = {t for t, s in self._weight_map.items() if s == name}
            actual = {t.name for t in src.list_tensors()}
            if indexed != actual:
                raise _bad(f"{name}: index/header disagree (only in index: {sorted(indexed - actual)[:3]}, "
                           f"only in shard: {sorted(actual - indexed)[:3]})")
        except BaseException:
            try:
                src.close()
            except BufferError:
                pass
            raise
        self._shards[name] = src
        return src

    def _open_all(self) -> None:
        for name in self._shard_names:
            self._shard(name)
        expected = self._index_meta.get("total_size")
        if isinstance(expected, int) and not isinstance(expected, bool):
            total = sum(t.nbytes for s in self._shards.values() for t in s.list_tensors())
            if total != expected:
                raise _bad(f"{self.index_path.name}: total_size={expected} but shards hold {total} bytes")

    # -- TensorSource API
    def format_name(self) -> str:
        return "safetensors"

    def metadata(self) -> dict[str, Any]:
        cfg = self._config
        arch = None
        if cfg:
            archs = cfg.get("architectures")
            arch = archs[0] if isinstance(archs, list) and archs else cfg.get("model_type")
        return {
            "format": "safetensors",
            "layout": "sharded",
            "path": str(self.index_path),
            "tensor_count": len(self._weight_map),
            "shards": list(self._shard_names),
            "index_metadata": dict(self._index_meta),
            "header_metadata": {},
            "config_path": str(self.config_path) if cfg is not None else None,
            "config": dict(cfg) if cfg is not None else None,
            "architecture": arch,
        }

    def list_tensors(self) -> list[TensorInfo]:
        self._open_all()
        return [self._shards[s].tensor_info(t) for t, s in self._weight_map.items()]

    def read_tensor_view(self, name: str) -> memoryview:
        self._require_open()
        try:
            shard = self._weight_map[name]
        except KeyError:
            raise KeyError(f"Tensor not found: {name}") from None
        return self._shard(shard).read_tensor_view(name)

    def read_tensor_array(self, name: str):
        self._require_open()
        try:
            shard = self._weight_map[name]
        except KeyError:
            raise KeyError(f"Tensor not found: {name}") from None
        return self._shard(shard).read_tensor_array(name)

    def verify_zero_copy(self) -> dict[str, int]:
        self._open_all()
        total = {"tensors": 0, "bytes_served": 0, "bytes_copied": 0}
        for s in self._shards.values():
            for k, v in s.verify_zero_copy().items():
                total[k] += v
        return total

    def __len__(self) -> int:
        return len(self._weight_map)

    def __contains__(self, name: object) -> bool:
        return name in self._weight_map

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first: BufferError | None = None
        shards, self._shards = list(self._shards.values()), {}
        for s in shards:  # attempt every shard even if one still has live views
            try:
                s.close()
            except BufferError as exc:
                first = first or exc
        if first is not None:
            raise first

    def __enter__(self) -> "ShardedTensorSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# --------------------------------------------------------------------------- factory
def open_tensor_source(path: str | os.PathLike[str]) -> TensorSource:
    """Open any supported model path as a ``TensorSource``; raises ``AtlasError`` on failure."""
    target = resolve_source(path)
    try:
        if target.kind is SourceKind.GGUF:
            return GgufTensorSource(target.path)
        if target.kind is SourceKind.SAFETENSORS_SINGLE:
            return SafetensorsTensorSource(target.path)
        return ShardedTensorSource(target.path)
    except AtlasError:
        raise
    except (struct.error, ValueError, IndexError, KeyError, UnicodeError, OSError, OverflowError) as exc:
        raise _bad(f"{target.path.name}: unreadable {target.kind.value} ({type(exc).__name__}: {exc})") from exc


def inspect_source(src: TensorSource) -> dict[str, Any]:
    """Format-agnostic inspection: uses ONLY the ``TensorSource`` ABC.

    The same function is applied to GGUF, single and sharded safetensors; because each
    tensor is hashed from its raw bytes, equal weights give equal reports.
    """
    tensors: dict[str, dict[str, Any]] = {}
    dtypes: dict[str, int] = {}
    total = 0
    for t in src.list_tensors():
        view = src.read_tensor_view(t.name)
        try:
            digest = hashlib.sha256(view).hexdigest()
        finally:
            view.release()
        tensors[t.name] = {"shape": list(t.shape), "dtype": t.dtype, "nbytes": t.nbytes, "sha256": digest}
        dtypes[t.dtype] = dtypes.get(t.dtype, 0) + 1
        total += t.nbytes
    ordered = dict(sorted(tensors.items()))
    fingerprint = hashlib.sha256(json.dumps(ordered, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "format": src.format_name(),
        "tensor_count": len(ordered),
        "total_bytes": total,
        "dtypes": dict(sorted(dtypes.items())),
        "tensors": ordered,
        "fingerprint": fingerprint,
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    fx = _ROOT / "fixtures" / "golden_llama_tiny"
    targets = [Path(a) for a in args] or [fx / "model_f32.gguf", fx / "single_safetensors", fx / "sharded_safetensors"]
    reports = []
    print(f"{'kind':<20} {'class':<24} {'format':<12} {'tensors':>7} {'bytes':>9}  fingerprint")
    for t in targets:
        kind = detect_source_kind(t)
        with open_tensor_source(t) as src:
            rep = inspect_source(src)
            cls = type(src).__name__
        reports.append(rep)
        print(f"{kind.value:<20} {cls:<24} {rep['format']:<12} {rep['tensor_count']:>7} "
              f"{rep['total_bytes']:>9}  {rep['fingerprint'][:16]}")
    if not args:
        assert [detect_source_kind(t) for t in targets] == list(SourceKind), "wrong kinds"
        assert all(r["tensor_count"] == 21 for r in reports), "expected 21 tensors on every fixture"
    assert len({r["fingerprint"] for r in reports}) == 1, "fixtures disagree on tensor content"
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

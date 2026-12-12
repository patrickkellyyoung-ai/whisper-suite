"""ATLAS-064: ``SafetensorsTensorSource`` -- single-file safetensors as a ``TensorSource``.

Opens one ``.safetensors`` file read-only through the OS memory map and serves every
tensor as a ``memoryview`` slice *of that map*.  Nothing is copied: a view's address
is the mapping base plus the tensor's file offset, and ``verify_zero_copy()`` proves
that by comparing real addresses rather than asserting it.

Backend note (honest status): the ticket describes views from ``atlas_core``'s Rust
safetensors reader.  That reader (ATLAS-061 / 063) is not built yet, so this source
maps the file itself, exactly as ``GgufTensorSource`` does.  The public surface is the
``TensorSource`` ABC, so swapping the byte provider later changes nothing for callers.

A sibling ``config.json`` (next to the weights) is loaded when present and exposed
through ``metadata()``; its absence is not an error, a malformed one is.

File layout validated on open (any violation -> ``InvalidModelError``):
    u64 little-endian N, N bytes of JSON header, then raw tensor bytes.
    * header length sane (<= 100 MiB) and inside the file, header is a JSON object
    * every tensor: known dtype, non-negative integer shape, ``data_offsets`` [s, e]
      with ``e - s == numel * dtype width``
    * tensors tile the data section exactly: no overlap, no gap, no trailing bytes

Usage:
    with SafetensorsTensorSource(".../single_safetensors") as src:
        for t in src.list_tensors():
            mv = src.read_tensor_view(t.name)     # zero-copy, read-only
            arr = src.read_tensor_array(t.name)   # zero-copy numpy view
        mv.release(); del arr                     # release views before close()

``close()`` raises ``BufferError`` if the caller still holds views: an mmap cannot be
unmapped under live views, and on Windows a lingering map keeps the file locked, so
failing loudly beats leaking silently.
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402

from atlas.errors import InvalidModelError, UnsupportedDtypeError  # noqa: E402
from atlas.interfaces import TensorInfo, TensorSource  # noqa: E402

PASS_TOKEN = "SAFETENSORS_SOURCE_PASS"
WEIGHTS_FILENAME = "model.safetensors"
INDEX_FILENAME = "model.safetensors.index.json"
CONFIG_FILENAME = "config.json"
MAX_HEADER_BYTES = 100 * 1024 * 1024  # same ceiling the reference implementation uses

# safetensors dtype -> (width in bytes, numpy dtype for a zero-copy typed view).
# BF16 has no NumPy type; it is exposed as raw little-endian uint16 bit patterns.
_DTYPES: dict[str, tuple[int, np.dtype]] = {
    "F64": (8, np.dtype("<f8")),
    "F32": (4, np.dtype("<f4")),
    "F16": (2, np.dtype("<f2")),
    "BF16": (2, np.dtype("<u2")),
    "I64": (8, np.dtype("<i8")),
    "I32": (4, np.dtype("<i4")),
    "I16": (2, np.dtype("<i2")),
    "I8": (1, np.dtype("<i1")),
    "U64": (8, np.dtype("<u8")),
    "U32": (4, np.dtype("<u4")),
    "U16": (2, np.dtype("<u2")),
    "U8": (1, np.dtype("<u1")),
    "BOOL": (1, np.dtype("?")),
}


def _bad(msg: str) -> InvalidModelError:
    return InvalidModelError(cause=msg)


class SafetensorsTensorSource(TensorSource):
    """Read-only, zero-copy tensor source over one ``.safetensors`` file."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._fh = None
        self._mmap = None
        self._view = None
        self._closed = False
        self._exported = 0  # views handed out via read_tensor_view (informational)

        p = Path(path)
        if p.is_dir():
            weights = p / WEIGHTS_FILENAME
            if not weights.is_file():
                hint = (" (directory is a sharded checkpoint; use ShardedSafetensorsSource)"
                        if (p / INDEX_FILENAME).is_file() else "")
                raise _bad(f"no {WEIGHTS_FILENAME} in {p}{hint}")
            p = weights
        if not p.is_file():
            raise _bad(f"safetensors file not found: {p}")
        self.path = p
        self.config_path = p.parent / CONFIG_FILENAME

        try:
            self._fh = open(p, "rb")
            try:
                self._mmap = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            except ValueError as exc:  # zero-length file cannot be mapped
                raise _bad(f"{p.name}: cannot map file ({exc})") from exc
            self._view = memoryview(self._mmap)
            self._header_metadata: dict[str, Any] = {}
            self._tensors: dict[str, tuple[TensorInfo, str, tuple[int, ...]]] = {}
            self._data_start = 0
            self._parse()
            self._config = self._load_config()
        except BaseException:
            self._force_cleanup()
            raise

    # ------------------------------------------------------------------ parsing
    def _parse(self) -> None:
        size = len(self._mmap)
        name = self.path.name
        if size < 8:
            raise _bad(f"{name}: {size} bytes is shorter than the 8-byte header length")
        (header_len,) = struct.unpack_from("<Q", self._mmap, 0)
        if header_len > MAX_HEADER_BYTES:
            raise _bad(f"{name}: header length {header_len} exceeds the {MAX_HEADER_BYTES} byte limit")
        data_start = 8 + header_len
        if data_start > size:
            raise _bad(f"{name}: header length {header_len} runs past end of file ({size} bytes)")
        try:
            header = json.loads(bytes(self._mmap[8:data_start]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _bad(f"{name}: malformed JSON header: {exc}") from exc
        if not isinstance(header, dict):
            raise _bad(f"{name}: header is not a JSON object")

        meta = header.pop("__metadata__", None)
        if meta is not None and not isinstance(meta, dict):
            raise _bad(f"{name}: __metadata__ is not an object")
        self._header_metadata = dict(meta or {})
        self._data_start = data_start
        data_len = size - data_start

        spans: list[tuple[int, int, str]] = []
        for tname, entry in header.items():
            if not isinstance(entry, dict):
                raise _bad(f"{name}: tensor {tname!r} entry is not an object")
            dtype = entry.get("dtype")
            if dtype not in _DTYPES:
                raise UnsupportedDtypeError(cause=f"{name}: tensor {tname!r} has dtype {dtype!r}")
            shape = entry.get("shape")
            if (not isinstance(shape, list)
                    or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape)):
                raise _bad(f"{name}: tensor {tname!r} has invalid shape {shape!r}")
            offs = entry.get("data_offsets")
            if (not isinstance(offs, list) or len(offs) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in offs)):
                raise _bad(f"{name}: tensor {tname!r} has invalid data_offsets {offs!r}")
            start, end = offs
            numel = 1
            for d in shape:
                numel *= d
            want = numel * _DTYPES[dtype][0]
            if end < start or end - start != want:
                raise _bad(f"{name}: tensor {tname!r} spans {end - start} bytes but "
                           f"{dtype}{shape} needs {want}")
            if end > data_len:
                raise _bad(f"{name}: tensor {tname!r} ends at {end}, past the {data_len} byte data section")
            spans.append((start, end, tname))
            self._tensors[tname] = (
                TensorInfo(name=tname, shape=tuple(shape), dtype=dtype, offset=data_start + start,
                           nbytes=end - start, shard_path=str(self.path)),
                dtype, tuple(shape))

        cursor = 0
        for start, end, tname in sorted(spans):
            if start < cursor:
                raise _bad(f"{name}: tensor {tname!r} overlaps the previous tensor (starts {start} < {cursor})")
            if start > cursor:
                raise _bad(f"{name}: {start - cursor} unreferenced bytes before tensor {tname!r}")
            cursor = end
        if cursor != data_len:
            raise _bad(f"{name}: {data_len - cursor} trailing bytes after the last tensor")

    def _load_config(self) -> dict[str, Any] | None:
        if not self.config_path.is_file():
            return None
        try:
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _bad(f"{self.config_path.name}: malformed JSON: {exc}") from exc
        if not isinstance(cfg, dict):
            raise _bad(f"{self.config_path.name}: top level is not a JSON object")
        return cfg

    # --------------------------------------------------------- TensorSource API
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
            "path": str(self.path),
            "tensor_count": len(self._tensors),
            "header_metadata": dict(self._header_metadata),
            "config_path": str(self.config_path) if cfg is not None else None,
            "config": dict(cfg) if cfg is not None else None,
            "architecture": arch,
        }

    def list_tensors(self) -> list[TensorInfo]:
        self._require_open()
        return [entry[0] for entry in self._tensors.values()]

    def read_tensor_view(self, name: str) -> memoryview:
        """Read-only zero-copy ``memoryview`` of the tensor's raw bytes."""
        self._require_open()
        try:
            info = self._tensors[name][0]
        except KeyError:
            raise KeyError(f"Tensor not found: {name}") from None
        self._exported += 1
        return self._view[info.offset: info.offset + info.nbytes]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._release_all()

    def __enter__(self) -> "SafetensorsTensorSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------ extras
    def read_tensor_array(self, name: str) -> np.ndarray:
        """Zero-copy, read-only NumPy view shaped and typed like the tensor.

        BF16 has no NumPy dtype; it is returned as ``uint16`` bit patterns.
        """
        mv = self.read_tensor_view(name)
        _, dtype, shape = self._tensors[name]
        arr = np.frombuffer(mv, dtype=_DTYPES[dtype][1])
        return arr.reshape(shape)

    def tensor_info(self, name: str) -> TensorInfo:
        self._require_open()
        try:
            return self._tensors[name][0]
        except KeyError:
            raise KeyError(f"Tensor not found: {name}") from None

    def __len__(self) -> int:
        return len(self._tensors)

    def __contains__(self, name: object) -> bool:
        return name in self._tensors

    @property
    def closed(self) -> bool:
        return self._closed

    def verify_zero_copy(self) -> dict[str, int]:
        """Measure copying by address: a served view must start at base + file offset.

        Returns ``{"tensors", "bytes_served", "bytes_copied"}``.  ``bytes_copied`` sums
        the sizes of tensors whose served view does NOT live inside the mapping.
        """
        self._require_open()
        base_arr = np.frombuffer(self._mmap, dtype=np.uint8)
        base = base_arr.ctypes.data
        served = copied = 0
        try:
            for info, _, _ in self._tensors.values():
                if info.nbytes == 0:
                    continue
                mv = self.read_tensor_view(info.name)
                probe = np.frombuffer(mv, dtype=np.uint8)
                addr = probe.ctypes.data
                del probe
                mv.release()
                served += info.nbytes
                if addr != base + info.offset:
                    copied += info.nbytes
        finally:
            del base_arr
        return {"tensors": len(self._tensors), "bytes_served": served, "bytes_copied": copied}

    # ---------------------------------------------------------------- internals
    def _require_open(self) -> None:
        if self._closed:
            raise ValueError("SafetensorsTensorSource is closed")

    def _force_cleanup(self) -> None:
        """Constructor failure path: drop everything, never mask the real error."""
        self._closed = True
        try:
            self._release_all()
        except BufferError:
            pass

    def _release_all(self) -> None:
        fh, mm, view = self._fh, self._mmap, self._view
        self._fh = self._mmap = self._view = None
        err: BufferError | None = None
        if view is not None:
            try:
                view.release()
            except BufferError as exc:
                err = exc
        if mm is not None:
            try:
                mm.close()
            except BufferError as exc:
                err = err or exc
        if fh is not None:
            fh.close()
        if err is not None:
            raise BufferError(
                "cannot unmap safetensors file: tensor views are still alive; "
                "release every memoryview / array from read_tensor_view() first") from err


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    target = Path(args[0]) if args else _ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors"
    with SafetensorsTensorSource(target) as src:
        assert src.format_name() == "safetensors"
        tensors = src.list_tensors()
        report = src.verify_zero_copy()
        meta = src.metadata()
        ok_views = 0
        for t in tensors:
            mv = src.read_tensor_view(t.name)
            if isinstance(mv, memoryview) and mv.readonly and len(mv) == t.nbytes:
                ok_views += 1
            mv.release()
        print(f"file         : {src.path}")
        print(f"architecture : {meta['architecture']}")
        print(f"tensors      : {len(tensors)} ({ok_views} readonly views OK)")
        print(f"bytes served : {report['bytes_served']}")
        print(f"bytes copied : {report['bytes_copied']}")
        if not args:
            assert len(tensors) == 21, f"expected 21 tensors, got {len(tensors)}"
        assert ok_views == len(tensors)
        assert report["bytes_copied"] == 0, report
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

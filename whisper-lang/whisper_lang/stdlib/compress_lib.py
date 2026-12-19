"""Result-wrapped gzip/zlib/lzma buffers and atomic file transformations.

Files are buffered in memory. Decompression has a configurable output limit;
it is not a streaming file API or a general resource sandbox.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import gzip
import io
import lzma
import os
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib.fs import Err, Ok

T = TypeVar("T")


@dataclass(frozen=True)
class CompressionError:
    code: str
    message: str


Result = Ok[T] | Err[CompressionError]
DEFAULT_LIMIT = 64 * 1024 * 1024


def _arguments(data: bytes, algorithm: str):
    if not isinstance(data, bytes):
        raise TypeError("compression input must be bytes")
    if algorithm not in ("gzip", "zlib", "lzma"):
        raise ValueError("algorithm must be gzip, zlib or lzma")


def _level(level: int):
    if type(level) is not int or not 0 <= level <= 9:
        raise ValueError("compression level must be an integer from 0 through 9")


def compress(data: bytes, algorithm: str = "gzip", *, level: int = 6) -> Result[bytes]:
    try:
        _arguments(data, algorithm)
        _level(level)
        if algorithm == "gzip":
            output = gzip.compress(data, compresslevel=level, mtime=0)
        elif algorithm == "zlib":
            output = zlib.compress(data, level=level)
        else:
            output = lzma.compress(data, preset=level)
        return Ok(output)
    except (TypeError, ValueError, zlib.error, lzma.LZMAError) as exc:
        return Err(CompressionError("compression", str(exc)))


def decompress(data: bytes, algorithm: str = "gzip", *, max_output: int = DEFAULT_LIMIT) -> Result[bytes]:
    try:
        _arguments(data, algorithm)
        if type(max_output) is not int or not 0 <= max_output < sys.maxsize:
            raise ValueError("max_output must be a nonnegative integer below sys.maxsize")
        if algorithm == "gzip":
            if not data:
                raise ValueError("empty input is not a gzip stream")
            with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
                output = stream.read(max_output + 1)
        else:
            if algorithm == "zlib":
                decoder = zlib.decompressobj()
                output = decoder.decompress(data, max_output + 1)
            else:
                decoder = lzma.LZMADecompressor(memlimit=128 * 1024 * 1024)
                output = decoder.decompress(data, max_length=max_output + 1)
            if len(output) <= max_output:
                if not decoder.eof:
                    raise ValueError("truncated compressed stream")
                if decoder.unused_data:
                    raise ValueError("unexpected data after compressed stream")
        if len(output) > max_output:
            return Err(CompressionError("output_limit", f"decompressed output exceeds {max_output} bytes"))
        return Ok(output)
    except (TypeError, ValueError, OverflowError, OSError, EOFError, zlib.error, lzma.LZMAError) as exc:
        return Err(CompressionError("decompression", str(exc)))


def _transform_file(source: str | Path, destination: str | Path, algorithm: str, *, decode: bool,
                    level: int = 6, max_output: int = DEFAULT_LIMIT) -> Result[int]:
    temporary = None
    try:
        src, dst = Path(source), Path(destination)
        if src.resolve() == dst.resolve():
            return Err(CompressionError("path", "source and destination must differ"))
        data = src.read_bytes()
        result = decompress(data, algorithm, max_output=max_output) if decode else compress(data, algorithm, level=level)
        if isinstance(result, Err):
            return result
        with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=".wh-compress-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(result.value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, dst)
        return Ok(len(result.value))
    except (TypeError, ValueError, OSError) as exc:
        return Err(CompressionError("io", str(exc)))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def compress_file(source: str | Path, destination: str | Path, algorithm: str = "gzip",
                  *, level: int = 6) -> Result[int]:
    """Atomically replace destination only after successful compression."""
    return _transform_file(source, destination, algorithm, decode=False, level=level)


def decompress_file(source: str | Path, destination: str | Path, algorithm: str = "gzip",
                    *, max_output: int = DEFAULT_LIMIT) -> Result[int]:
    """Atomically replace destination only after complete bounded decompression."""
    return _transform_file(source, destination, algorithm, decode=True, max_output=max_output)


EXPORTS = {"compress": compress, "decompress": decompress, "compress_file": compress_file,
           "decompress_file": decompress_file, "CompressionError": CompressionError}


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "v02" /
                              "test_whisp_327_compress.py"), "-q", "-s"])
    if result == 0:
        print("WHISP-327 PASS: real gzip/zlib/lzma interoperability, file round trips and explicit errors")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())

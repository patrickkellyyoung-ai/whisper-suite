"""Lossless block-stream codec for raw FP16/BF16 values.

Each independently compressed block separates exponent/sign and mantissa
planes, XOR-delta encodes adjacent exponent/sign codes, bit-packs mantissas,
then applies zlib. The transform preserves every original bit, including NaN
payloads and signed zero. A CUDA/NVRTC helper computes real exponent
histograms for codec diagnostics; compression itself remains portable CPU I/O.
"""
from __future__ import annotations

import io
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable, Iterator

import numpy as np

MAGIC = b"WSC1"
VERSION = 1
_HEADER = struct.Struct("<4sBBI")
_BLOCK = struct.Struct("<II")
_FOOTER = struct.Struct("<Q")
MAX_BLOCK_ELEMENTS = 1_048_576


class CodecError(ValueError):
    """Invalid dtype, malformed stream, or failed codec operation."""


@dataclass(frozen=True)
class DTypeSpec:
    code: int
    name: str
    mantissa_bits: int
    exponent_bits: int


_DTYPES = {
    "fp16": DTypeSpec(1, "fp16", 10, 5),
    "float16": DTypeSpec(1, "fp16", 10, 5),
    "f16": DTypeSpec(1, "fp16", 10, 5),
    "bf16": DTypeSpec(2, "bf16", 7, 8),
    "bfloat16": DTypeSpec(2, "bf16", 7, 8),
}
_BY_CODE = {spec.code: spec for spec in _DTYPES.values()}


@dataclass(frozen=True)
class CodecStats:
    dtype: str
    elements: int
    raw_bytes: int
    encoded_bytes: int
    blocks: int

    @property
    def ratio(self) -> float:
        return self.encoded_bytes / self.raw_bytes if self.raw_bytes else 0.0


def _dtype_spec(dtype: str) -> DTypeSpec:
    try:
        return _DTYPES[str(dtype).lower()]
    except KeyError as exc:
        raise CodecError(f"unsupported dtype {dtype!r}; expected fp16 or bf16") from exc


def _write_all(destination: BinaryIO, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = destination.write(view)
        if written is None or written <= 0:
            raise CodecError("destination stream stopped accepting bytes")
        view = view[written:]


def _append_varint(out: bytearray, value: int) -> None:
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    value = shift = 0
    while offset < len(data) and shift <= 14:
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
        shift += 7
    raise CodecError("truncated or oversized exponent delta")


def _pack_bits(values: list[int], bits: int) -> bytes:
    packed = bytearray((len(values) * bits + 7) // 8)
    offset = 0
    for value in values:
        for bit in range(bits):
            if value & (1 << bit):
                packed[offset >> 3] |= 1 << (offset & 7)
            offset += 1
    return bytes(packed)


def _unpack_bits(data: bytes, count: int, bits: int) -> list[int]:
    expected = (count * bits + 7) // 8
    if len(data) != expected:
        raise CodecError(f"mantissa plane has {len(data)} bytes; expected {expected}")
    values: list[int] = []
    offset = 0
    for _ in range(count):
        value = 0
        for bit in range(bits):
            value |= ((data[offset >> 3] >> (offset & 7)) & 1) << bit
            offset += 1
        values.append(value)
    if offset & 7 and data and data[-1] >> (offset & 7):
        raise CodecError("non-zero padding bits in mantissa plane")
    return values


def _transform(raw: bytes, spec: DTypeSpec) -> bytes:
    if len(raw) % 2:
        raise CodecError("raw FP16/BF16 input must contain complete 16-bit values")
    words = np.frombuffer(raw, dtype="<u2")
    mantissa_mask = (1 << spec.mantissa_bits) - 1
    high_plane = bytearray()
    mantissas: list[int] = []
    previous = 0
    for word in words:
        value = int(word)
        high = value >> spec.mantissa_bits
        _append_varint(high_plane, high ^ previous)
        previous = high
        mantissas.append(value & mantissa_mask)
    return bytes(high_plane) + _pack_bits(mantissas, spec.mantissa_bits)


def _inverse_transform(data: bytes, count: int, spec: DTypeSpec) -> bytes:
    highs: list[int] = []
    offset = 0
    previous = 0
    high_mask = (1 << (1 + spec.exponent_bits)) - 1
    for _ in range(count):
        delta, offset = _read_varint(data, offset)
        high = delta ^ previous
        if high > high_mask:
            raise CodecError("exponent/sign code exceeds dtype width")
        highs.append(high)
        previous = high
    mantissas = _unpack_bits(data[offset:], count, spec.mantissa_bits)
    words = [(high << spec.mantissa_bits) | low for high, low in zip(highs, mantissas)]
    return np.asarray(words, dtype="<u2").tobytes()


def compress_stream(
    chunks: Iterable[bytes | bytearray | memoryview],
    destination: BinaryIO,
    *,
    dtype: str = "bf16",
    block_elements: int = 65_536,
    level: int = 6,
) -> CodecStats:
    """Compress arbitrary byte chunks to a seek-free WSC1 stream.

    Input chunks may split values at any byte boundary. Only one bounded block
    is retained at a time; the container footer records the total element count.
    """
    spec = _dtype_spec(dtype)
    if type(block_elements) is not int or not 1 <= block_elements <= MAX_BLOCK_ELEMENTS:
        raise CodecError(f"block_elements must be from 1 through {MAX_BLOCK_ELEMENTS}")
    if type(level) is not int or not -1 <= level <= 9:
        raise CodecError("zlib level must be an integer from -1 through 9")
    _write_all(destination, _HEADER.pack(MAGIC, VERSION, spec.code, block_elements))
    encoded_bytes = _HEADER.size
    block = bytearray()
    block_bytes = block_elements * 2
    total = blocks = 0

    def emit(raw: bytes) -> None:
        nonlocal total, blocks, encoded_bytes
        count = len(raw) // 2
        payload = zlib.compress(_transform(raw, spec), level)
        _write_all(destination, _BLOCK.pack(count, len(payload)))
        _write_all(destination, payload)
        encoded_bytes += _BLOCK.size + len(payload)
        total += count
        blocks += 1

    for chunk in chunks:
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise CodecError(f"stream chunks must be bytes-like, got {type(chunk).__name__}")
        view = memoryview(chunk).cast("B")
        cursor = 0
        while cursor < len(view):
            capacity = block_bytes - len(block)
            take = min(capacity, len(view) - cursor)
            block.extend(view[cursor:cursor + take])
            cursor += take
            if len(block) == block_bytes:
                emit(bytes(block))
                block.clear()
    if len(block) % 2:
        raise CodecError("stream ended with a partial 16-bit value")
    if block:
        emit(bytes(block))
    _write_all(destination, _BLOCK.pack(0, 0))
    _write_all(destination, _FOOTER.pack(total))
    encoded_bytes += _BLOCK.size + _FOOTER.size
    return CodecStats(spec.name, total, total * 2, encoded_bytes, blocks)


def _read_exact(source: BinaryIO, length: int, what: str) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        part = source.read(length - len(chunks))
        if not part:
            raise CodecError(f"truncated stream while reading {what}")
        chunks.extend(part)
    return bytes(chunks)


def iter_decompress_stream(source: BinaryIO) -> tuple[str, Iterator[bytes]]:
    """Read a stream header and return its dtype and a bounded block iterator."""
    raw_header = _read_exact(source, _HEADER.size, "header")
    magic, version, dtype_code, block_elements = _HEADER.unpack(raw_header)
    if magic != MAGIC or version != VERSION:
        raise CodecError(f"unsupported codec header: magic={magic!r}, version={version}")
    spec = _BY_CODE.get(dtype_code)
    if spec is None:
        raise CodecError(f"unknown dtype code {dtype_code}")
    if not 1 <= block_elements <= MAX_BLOCK_ELEMENTS:
        raise CodecError(f"invalid block size {block_elements}")

    def blocks() -> Iterator[bytes]:
        total = 0
        while True:
            count, payload_size = _BLOCK.unpack(_read_exact(source, _BLOCK.size, "block header"))
            if count == 0:
                if payload_size != 0:
                    raise CodecError("terminator block has a payload")
                (declared_total,) = _FOOTER.unpack(_read_exact(source, _FOOTER.size, "footer"))
                if declared_total != total:
                    raise CodecError(f"footer count {declared_total} does not match decoded count {total}")
                if source.read(1):
                    raise CodecError("trailing bytes after stream footer")
                return
            if count > block_elements:
                raise CodecError(f"block has {count} elements; maximum is {block_elements}")
            max_payload = count * 4 + 64
            if payload_size == 0 or payload_size > max_payload:
                raise CodecError(f"invalid compressed block size {payload_size}")
            payload = _read_exact(source, payload_size, "compressed block")
            try:
                transformed = zlib.decompress(payload)
            except zlib.error as exc:
                raise CodecError(f"invalid compressed block: {exc}") from exc
            raw_block = _inverse_transform(transformed, count, spec)
            total += count
            yield raw_block

    return spec.name, blocks()


def decompress_stream(source: BinaryIO, destination: BinaryIO) -> CodecStats:
    dtype, blocks = iter_decompress_stream(source)
    raw_size = encoded_size = count = block_count = 0
    for raw in blocks:
        _write_all(destination, raw)
        raw_size += len(raw)
        count += len(raw) // 2
        block_count += 1
    if hasattr(source, "tell"):
        try:
            encoded_size = source.tell()
        except (OSError, AttributeError):
            encoded_size = 0
    return CodecStats(dtype, count, raw_size, encoded_size, block_count)


def compress_bytes(data: bytes, *, dtype: str = "bf16", block_elements: int = 65_536) -> bytes:
    output = io.BytesIO()
    compress_stream((data,), output, dtype=dtype, block_elements=block_elements)
    return output.getvalue()


def decompress_bytes(encoded: bytes) -> tuple[str, bytes]:
    source, output = io.BytesIO(encoded), io.BytesIO()
    dtype, _ = iter_decompress_stream(source)
    source.seek(0)
    stats = decompress_stream(source, output)
    if stats.dtype != dtype:
        raise CodecError("internal dtype mismatch")
    return dtype, output.getvalue()


def exponent_histogram(raw: bytes, dtype: str) -> np.ndarray:
    """Count exponent values from raw 16-bit words without changing their bits."""
    spec = _dtype_spec(dtype)
    if len(raw) % 2:
        raise CodecError("raw FP16/BF16 input must contain complete 16-bit values")
    words = np.frombuffer(raw, dtype="<u2").astype(np.uint16)
    exponents = words >> spec.mantissa_bits & ((1 << spec.exponent_bits) - 1)
    return np.bincount(exponents, minlength=1 << spec.exponent_bits).astype(np.uint64)


_CUDA_HISTOGRAM = r"""
extern "C" __global__ void exponent_histogram(
    const unsigned short* values, unsigned int* bins,
    int count, int mantissa_bits, int exponent_mask) {
    int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {
        unsigned int exponent = ((unsigned int)values[index] >> mantissa_bits) & exponent_mask;
        atomicAdd(&bins[exponent], 1u);
    }
}
"""


def cuda_exponent_histogram(raw: bytes, dtype: str, *, device: int = 0) -> np.ndarray:
    """Count exponents with a real NVRTC-compiled CUDA kernel via atlas's driver."""
    spec = _dtype_spec(dtype)
    if len(raw) % 2:
        raise CodecError("raw FP16/BF16 input must contain complete 16-bit values")
    try:
        import torch
        from atlas.silicon.nvrtc_driver import get_driver

        if not torch.cuda.is_available():
            raise CodecError("CUDA is unavailable")
        values_host = np.frombuffer(raw, dtype="<u2").copy()
        device_name = f"cuda:{int(device)}"
        values = torch.as_tensor(values_host, dtype=torch.uint16, device=device_name)
        bins = torch.zeros(1 << spec.exponent_bits, dtype=torch.int32, device=device_name)
        if values.numel():
            driver = get_driver()
            function = driver.get_function(_CUDA_HISTOGRAM, "exponent_histogram", device_idx=int(device))
            driver.launch(
                function,
                ((values.numel() + 255) // 256, 1, 1),
                (256, 1, 1),
                [values, bins, values.numel(), spec.mantissa_bits, (1 << spec.exponent_bits) - 1],
            )
            torch.cuda.synchronize(device)
        return bins.cpu().numpy().astype(np.uint64)
    except CodecError:
        raise
    except Exception as exc:
        raise CodecError(f"CUDA exponent histogram failed: {type(exc).__name__}: {exc}") from exc


def main() -> int:
    import pytest

    test_file = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_103_bf16_codec.py"
    result = pytest.main([str(test_file), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_103_BF16_CODEC_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())

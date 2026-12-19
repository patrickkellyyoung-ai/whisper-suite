"""Lossless whole-file Safetensors compression with the BF16 bit-plane codec.

The envelope preserves every original byte, including metadata and non-BF16
tensors. Those bytes are opaque 16-bit words, never floating-point casts.
Optional CUDA diagnostics profile actual BF16 tensor words via NVRTC.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.pop(0)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import os
import struct
import tempfile

from atlas.errors import AtlasError
from atlas.silicon.bf16_codec import compress_stream, iter_decompress_stream
from atlas.sources.safetensors_source import SafetensorsTensorSource

ENVELOPE = struct.Struct("<4sIQ32s")
MAX_OUTPUT_BYTES = 64 * 1024**3


def _destination(source: Path, destination: Path, force: bool) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError("input and output paths must differ")
    if destination.exists() and not force:
        raise FileExistsError(f"output exists (use --force to replace): {destination}")


def _publish(staged: Path, destination: Path, force: bool) -> None:
    if force:
        os.replace(staged, destination)
    else:
        os.link(staged, destination)
        staged.unlink()


def compress_safetensors(source: Path, destination: Path, *, force: bool = False,
                         cuda_profile: bool = False, device: int = 0) -> dict:
    source, destination = Path(source), Path(destination)
    _destination(source, destination, force)
    profile = None
    with SafetensorsTensorSource(source) as tensors:
        bf16 = next((info for info in tensors.list_tensors() if info.dtype == "BF16" and info.nbytes), None)
        if bf16 is None:
            raise ValueError("input must contain at least one nonempty BF16 tensor")
        if cuda_profile:
            from atlas.silicon.bf16_codec import cuda_exponent_histogram, exponent_histogram
            view = tensors.read_tensor_view(bf16.name)
            try:
                raw = bytes(view[:min(bf16.nbytes, 131072)])
            finally:
                view.release()
            cpu = exponent_histogram(raw, "bf16")
            gpu = cuda_exponent_histogram(raw, "bf16", device=device)
            if not (cpu == gpu).all():
                raise ValueError("NVRTC BF16 histogram differs from CPU bit oracle")
            profile = {"device": device, "tensor": bf16.name, "sample_elements": len(raw) // 2,
                       "exponent_counts": gpu.tolist()}
        with source.open("rb") as input_file:
            before = os.fstat(input_file.fileno())
            digest, consumed = hashlib.sha256(), 0

            def chunks():
                nonlocal consumed
                while True:
                    chunk = input_file.read(1024 * 1024)
                    if not chunk:
                        break
                    consumed += len(chunk)
                    if consumed > before.st_size:
                        raise ValueError("source grew during compression")
                    digest.update(chunk)
                    yield chunk
                if consumed % 2:
                    yield b"\0"

            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".atlas-compress-",
                                             suffix=".tmp", delete=False) as output:
                staged = Path(output.name)
                try:
                    output.write(b"\0" * ENVELOPE.size)
                    stats = compress_stream(chunks(), output, dtype="bf16")
                    after = os.fstat(input_file.fileno())
                    if consumed != before.st_size or (before.st_size, before.st_mtime_ns) != (
                            after.st_size, after.st_mtime_ns):
                        raise ValueError("source changed during compression")
                    output.seek(0)
                    output.write(ENVELOPE.pack(b"WASF", 1, consumed, digest.digest()))
                    output.flush()
                    os.fsync(output.fileno())
                except BaseException:
                    output.close()
                    staged.unlink()
                    raise
    try:
        _publish(staged, destination, force)
    finally:
        if staged.exists():
            staged.unlink()
    return {"format": "WASF/v1", "source_bytes": consumed,
            "encoded_bytes": ENVELOPE.size + stats.encoded_bytes,
            "sha256": digest.hexdigest(), "cuda_profile": profile,
            "output": str(destination)}


def decompress_safetensors(source: Path, destination: Path, *, force: bool = False,
                           max_output_bytes: int = MAX_OUTPUT_BYTES) -> dict:
    source, destination = Path(source), Path(destination)
    _destination(source, destination, force)
    if type(max_output_bytes) is not int or max_output_bytes < 1:
        raise ValueError("max_output_bytes must be a positive integer")
    with source.open("rb") as input_file:
        header = input_file.read(ENVELOPE.size)
        if len(header) != ENVELOPE.size:
            raise ValueError("truncated WASF envelope")
        magic, version, length, expected_digest = ENVELOPE.unpack(header)
        if magic != b"WASF" or version != 1 or not 8 <= length <= max_output_bytes:
            raise ValueError("invalid WASF envelope or decoded-size limit exceeded")
        dtype, blocks = iter_decompress_stream(input_file)
        if dtype != "bf16":
            raise ValueError("WASF requires the BF16 bit-plane codec")
        digest, written, padding = hashlib.sha256(), 0, 0
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".atlas-decompress-",
                                         suffix=".tmp", delete=False) as output:
            staged = Path(output.name)
            try:
                for block in blocks:
                    take = min(len(block), length - written)
                    payload, tail = block[:take], block[take:]
                    padding += len(tail)
                    if padding > length % 2 or tail != b"\0" * len(tail):
                        raise ValueError("decoded stream exceeds original length or has invalid padding")
                    output.write(payload)
                    digest.update(payload)
                    written += take
                if written != length or padding != length % 2 or digest.digest() != expected_digest:
                    raise ValueError("decoded length or SHA-256 integrity check failed")
                output.flush()
                os.fsync(output.fileno())
            except BaseException:
                output.close()
                staged.unlink()
                raise
    try:
        with SafetensorsTensorSource(staged) as tensors:
            if not any(info.dtype == "BF16" and info.nbytes for info in tensors.list_tensors()):
                raise ValueError("decoded file must contain a nonempty BF16 tensor")
        _publish(staged, destination, force)
    finally:
        if staged.exists():
            staged.unlink()
    return {"format": "safetensors", "decoded_bytes": written, "sha256": digest.hexdigest(),
            "output": str(destination)}


def main(argv=None) -> int:
    if argv is None and len(sys.argv) == 1:
        import pytest
        code = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "silicon" /
                               "test_silicon_125_cli_compress.py"), "-q"])
        if code == 0:
            print("SILICON-125 PASS")
        return int(code)
    parser = argparse.ArgumentParser(prog="atlas compress", description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decompress", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cuda-profile", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--max-output-bytes", type=int, default=MAX_OUTPUT_BYTES,
                        help="maximum restored file size in bytes (default 64 GiB)")
    args = parser.parse_args(argv)
    if args.decompress and args.cuda_profile:
        parser.error("--cuda-profile is only valid for compression")
    try:
        if args.decompress:
            result = decompress_safetensors(args.source, args.output, force=args.force,
                                            max_output_bytes=args.max_output_bytes)
        else:
            result = compress_safetensors(args.source, args.output, force=args.force,
                                          cuda_profile=args.cuda_profile, device=args.device)
    except (AtlasError, ValueError, OSError) as error:
        print(f"atlas compress: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

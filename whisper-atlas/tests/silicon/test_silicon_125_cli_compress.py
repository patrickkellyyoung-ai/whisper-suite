import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from atlas.silicon.cli_compress import compress_safetensors, decompress_safetensors


def write_safetensors(path, exhaustive=True):
    bits = np.arange(65536, dtype="<u2") if exhaustive else np.full(1024, 0x3F80, dtype="<u2")
    data = bits.tobytes() + struct.pack("<4f", 1., -2., 3., 4.) + b"\x00\x80\xff"
    header = {"__metadata__": {"format": "pt", "note": "opaque-byte preservation"},
              "embedding": {"dtype": "BF16", "shape": [len(bits)], "data_offsets": [0, len(bits) * 2]},
              "norm": {"dtype": "F32", "shape": [4], "data_offsets": [len(bits) * 2, len(bits) * 2 + 16]},
              "flags": {"dtype": "I8", "shape": [3],
                        "data_offsets": [len(bits) * 2 + 16, len(bits) * 2 + 19]}}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    original = struct.pack("<Q", len(encoded)) + encoded + data
    path.write_bytes(original)
    return original


def cli(*args):
    return subprocess.run([sys.executable, "-m", "atlas", "compress", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("device", [0, 1])
def test_real_cli_every_bf16_pattern_and_cuda_histogram(device, tmp_path):
    source, archive, restored = (tmp_path / name for name in ("input.safetensors", "encoded.wsc", "restored.safetensors"))
    original = write_safetensors(source)
    result = cli(source, "--output", archive, "--cuda-profile", "--device", device)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["cuda_profile"]["device"] == device
    assert report["cuda_profile"]["exponent_counts"] == [256] * 256
    assert report["encoded_bytes"] == archive.stat().st_size
    assert report["sha256"] == hashlib.sha256(original).hexdigest()
    result = cli(archive, "--output", restored, "--decompress")
    assert result.returncode == 0, result.stdout + result.stderr
    assert restored.read_bytes() == original
    assert source.read_bytes() == original
    assert len(original) % 2 == 1
    print(f"SILICON-125 cuda:{device}: all 65536 BF16 patterns, metadata/F32/I8 bytes and odd-length tail preserved")


def test_atomic_non_overwrite_same_path_and_size_limit(tmp_path):
    source, archive, restored = (tmp_path / name for name in ("input.safetensors", "encoded.wsc", "restored.safetensors"))
    original = write_safetensors(source, exhaustive=False)
    archive.write_bytes(b"keep existing")
    with pytest.raises(FileExistsError):
        compress_safetensors(source, archive)
    assert archive.read_bytes() == b"keep existing"
    with pytest.raises(ValueError, match="differ"):
        compress_safetensors(source, source, force=True)
    compress_safetensors(source, archive, force=True)
    with pytest.raises(ValueError, match="limit"):
        decompress_safetensors(archive, restored, max_output_bytes=8)
    assert not restored.exists()
    limited = cli(archive, "--output", restored, "--decompress", "--max-output-bytes", 8)
    assert limited.returncode != 0 and "limit" in limited.stderr
    assert not restored.exists()
    decompress_safetensors(archive, restored)
    assert restored.read_bytes() == original
    assert not list(tmp_path.glob(".atlas-*.tmp"))


@pytest.mark.parametrize("damage", ["digest", "truncate", "trailing"])
def test_corrupt_container_never_publishes_partial_output(tmp_path, damage):
    source, archive, restored = (tmp_path / name for name in ("input.safetensors", "encoded.wsc", "restored.safetensors"))
    original = write_safetensors(source, exhaustive=False)
    compress_safetensors(source, archive)
    raw = bytearray(archive.read_bytes())
    if damage == "digest":
        raw[16] ^= 1
    elif damage == "truncate":
        del raw[-3:]
    else:
        raw.extend(b"junk")
    archive.write_bytes(raw)
    with pytest.raises(ValueError):
        decompress_safetensors(archive, restored)
    assert not restored.exists() and source.read_bytes() == original
    assert not list(tmp_path.glob(".atlas-*.tmp"))


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-125 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())

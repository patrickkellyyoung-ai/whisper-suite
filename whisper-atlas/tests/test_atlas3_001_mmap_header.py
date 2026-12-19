"""ATLAS3-001: Zero-copy mmap GGUF v3 header & metadata parser — pytest tests."""
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

from atlas.native.gguf.mmap_header import (
    parse_header,
    GGUFHeader,
    GGUFMetadata,
    InvalidGGUFError,
    metadata_get,
)


def _make_minimal_gguf(path: str, version: int = 3, tensor_count: int = 0,
                       kv_pairs: list = None) -> str:
    """Create a minimal valid GGUF file for testing."""
    if kv_pairs is None:
        kv_pairs = [("general.alignment", 32)]
    data = b"GGUF"
    data += struct.pack("<I", version)
    data += struct.pack("<Q", tensor_count)
    data += struct.pack("<Q", len(kv_pairs))
    for key, val in kv_pairs:
        key_bytes = key.encode("utf-8")
        data += struct.pack("<Q", len(key_bytes))
        data += key_bytes
        if isinstance(val, int):
            data += struct.pack("<I", 5)  # INT32
            data += struct.pack("<i", val)
        elif isinstance(val, str):
            val_bytes = val.encode("utf-8")
            data += struct.pack("<I", 8)  # STRING
            data += struct.pack("<Q", len(val_bytes))
            data += val_bytes
    # Pad to alignment
    pad = (32 - (len(data) % 32)) % 32
    data += b"\x00" * pad
    with open(path, "wb") as f:
        f.write(data)
    return path


def test_parse_header_basic():
    """Test parsing a minimal GGUF v3 file header."""
    path = "/tmp/test_atlas3_001_minimal.gguf"
    _make_minimal_gguf(path, version=3, tensor_count=0,
                       kv_pairs=[("general.alignment", 32)])
    header = parse_header(path)
    assert isinstance(header, GGUFHeader)
    assert header.version == 3
    assert header.tensor_count == 0
    assert header.kv_count == 1
    assert header.alignment == 32
    assert header.metadata.get("general.alignment") == 32
    os.unlink(path)


def test_parse_header_v2():
    """Test parsing a GGUF v2 file."""
    path = "/tmp/test_atlas3_001_v2.gguf"
    _make_minimal_gguf(path, version=2, tensor_count=0,
                       kv_pairs=[("general.alignment", 16)])
    header = parse_header(path)
    assert header.version == 2
    assert header.alignment == 16
    os.unlink(path)


def test_metadata_get():
    """Test metadata_get convenience function."""
    path = "/tmp/test_atlas3_001_meta.gguf"
    _make_minimal_gguf(path, version=3, tensor_count=0,
                       kv_pairs=[("general.alignment", 64)])
    val = metadata_get(path, "general.alignment")
    assert val == 64
    os.unlink(path)


def test_invalid_file():
    """Test that invalid files raise InvalidGGUFError."""
    try:
        parse_header("/tmp/nonexistent_atlas3_001.gguf")
        assert False, "Should have raised InvalidGGUFError"
    except InvalidGGUFError:
        pass


def test_header_repr():
    """Test GGUFHeader __repr__."""
    h = GGUFHeader(version=3, tensor_count=5, kv_count=10, alignment=32)
    r = repr(h)
    assert "GGUFHeader" in r
    assert "version=3" in r


def test_metadata_get_no_fixtures():
    """Test metadata_get with a synthetic file."""
    path = "/tmp/test_atlas3_001_meta2.gguf"
    _make_minimal_gguf(path, version=3, tensor_count=0,
                       kv_pairs=[("general.alignment", 64)])
    val = metadata_get(path, "general.alignment")
    assert val == 64
    os.unlink(path)


def test_real_fixture_if_available():
    """Test against a real GGUF fixture if one exists."""
    fixtures_dir = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\fixtures")
    gguf_files = list(fixtures_dir.glob("**/*.gguf"))
    if gguf_files:
        fp = str(gguf_files[0])
        header = parse_header(fp)
        assert isinstance(header, GGUFHeader)
        assert header.version in (2, 3)
        assert header.tensor_count >= 0
        assert header.kv_count >= 0


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_parse_header_basic,
        test_parse_header_v2,
        test_metadata_get,
        test_invalid_file,
        test_header_repr,
        test_metadata_get_no_fixtures,
        test_real_fixture_if_available,
    ]
    failed = []
    for t in tests:
        try:
            t()
            print(f"ok - {t.__name__}")
        except Exception as e:
            failed.append((t.__name__, str(e)))
            print(f"FAIL - {t.__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"\n{len(failed)} test(s) failed")
        sys.exit(1)
    print("\nATLAS3-001_OK: all mmap_header tests passed")
    sys.exit(0)

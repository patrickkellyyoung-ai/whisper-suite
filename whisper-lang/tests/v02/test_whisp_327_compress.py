import gzip
import lzma
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.stdlib.compress_lib import Err, Ok, compress, compress_file, decompress, decompress_file


@pytest.mark.parametrize(("algorithm", "codec"), [("gzip", gzip), ("zlib", zlib), ("lzma", lzma)])
def test_real_codec_interoperability_and_changed_binary_payloads(algorithm, codec):
    for payload in (b"", b"\0\xffbinary" * 100, "caf\u00e9 \U0001f600\n".encode("utf-8") * 30):
        encoded = compress(payload, algorithm)
        assert isinstance(encoded, Ok)
        assert codec.decompress(encoded.value) == payload
        decoded = decompress(codec.compress(payload), algorithm, max_output=len(payload))
        assert isinstance(decoded, Ok) and decoded.value == payload
    print("actual codec interoperability:", algorithm)


@pytest.mark.parametrize("algorithm", ["gzip", "zlib", "lzma"])
def test_real_files_round_trip_and_failed_decode_preserves_destination(tmp_path, algorithm):
    source, packed, restored = (tmp_path / name for name in ("source.bin", "packed.bin", "restored.bin"))
    payload = bytes(range(256)) * 300
    source.write_bytes(payload)
    encoded = compress_file(source, packed, algorithm)
    assert isinstance(encoded, Ok) and encoded.value == packed.stat().st_size
    decoded = decompress_file(packed, restored, algorithm)
    assert isinstance(decoded, Ok) and decoded.value == len(payload)
    assert restored.read_bytes() == payload
    packed.write_bytes(b"not compressed data")
    before = restored.read_bytes()
    failed = decompress_file(packed, restored, algorithm)
    assert isinstance(failed, Err) and failed.error.message
    assert restored.read_bytes() == before
    assert not list(tmp_path.glob(".wh-compress-*"))


@pytest.mark.parametrize("algorithm", ["gzip", "zlib", "lzma"])
def test_truncation_corruption_and_decompressed_output_limits(algorithm):
    payload = b"bounded output" * 10000
    encoded = compress(payload, algorithm).unwrap()
    limited = decompress(encoded, algorithm, max_output=100)
    assert isinstance(limited, Err) and limited.error.code == "output_limit"
    for invalid in (b"", b"invalid", encoded[:-4]):
        assert isinstance(decompress(invalid, algorithm), Err)
    assert isinstance(decompress(encoded, algorithm, max_output=len(payload)), Ok)


def test_invalid_arguments_and_file_failures_are_error_results(tmp_path):
    assert isinstance(compress("text"), Err)
    assert isinstance(compress(b"text", "unknown"), Err)
    assert isinstance(compress(b"text", level=True), Err)
    assert isinstance(decompress(b"text", max_output=-1), Err)
    assert isinstance(decompress(b"text", max_output=True), Err)
    assert isinstance(compress_file(tmp_path / "missing", tmp_path / "out"), Err)
    source = tmp_path / "source"
    source.write_bytes(b"keep")
    same = compress_file(source, source)
    assert isinstance(same, Err) and source.read_bytes() == b"keep"
    failed = compress_file(source, tmp_path / "absent" / "out")
    assert isinstance(failed, Err) and not (tmp_path / "absent").exists()


def test_real_whisper_program_round_trips_bytes():
    from whisper_lang.runtime.pyimport import execute_wh_with_pyimport

    source = """
pyimport whisper_lang.stdlib.compress_lib as codec
fn main():
    let data = "Whisper binary payload".encode("utf-8")
    let packed = codec.compress(data, "gzip").unwrap()
    return codec.decompress(packed, "gzip").unwrap().decode("utf-8")
"""
    assert execute_wh_with_pyimport(source) == "Whisper binary payload"

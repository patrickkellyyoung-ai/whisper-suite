import sqlite3
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.stdlib.mime_lib import detect_bytes, detect_file, guess_extension


@pytest.mark.parametrize(("data", "mime"), [
    (b"\x89PNG\r\n\x1a\nrest", "image/png"),
    (b"%PDF-1.7\n", "application/pdf"),
    (b"GGUF\x03\0\0\0", "application/x-gguf"),
    (b"PK\x03\x04", "application/zip"),
    (b"PK\x05\x06", "application/zip"),
    (b"PK\x07\x08", "application/zip"),
])
def test_required_magic_precedes_misleading_extension(data, mime):
    identified = detect_bytes(data, "pretend.txt")
    assert identified.mime == mime and identified.source == "magic"
    assert identified.encoding is None


def test_real_zip_and_sqlite_file_headers(tmp_path):
    archive = tmp_path / "misleading.bin"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("payload.txt", "real archive content")
    assert detect_file(archive).mime == "application/zip"
    database = tmp_path / "data.bin"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE real_data(value INTEGER)")
    connection.execute("INSERT INTO real_data VALUES(42)")
    connection.commit()
    connection.close()
    identified = detect_file(database)
    assert identified.mime == "application/vnd.sqlite3" and identified.source == "magic"
    assert detect_bytes(database.read_bytes()[:15]).source != "magic"
    print("actual ZIP archive and committed SQLite database detected from bytes")


def test_utf8_bom_empty_invalid_and_binary_controls():
    for data in ("hello\n".encode(), "caf\u00e9 \U0001f600\n".encode(), b"\xef\xbb\xbfhello"):
        identified = detect_bytes(data)
        assert identified.mime == "text/plain" and identified.encoding == "utf-8"
    for data in (b"\xff\xfe", b"hello\0world", b"\x01\x02", b"\xf0\x9f"):
        assert detect_bytes(data).mime == "application/octet-stream"
    assert detect_bytes(b"").mime == "application/x-empty"
    assert detect_bytes(b"\x89PNG").source != "magic"
    assert detect_bytes(b"RIFF0000WAVE").mime != "image/webp"
    assert detect_bytes(b"RIFF0000WEBP").mime == "image/webp"


def test_extensions_are_explicit_hints_not_format_validation():
    assert guess_extension("hello.WH").mime == "text/x-whisper"
    assert guess_extension("file.unknown") is None
    assert detect_bytes(b'{"value":42}', "data.JSON").mime == "application/json"
    result = detect_bytes(b"not a PNG", "image.PNG")
    assert result.mime == "image/png" and result.source == "extension"


def test_real_bounded_file_sample_at_multibyte_boundary(tmp_path):
    filename = tmp_path / "unknown"
    # A three-byte character crosses the configured prefix boundary.
    filename.write_bytes(b"a" * 15 + "\u20ac".encode("utf-8") + b"b" * 100000)
    result = detect_file(filename, sample_size=16)
    assert result.mime == "text/plain" and result.source == "utf8"
    assert detect_bytes(filename.read_bytes()[:16]).mime == "application/octet-stream"
    with pytest.raises(FileNotFoundError):
        detect_file(tmp_path / "missing")
    with pytest.raises(ValueError):
        detect_file(filename, sample_size=0)
    with pytest.raises(TypeError):
        detect_bytes("not bytes")


def test_real_whisper_program_identifies_byte_content():
    from whisper_lang.runtime.pyimport import execute_wh_with_pyimport

    source = """
pyimport whisper_lang.stdlib.mime_lib as mime
fn main():
    let result = mime.detect_bytes("GGUF".encode("utf-8"))
    return result.mime + ":" + result.source
"""
    assert execute_wh_with_pyimport(source) == "application/x-gguf:magic"

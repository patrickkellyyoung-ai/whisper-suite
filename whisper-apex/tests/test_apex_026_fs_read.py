"""APEX-026: the read tool stays inside the workspace, caps size, detects encoding."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.tools.fs_read import (  # noqa: E402
    DEFAULT_MAX_BYTES,
    ReadError,
    detect_encoding,
    looks_binary,
    read_file,
    read_text,
    resolve_in_workspace,
)


@pytest.fixture()
def workspace(tmp_path):
    root = tmp_path / "workspace"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "hello.txt").write_bytes("héllo wörld\n".encode("utf-8"))
    (root / "utf8.txt").write_bytes(b"plain ascii\nsecond line\n")
    (root / "latin.txt").write_bytes("caf\xe9 cr\xe8me\n".encode("latin-1"))
    (root / "bom.txt").write_bytes(b"\xef\xbb\xbfbom text\n")
    (root / "utf16.txt").write_bytes("utf sixteen\n".encode("utf-16"))
    (root / "blob.bin").write_bytes(b"\x00\x01\x02\x03binary\x00tail")
    (root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(0, 32)))
    (root / "big.txt").write_bytes(b"y" * 4096)
    (tmp_path / "secret.txt").write_bytes(b"outside the workspace")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "nested.txt").write_bytes(b"nested secret")
    return root


def test_path_traversal_is_blocked(workspace, tmp_path):
    escapes = [
        "../secret.txt",
        "pkg/../../secret.txt",
        "./pkg/../../secret.txt",
        str(tmp_path / "secret.txt"),
        str(tmp_path / "other" / "nested.txt"),
        "pkg/../..",
    ]
    for escape in escapes:
        with pytest.raises(ReadError) as info:
            read_file(workspace, escape)
        assert info.value.code == "OUTSIDE_WORKSPACE", escape
        assert isinstance(info.value, Exception)


def test_parent_of_workspace_cannot_escape_even_when_absolute(workspace):
    absolute_inside = workspace / "pkg" / "hello.txt"
    result = read_file(workspace, absolute_inside)
    assert result.text == "héllo wörld\n"
    with pytest.raises(ReadError) as info:
        resolve_in_workspace(workspace, workspace.parent)
    assert info.value.code == "OUTSIDE_WORKSPACE"


def test_symlink_escape_is_blocked(workspace, tmp_path):
    link = workspace / "escape_link"
    try:
        os.symlink(tmp_path / "secret.txt", link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")
    with pytest.raises(ReadError) as info:
        read_file(workspace, "escape_link")
    assert info.value.code == "OUTSIDE_WORKSPACE"


def test_utf8_and_latin1_are_detected_and_decoded(workspace):
    utf8 = read_file(workspace, "pkg/hello.txt")
    assert utf8.encoding == "utf-8"
    assert utf8.is_binary is False
    assert utf8.text == "héllo wörld\n"
    assert utf8.size == len("héllo wörld\n".encode("utf-8"))

    latin = read_file(workspace, "latin.txt")
    assert latin.encoding == "latin-1"
    assert latin.text == "café crème\n"
    assert latin.is_binary is False

    bom = read_file(workspace, "bom.txt")
    assert bom.encoding == "utf-8-sig"
    assert bom.text == "bom text\n"

    utf16 = read_file(workspace, "utf16.txt")
    assert utf16.encoding in {"utf-16-le", "utf-16-be"}
    assert "utf sixteen" in utf16.text


def test_binary_files_are_reported_not_mangled(workspace):
    blob = read_file(workspace, "blob.bin")
    assert blob.is_binary is True
    assert blob.text is None
    assert blob.encoding is None
    assert blob.data == b"\x00\x01\x02\x03binary\x00tail"
    assert blob.sha256 == hashlib.sha256(blob.data).hexdigest()

    png = read_file(workspace, "image.png")
    assert png.is_binary is True
    assert png.text is None

    with pytest.raises(ReadError) as info:
        read_text(workspace, "blob.bin")
    assert info.value.code == "BINARY_FILE"
    assert read_text(workspace, "utf8.txt").startswith("plain ascii")


def test_detect_encoding_never_raises():
    assert detect_encoding(b"ascii") == ("utf-8", "ascii")
    assert detect_encoding(b"\xff\xfe")[0] == "utf-16-le"
    assert detect_encoding(b"\xfe\xff")[0] == "utf-16-be"
    encoding, text = detect_encoding(b"\xff\xfe\x00\x01")
    assert encoding == "utf-16-le" and isinstance(text, str)
    assert detect_encoding(b"caf\xe9") == ("latin-1", "café")
    assert looks_binary(b"") is False
    assert looks_binary(b"\x00\x00") is True
    assert looks_binary(b"normal text\n") is False


def test_size_cap_refuses_then_truncates(workspace):
    with pytest.raises(ReadError) as info:
        read_file(workspace, "big.txt", max_bytes=128)
    assert info.value.code == "TOO_LARGE"
    assert "4096" in str(info.value)

    head = read_file(workspace, "big.txt", max_bytes=128, allow_truncate=True)
    assert head.truncated is True
    assert head.text == "y" * 128
    assert head.size == 128
    assert head.metadata["total_bytes"] == 4096
    assert head.sha256 == hashlib.sha256(b"y" * 128).hexdigest()

    full = read_file(workspace, "big.txt")
    assert full.truncated is False
    assert full.size == 4096
    assert full.metadata["max_bytes"] == DEFAULT_MAX_BYTES
    assert full.metadata["total_bytes"] == 4096

    with pytest.raises(ReadError) as bad:
        read_file(workspace, "big.txt", max_bytes=0)
    assert bad.value.code == "BAD_LIMIT"


def test_missing_and_directory_and_bad_workspace(workspace, tmp_path):
    with pytest.raises(ReadError) as info:
        read_file(workspace, "missing.txt")
    assert info.value.code == "NOT_FOUND"

    with pytest.raises(ReadError) as info:
        read_file(workspace, "pkg")
    assert info.value.code == "IS_DIRECTORY"

    with pytest.raises(ReadError) as info:
        read_file(tmp_path / "does_not_exist", "x.txt")
    assert info.value.code == "NO_WORKSPACE"

    with pytest.raises(ReadError) as info:
        read_file(workspace / "pkg" / "hello.txt", "hello.txt")
    assert info.value.code == "BAD_WORKSPACE"


def test_result_is_json_friendly(workspace):
    payload = read_file(workspace, "pkg/hello.txt").as_dict()
    assert payload["encoding"] == "utf-8"
    assert payload["is_binary"] is False
    assert payload["path"].startswith(str(workspace))
    assert payload["metadata"] == {
        "max_bytes": DEFAULT_MAX_BYTES,
        "total_bytes": len("héllo wörld\n".encode("utf-8")),
    }


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("APEX_026 PASS: reads stay inside the workspace, size caps hold, "
              "UTF-8/UTF-8-BOM/UTF-16/latin-1 decode and binaries are reported as binary")
        print("APEX_026_OK")
    raise SystemExit(rc)

"""Real filesystem acceptance tests for APEX-027."""
import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.tools.fs_write import WriteError, write_file


def test_nested_text_binary_and_empty_files(tmp_path):
    text = "caf\u00e9\n"
    result = write_file(tmp_path, Path("pkg") / "text.txt", text)
    assert Path(result.path).read_bytes() == text.encode()
    assert result.size == len(text.encode())
    assert result.sha256 == hashlib.sha256(text.encode()).hexdigest()
    assert not result.overwritten
    binary = bytes(range(256))
    assert write_file(tmp_path, "bytes.bin", binary).size == 256
    assert (tmp_path / "bytes.bin").read_bytes() == binary
    write_file(tmp_path, "empty.txt", b"")
    assert (tmp_path / "empty.txt").read_bytes() == b""
    assert not list(tmp_path.rglob(".apex-write-*"))


def test_overwrite_requires_explicit_permission(tmp_path):
    write_file(tmp_path, "file.txt", "before")
    with pytest.raises(WriteError, match="overwrite"):
        write_file(tmp_path, "file.txt", "not authorized")
    assert (tmp_path / "file.txt").read_text() == "before"
    result = write_file(tmp_path, "file.txt", "after", overwrite=True)
    assert result.overwritten
    assert (tmp_path / "file.txt").read_text() == "after"


def test_escapes_refused_before_parent_creation(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    for path in (tmp_path / "outside" / "file.txt", Path("..") / "outside" / "file.txt"):
        with pytest.raises(WriteError) as error:
            write_file(work, path, "forbidden")
        assert error.value.code == "OUTSIDE_WORKSPACE"
    assert not (tmp_path / "outside").exists()


def test_real_directory_link_escape(tmp_path):
    work, outside = tmp_path / "work", tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    link = work / "link"
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)],
                       check=True, capture_output=True)
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(WriteError) as error:
            write_file(work, Path("link") / "escaped.txt", "forbidden")
        assert error.value.code == "OUTSIDE_WORKSPACE"
        assert list(outside.iterdir()) == []
    finally:
        if os.name == "nt":
            link.rmdir()
        else:
            link.unlink()


def test_competing_creators_do_not_overwrite(tmp_path):
    barrier = Barrier(2)

    def create(data):
        barrier.wait(timeout=5)
        try:
            write_file(tmp_path, "race.txt", data)
            return data
        except WriteError as exc:
            assert exc.code == "ALREADY_EXISTS"
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(create, [b"A" * 10000, b"B" * 10000]))
    winners = [value for value in outcomes if value is not None]
    assert len(winners) == 1
    assert (tmp_path / "race.txt").read_bytes() == winners[0]
    assert not list(tmp_path.glob(".apex-write-*"))


def test_failed_publication_keeps_original_and_cleans_temp(tmp_path, monkeypatch):
    write_file(tmp_path, "original.txt", "original")

    def refuse(*args):
        raise PermissionError("publication denied")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(WriteError) as error:
        write_file(tmp_path, "original.txt", "changed", overwrite=True)
    assert error.value.code == "WRITE_FAILED"
    assert (tmp_path / "original.txt").read_text() == "original"
    assert not list(tmp_path.glob(".apex-write-*"))


def test_invalid_paths_and_disabled_parent_creation(tmp_path):
    for target in (".", "NUL.txt", "stream:payload", "bad.", "LPT1"):
        with pytest.raises(WriteError):
            write_file(tmp_path, target, "bad")
    with pytest.raises(WriteError) as error:
        write_file(tmp_path, Path("absent") / "file", b"data", create_parents=False)
    assert error.value.code == "WRITE_FAILED"
    assert not (tmp_path / "absent").exists()
    (tmp_path / "directory").mkdir()
    with pytest.raises(WriteError):
        write_file(tmp_path, "directory", b"data", overwrite=True)


def main():
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("APEX027_FS_WRITE_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())

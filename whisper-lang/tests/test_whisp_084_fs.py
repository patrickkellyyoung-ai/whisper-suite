"""Tests for WHISP-084 (whisper_lang/stdlib/fs.py)."""

import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.stdlib.fs import (
    Err,
    exists,
    list_dir,
    mkdir,
    path_join,
    read_bytes,
    read_text,
    write_text,
)


def test_stdlib_fs_result_api() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        sub = path_join(tmpdir, "sub")
        assert mkdir(sub).is_ok()

        fpath = path_join(sub, "hello.txt")
        assert write_text(fpath, "whisper-fs").is_ok()
        assert exists(fpath)
        assert read_text(fpath).unwrap() == "whisper-fs"
        assert read_bytes(fpath).unwrap() == b"whisper-fs"
        assert list_dir(sub).unwrap() == ["hello.txt"]

        missing = read_text(path_join(sub, "missing.txt"))
        assert isinstance(missing, Err)
        assert missing.error.code == "ENOENT"


if __name__ == "__main__":
    test_stdlib_fs_result_api()
    print("WHISP-084 PASS: stdlib/fs.py Result-based filesystem API verified")
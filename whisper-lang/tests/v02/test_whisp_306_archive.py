"""WHISP-306 acceptance tests: std.archive round-trips & traversal rejection.

Acceptance: "round-trips archives and rejects traversal payloads."
"""

import io
import tarfile
import zipfile

import pytest

from whisper_lang.stdlib.archive_lib import (
    ArchiveError,
    ArchiveSecurityError,
    create_targz,
    create_zip,
    extract_archive,
    list_archive,
    safe_member_path,
)

FILES = {"pkg/a.txt": b"alpha", "pkg/sub/b.txt": b"beta" * 100, "top.md": b"# hi\n"}


def test_zip_round_trip(tmp_path):
    archive = create_zip(tmp_path / "a.zip", FILES)
    entries = list_archive(archive)
    assert [e.name for e in entries] == sorted(FILES)
    assert {e.name: e.size for e in entries}["pkg/a.txt"] == len(b"alpha")

    out = tmp_path / "out"
    report = extract_archive(archive, out)
    assert sorted(report.extracted) == sorted(FILES)
    for name, data in FILES.items():
        assert (out / name).read_bytes() == data


def test_targz_round_trip(tmp_path):
    archive = create_targz(tmp_path / "a.tar.gz", FILES)
    out = tmp_path / "out"
    report = extract_archive(archive, out)
    assert sorted(report.extracted) == sorted(FILES)
    for name, data in FILES.items():
        assert (out / name).read_bytes() == data


def test_creation_is_deterministic(tmp_path):
    import hashlib

    first = create_zip(tmp_path / "one.zip", FILES).read_bytes()
    second = create_zip(tmp_path / "two.zip", FILES).read_bytes()
    assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()
    tar1 = create_targz(tmp_path / "one.tar.gz", FILES).read_bytes()
    tar2 = create_targz(tmp_path / "two.tar.gz", FILES).read_bytes()
    assert hashlib.sha256(tar1).hexdigest() == hashlib.sha256(tar2).hexdigest()


def _evil_zip(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("good.txt", "ok")
        zf.writestr("../escape.txt", "pwned")
        zf.writestr("/absolute.txt", "pwned")
        zf.writestr("..\\windows-escape.txt", "pwned")
    return path


def test_traversal_rejected_wholesale(tmp_path):
    evil = _evil_zip(tmp_path / "evil.zip")
    dest = tmp_path / "dest"
    with pytest.raises(ArchiveSecurityError):
        extract_archive(evil, dest)
    assert not (dest / "good.txt").exists(), "reject mode extracts nothing"
    assert not (tmp_path / "escape.txt").exists()


def test_traversal_skip_mode_extracts_only_safe(tmp_path):
    evil = _evil_zip(tmp_path / "evil.zip")
    dest = tmp_path / "dest"
    report = extract_archive(evil, dest, on_traversal="skip")
    assert report.extracted == ["good.txt"]
    assert set(report.skipped) == {"../escape.txt", "/absolute.txt", "../windows-escape.txt"}
    assert (dest / "good.txt").read_text() == "ok"
    assert not (tmp_path / "escape.txt").exists()


def test_tar_traversal_and_symlink_rejected(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        good = tarfile.TarInfo("good.txt")
        good.size = 2
        tf.addfile(good, io.BytesIO(b"ok"))
        link = tarfile.TarInfo("link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tf.addfile(link)
        evil = tarfile.TarInfo("../escape.txt")
        evil.size = 5
        tf.addfile(evil, io.BytesIO(b"pwned"))
    dest = tmp_path / "dest"
    with pytest.raises(ArchiveSecurityError):
        extract_archive(archive, dest)
    assert not (tmp_path / "escape.txt").exists()

    report = extract_archive(archive, tmp_path / "dest2", on_traversal="skip")
    assert report.extracted == ["good.txt"]
    assert "../escape.txt" in report.skipped and "link" in report.skipped


def test_safe_member_path_containment(tmp_path):
    dest = tmp_path / "dest"
    assert safe_member_path(dest, "a/b.txt") == (dest / "a/b.txt").resolve()
    for bad in ("../x", "a/../../x", "/abs", "C:\\win\\x", "..\\win"):
        with pytest.raises(ArchiveSecurityError):
            safe_member_path(dest, bad)


def test_create_rejects_traversal_arcnames(tmp_path):
    with pytest.raises(ArchiveSecurityError):
        create_zip(tmp_path / "x.zip", {"../evil.txt": b"x"})
    with pytest.raises(ArchiveSecurityError):
        create_targz(tmp_path / "x.tar.gz", {"/abs.txt": b"x"})


def test_not_an_archive(tmp_path):
    bogus = tmp_path / "nope.zip"
    bogus.write_bytes(b"not an archive at all")
    with pytest.raises(ArchiveError):
        list_archive(bogus)
    with pytest.raises(ArchiveError):
        extract_archive(bogus, tmp_path / "out")


def test_invalid_on_traversal_mode(tmp_path):
    archive = create_zip(tmp_path / "a.zip", FILES)
    with pytest.raises(ValueError):
        extract_archive(archive, tmp_path / "out", on_traversal="explode")

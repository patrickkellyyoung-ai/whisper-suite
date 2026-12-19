"""Tests for the one-click GGUF folder scanner (APEX2-073)."""

import os
import struct
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import model_scanner as ms  # noqa: E402


def gguf_bytes(version=3, tensors=2, kv=5, magic=b"GGUF"):
    return magic + struct.pack("<IQQ", version, tensors, kv) + b"\x00" * 64


class Registry:
    def __init__(self):
        self.items = {}

    def add(self, record):
        self.items[record.path] = record

    def __contains__(self, path):
        return path in self.items


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "qwen.gguf").write_bytes(gguf_bytes(tensors=291, kv=30))
    (tmp_path / "sub" / "gemma.gguf").write_bytes(gguf_bytes(version=2, tensors=10, kv=7))
    (tmp_path / "fake.gguf").write_bytes(b"not a model at all, definitely")
    (tmp_path / "notes.txt").write_text("ignore me")
    return tmp_path


def test_reads_valid_header_fields(tmp_path):
    p = tmp_path / "m.gguf"
    p.write_bytes(gguf_bytes(version=3, tensors=42, kv=9))
    assert ms.read_gguf_header(str(p)) == (3, 42, 9)


def test_rejects_bad_magic(tmp_path):
    p = tmp_path / "m.gguf"
    p.write_bytes(gguf_bytes(magic=b"ZIPP"))
    with pytest.raises(ValueError, match="magic"):
        ms.read_gguf_header(str(p))


def test_rejects_short_file(tmp_path):
    p = tmp_path / "m.gguf"
    p.write_bytes(b"GGUF\x03")
    with pytest.raises(ValueError, match="shorter"):
        ms.read_gguf_header(str(p))


def test_rejects_unsupported_version(tmp_path):
    p = tmp_path / "m.gguf"
    p.write_bytes(gguf_bytes(version=99))
    with pytest.raises(ValueError, match="version 99"):
        ms.read_gguf_header(str(p))


def test_rejects_zero_tensor_file(tmp_path):
    p = tmp_path / "m.gguf"
    p.write_bytes(gguf_bytes(tensors=0))
    with pytest.raises(ValueError, match="zero tensors"):
        ms.read_gguf_header(str(p))


def test_scan_finds_valid_recursively(folder):
    report = ms.scan_folder(str(folder))
    names = sorted(r.name for r in report.accepted)
    assert names == ["gemma", "qwen"]


def test_scan_non_recursive_skips_subfolders(folder):
    report = ms.scan_folder(str(folder), recursive=False)
    assert [r.name for r in report.accepted] == ["qwen"]


def test_scan_reports_invalid_gguf_as_rejected(folder):
    report = ms.scan_folder(str(folder))
    rejected = {os.path.basename(r.path): r.reason for r in report.rejected}
    assert "fake.gguf" in rejected
    assert "magic" in rejected["fake.gguf"]


def test_non_gguf_extensions_are_ignored(folder):
    report = ms.scan_folder(str(folder))
    assert all(not r.path.endswith(".txt") for r in report.accepted)
    assert all(not r.path.endswith(".txt") for r in report.rejected)


def test_record_carries_header_and_size(folder):
    report = ms.scan_folder(str(folder))
    qwen = next(r for r in report.accepted if r.name == "qwen")
    assert qwen.gguf_version == 3
    assert qwen.tensor_count == 291
    assert qwen.metadata_count == 30
    assert qwen.size_bytes == os.path.getsize(qwen.path)
    assert qwen.mtime > 0


def test_record_path_is_resolved_absolute(folder):
    report = ms.scan_folder(str(folder))
    for rec in report.accepted:
        assert os.path.isabs(rec.path)


def test_missing_folder_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        ms.scan_folder(str(tmp_path / "nope"))


def test_file_passed_as_folder_raises(tmp_path):
    f = tmp_path / "x.gguf"
    f.write_bytes(gguf_bytes())
    with pytest.raises(NotADirectoryError):
        ms.scan_folder(str(f))


def test_empty_folder_yields_empty_report(tmp_path):
    report = ms.scan_folder(str(tmp_path))
    assert report.accepted == ()
    assert report.rejected == ()


def test_register_all_adds_accepted_only(folder):
    reg = Registry()
    report = ms.scan_folder(str(folder))
    added = ms.register_all(report, reg)
    assert len(added) == 2
    assert len(reg.items) == 2
    assert all("fake" not in p for p in reg.items)


def test_register_is_idempotent(folder):
    reg = Registry()
    report = ms.scan_folder(str(folder))
    ms.register_all(report, reg)
    second = ms.register_all(report, reg)
    assert second == []
    assert len(reg.items) == 2


def test_one_click_returns_counts(folder):
    reg = Registry()
    counts = ms.scan_and_register(str(folder), reg)
    assert counts == {"found": 2, "rejected": 1, "registered": 2, "skipped_existing": 0}


def test_one_click_second_run_skips_existing(folder):
    reg = Registry()
    ms.scan_and_register(str(folder), reg)
    counts = ms.scan_and_register(str(folder), reg)
    assert counts["registered"] == 0
    assert counts["skipped_existing"] == 2


def test_new_model_picked_up_on_rescan(folder):
    reg = Registry()
    ms.scan_and_register(str(folder), reg)
    (folder / "phi.gguf").write_bytes(gguf_bytes(tensors=5, kv=2))
    counts = ms.scan_and_register(str(folder), reg)
    assert counts["registered"] == 1
    assert any(p.endswith("phi.gguf") for p in reg.items)


def test_symlinked_file_is_not_registered(folder):
    target = folder / "qwen.gguf"
    link = folder / "link.gguf"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this system")
    report = ms.scan_folder(str(folder))
    assert not any(r.name == "link" for r in report.accepted)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-073-R2 PASS")
    raise SystemExit(code)

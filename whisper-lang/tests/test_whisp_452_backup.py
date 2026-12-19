"""Tests for the incremental snapshot and verify utility (WHISP-452)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.backup_lib import (  # noqa: E402
    EXPORTS,
    PASS_TOKEN,
    BackupError,
    VerifyReport,
    list_snapshots,
    restore,
    snapshot,
    verify,
)


@pytest.fixture()
def tree(tmp_path):
    source = tmp_path / "source"
    (source / "docs").mkdir(parents=True)
    (source / "app.wh").write_text('fn main():\n    print("hi")\n', encoding="utf-8")
    (source / "README.md").write_text("# demo\n", encoding="utf-8")
    (source / "docs" / "notes.txt").write_text("first\n", encoding="utf-8")
    return source


@pytest.fixture()
def store(tmp_path):
    return tmp_path / "backups"


def _object(store: Path, sha: str) -> Path:
    return store / "objects" / sha[:2] / sha


# ------------------------------------------------------------------ snapshot
def test_snapshot_records_every_file(tree, store):
    snap = snapshot(tree, store, name="v1", clock=1_700_000_000.0)
    assert set(snap.manifest) == {"app.wh", "README.md", "docs/notes.txt"}
    assert snap.files == 3
    assert snap.stats.files_added == 3


def test_snapshot_writes_manifest_json(tree, store):
    snap = snapshot(tree, store, name="v1")
    payload = json.loads((snap.path / "manifest.json").read_text(encoding="utf-8"))
    assert payload["name"] == "v1"
    assert set(payload["files"]) == {"app.wh", "README.md", "docs/notes.txt"}
    assert payload["files"]["app.wh"]["size"] > 0


def test_manifest_hashes_match_file_contents(tree, store):
    snap = snapshot(tree, store, name="v1")
    expected = hashlib.sha256((tree / "app.wh").read_bytes()).hexdigest()
    assert snap.manifest["app.wh"].sha256 == expected
    assert _object(store, expected).is_file()


def test_identical_files_share_one_object(tmp_path, store):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("same\n", encoding="utf-8")
    (source / "b.txt").write_text("same\n", encoding="utf-8")
    snap = snapshot(source, store, name="v1")
    assert snap.manifest["a.txt"].sha256 == snap.manifest["b.txt"].sha256
    objects = list((store / "objects").rglob("*"))
    blobs = [path for path in objects if path.is_file()]
    assert len(blobs) == 1


def test_incremental_snapshot_writes_nothing_when_unchanged(tree, store):
    first = snapshot(tree, store, name="v1")
    second = snapshot(tree, store, name="v2", base=first.path)
    assert second.stats.bytes_written == 0
    assert second.stats.files_unchanged == 3
    assert second.stats.files_added == 0
    assert second.stats.files_changed == 0


def test_incremental_snapshot_stores_only_the_change(tree, store):
    first = snapshot(tree, store, name="v1")
    (tree / "docs" / "notes.txt").write_text("second version\n", encoding="utf-8")
    second = snapshot(tree, store, name="v2", base=first.path)
    assert second.stats.files_changed == 1
    assert second.stats.files_unchanged == 2
    assert second.stats.bytes_written > 0


def test_new_file_is_counted_as_added(tree, store):
    first = snapshot(tree, store, name="v1")
    (tree / "extra.txt").write_text("new\n", encoding="utf-8")
    second = snapshot(tree, store, name="v2", base=first.path)
    assert second.stats.files_added == 1
    assert "extra.txt" in second.manifest


def test_deleted_file_disappears_from_new_snapshot(tree, store):
    first = snapshot(tree, store, name="v1")
    (tree / "README.md").unlink()
    second = snapshot(tree, store, name="v2", base=first.path)
    assert "README.md" not in second.manifest
    assert "README.md" in first.manifest


def test_mtime_only_change_reuses_object(tree, store):
    first = snapshot(tree, store, name="v1")
    target = tree / "README.md"
    target.write_text("# demo\n", encoding="utf-8")
    stat = target.stat()
    target.touch()
    second = snapshot(tree, store, name="v2", base=first.path)
    assert second.stats.bytes_written == 0
    assert second.manifest["README.md"].sha256 == first.manifest["README.md"].sha256


def test_empty_directory_snapshot(tmp_path, store):
    source = tmp_path / "empty"
    source.mkdir()
    snap = snapshot(source, store, name="empty")
    assert snap.files == 0
    assert (snap.path / "manifest.json").is_file()


def test_nested_directories_are_recorded_with_posix_paths(tree, store):
    snap = snapshot(tree, store, name="v1")
    assert "docs/notes.txt" in snap.manifest


def test_unicode_filenames(tmp_path, store):
    source = tmp_path / "source"
    source.mkdir()
    (source / "ノート.txt").write_text("思考\n", encoding="utf-8")
    snap = snapshot(source, store, name="v1")
    assert "ノート.txt" in snap.manifest


def test_default_excludes_skip_cache_directories(tree, store):
    (tree / "__pycache__").mkdir()
    (tree / "__pycache__" / "x.pyc").write_bytes(b"\x00")
    (tree / ".git").mkdir()
    (tree / ".git" / "config").write_text("x\n", encoding="utf-8")
    snap = snapshot(tree, store, name="v1")
    assert "__pycache__/x.pyc" not in snap.manifest
    assert ".git/config" not in snap.manifest


def test_custom_excludes(tree, store):
    snap = snapshot(tree, store, name="v1", excludes=("docs", "README.md"))
    assert set(snap.manifest) == {"app.wh"}


def test_snapshot_id_defaults_to_timestamp(tree, store):
    snap = snapshot(tree, store, clock=1_700_000_000.0)
    assert snap.name.startswith("2023")


def test_duplicate_snapshot_name_rejected(tree, store):
    snapshot(tree, store, name="v1")
    with pytest.raises(BackupError) as info:
        snapshot(tree, store, name="v1")
    assert info.value.code == "BAD_SNAPSHOT"


def test_missing_root_rejected(tmp_path, store):
    with pytest.raises(BackupError) as info:
        snapshot(tmp_path / "nope", store)
    assert info.value.code == "BAD_ROOT"


def test_destination_inside_source_rejected(tree):
    with pytest.raises(BackupError) as info:
        snapshot(tree, tree / "snaps")
    assert info.value.code == "BAD_DEST"


def test_missing_base_snapshot_rejected(tree, store, tmp_path):
    with pytest.raises(BackupError) as info:
        snapshot(tree, store, base=tmp_path / "nope")
    assert info.value.code == "BAD_SNAPSHOT"


# ------------------------------------------------------------------ verify
def test_verify_passes_for_fresh_snapshot(tree, store):
    snap = snapshot(tree, store, name="v1")
    report = verify(snap.path)
    assert isinstance(report, VerifyReport)
    assert report.ok is True
    assert report.checked == 3
    assert report.missing == () and report.corrupt == ()


def test_verify_detects_missing_object(tree, store):
    snap = snapshot(tree, store, name="v1")
    sha = snap.manifest["app.wh"].sha256
    _object(store, sha).unlink()
    report = verify(snap.path)
    assert report.ok is False
    assert "app.wh" in report.missing
    assert "missing" in report.reason


def test_verify_detects_corrupt_object(tree, store):
    snap = snapshot(tree, store, name="v1")
    sha = snap.manifest["README.md"].sha256
    _object(store, sha).write_text("tampered\n", encoding="utf-8")
    report = verify(snap.path)
    assert report.ok is False
    assert "README.md" in report.corrupt
    assert "corrupt" in report.reason


def test_shallow_verify_reports_missing_only(tree, store):
    snap = snapshot(tree, store, name="v1")
    sha = snap.manifest["app.wh"].sha256
    _object(store, sha).unlink()
    report = verify(snap.path, deep=False)
    assert report.ok is False
    assert "app.wh" in report.missing


def test_verify_requires_manifest(tmp_path):
    with pytest.raises(BackupError) as info:
        verify(tmp_path)
    assert info.value.code == "BAD_SNAPSHOT"


def test_verify_rejects_broken_manifest(tree, store):
    snap = snapshot(tree, store, name="v1")
    (snap.path / "manifest.json").write_text('{"files": 5}', encoding="utf-8")
    with pytest.raises(BackupError) as info:
        verify(snap.path)
    assert info.value.code == "BAD_MANIFEST"


# ------------------------------------------------------------------ restore
def test_restore_recreates_tree(tree, store, tmp_path):
    snap = snapshot(tree, store, name="v1")
    target = tmp_path / "restored"
    restored = restore(snap.path, target)
    assert restored == ["README.md", "app.wh", "docs/notes.txt"]
    assert (target / "docs" / "notes.txt").read_text(encoding="utf-8") == "first\n"
    assert (target / "app.wh").read_text(encoding="utf-8") == (tree / "app.wh").read_text(encoding="utf-8")


def test_restore_refuses_existing_files(tree, store, tmp_path):
    snap = snapshot(tree, store, name="v1")
    target = tmp_path / "restored"
    target.mkdir()
    (target / "app.wh").write_text("mine\n", encoding="utf-8")
    with pytest.raises(BackupError) as info:
        restore(snap.path, target)
    assert info.value.code == "RESTORE_CONFLICT"
    assert (target / "app.wh").read_text(encoding="utf-8") == "mine\n"


def test_restore_overwrite_replaces_files(tree, store, tmp_path):
    snap = snapshot(tree, store, name="v1")
    target = tmp_path / "restored"
    target.mkdir()
    (target / "app.wh").write_text("mine\n", encoding="utf-8")
    restore(snap.path, target, overwrite=True)
    assert 'print("hi")' in (target / "app.wh").read_text(encoding="utf-8")


def test_restore_refuses_to_overwrite_directory_with_file(tree, store, tmp_path):
    snap = snapshot(tree, store, name="v1")
    target = tmp_path / "restored"
    (target / "app.wh").mkdir(parents=True)
    with pytest.raises(BackupError) as info:
        restore(snap.path, target, overwrite=True)
    assert info.value.code == "RESTORE_CONFLICT"


def test_restore_rejects_file_target(tree, store, tmp_path):
    snap = snapshot(tree, store, name="v1")
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(BackupError) as info:
        restore(snap.path, target)
    assert info.value.code == "RESTORE_CONFLICT"


def test_restore_verifies_before_writing(tree, store, tmp_path):
    snap = snapshot(tree, store, name="v1")
    sha = snap.manifest["README.md"].sha256
    _object(store, sha).write_text("tampered\n", encoding="utf-8")
    target = tmp_path / "restored"
    with pytest.raises(BackupError) as info:
        restore(snap.path, target)
    assert info.value.code == "HASH_MISMATCH"
    assert not (target / "README.md").exists()


def test_restore_can_skip_verification(tree, store, tmp_path):
    snap = snapshot(tree, store, name="v1")
    sha = snap.manifest["README.md"].sha256
    _object(store, sha).write_text("tampered\n", encoding="utf-8")
    target = tmp_path / "restored"
    restored = restore(snap.path, target, verify_first=False)
    assert "README.md" in restored
    assert (target / "README.md").read_text(encoding="utf-8") == "tampered\n"


# ------------------------------------------------------------------ inventory
def test_list_snapshots_is_sorted(tree, store):
    snapshot(tree, store, name="b")
    snapshot(tree, store, name="a")
    assert list_snapshots(store) == ["a", "b"]


def test_list_snapshots_of_missing_store(tmp_path):
    assert list_snapshots(tmp_path / "nothing") == []


def test_snapshot_totals(tree, store):
    snap = snapshot(tree, store, name="v1")
    assert snap.total_bytes == sum(record.size for record in snap.manifest.values())


# ------------------------------------------------------------------ misc
def test_exports_expose_public_api():
    for name in ("snapshot", "verify", "restore", "list_snapshots", "BackupError"):
        assert name in EXPORTS


def test_two_snapshots_are_independent(tree, store):
    first = snapshot(tree, store, name="v1")
    (tree / "README.md").write_text("changed\n", encoding="utf-8")
    second = snapshot(tree, store, name="v2", base=first.path)
    assert first.manifest["README.md"].sha256 != second.manifest["README.md"].sha256
    assert verify(first.path).ok and verify(second.path).ok


# ------------------------------------------------------------------ entry point
def test_module_runs_and_reports_pass_token():
    proc = subprocess.run(
        [sys.executable, "whisper_lang/stdlib/backup_lib.py"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "content matches: True" in proc.stdout

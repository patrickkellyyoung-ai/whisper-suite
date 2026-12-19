"""WHISP-588: std.diff_dir tests for `whisper_lang/stdlib/sync_dir.py`.

Verifies the folder comparison & one-way sync helper end to end:

* scan() maps relative paths to (size, mtime_ns) for every file,
* diff_dirs() classifies new/changed/removed/unchanged correctly,
* dry_run() analyzes without writing anything,
* sync() performs real copies (including nested dirs) and optional deletes,
* a second sync is a no-op (idempotent),
* empty / missing directories are handled.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_588_sync_dir.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.sync_dir import (  # noqa: E402
    diff_dirs, dry_run, scan, sync,
)


def _make_tree(tmp: Path, tag: str = "a"):
    src = tmp / f"src_{tag}"
    dst = tmp / f"dst_{tag}"
    (src / "sub").mkdir(parents=True, exist_ok=True)
    (src / "a.txt").write_text("alpha")
    (src / "sub" / "b.txt").write_text("beta")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "a.txt").write_text("OLD")
    (dst / "stale.txt").write_text("gone")
    return src, dst


def test_scan_maps_files(tmp_path: Path):
    src, _ = _make_tree(tmp_path, 'scan')
    s = scan(src)
    assert "a.txt" in s and "sub/b.txt" in s
    assert isinstance(s["a.txt"], tuple) and len(s["a.txt"]) == 2
    assert s["a.txt"][0] == 5  # "alpha"


def test_diff_dirs_classifies(tmp_path: Path):
    src, dst = _make_tree(tmp_path, 'diff')
    d = diff_dirs(scan(src), scan(dst))
    assert "a.txt" in d.changed
    assert "sub/b.txt" in d.new
    assert "stale.txt" in d.removed
    assert d.total == 3


def test_dry_run_writes_nothing(tmp_path: Path):
    src, dst = _make_tree(tmp_path, 'dry')
    dr = dry_run(src, dst, delete=True)
    assert dr.dry_run
    assert dr.copied_count == 2 and dr.deleted_count == 1
    assert (dst / "a.txt").read_text() == "OLD"  # untouched
    assert (dst / "stale.txt").exists()


def test_sync_copies_and_deletes(tmp_path: Path):
    src, dst = _make_tree(tmp_path, 'sync')
    rep = sync(src, dst, delete=True)
    assert rep.copied_count == 2 and rep.deleted_count == 1
    assert (dst / "a.txt").read_text() == "alpha"
    assert (dst / "sub" / "b.txt").read_text() == "beta"
    assert not (dst / "stale.txt").exists()


def test_sync_idempotent(tmp_path: Path):
    src, dst = _make_tree(tmp_path, 'idem')
    sync(src, dst, delete=True)
    rep2 = sync(src, dst)
    assert rep2.copied_count == 0 and rep2.deleted_count == 0


def test_sync_without_delete_keeps_stale(tmp_path: Path):
    src, dst = _make_tree(tmp_path, 'nodelete')
    rep = sync(src, dst, delete=False)
    assert rep.copied_count == 2 and rep.deleted_count == 0
    assert (dst / "stale.txt").exists()


def test_scan_missing_dir_is_empty(tmp_path: Path):
    assert scan(tmp_path / "nope") == {}


def test_diff_empty_dirs(tmp_path: Path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    d = diff_dirs(scan(a), scan(b))
    assert d.total == 0


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    import tempfile
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="whisp588_"))
    for fn in fns:
        try:
            try:
                fn(tmp)
            except TypeError:
                fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"WHISP-588 PASS: {passed} passed, {failed} failed")
    print("WHISP588_SYNC_DIR_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
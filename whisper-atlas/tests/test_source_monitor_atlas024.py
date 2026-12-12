"""Real tests for atlas/source_monitor.py (ATLAS-024).

Every test builds real files in a temp directory and checks the real state
transition. Run: ``python tests/test_source_monitor_atlas024.py`` (prints the
pass token) or ``python -m pytest tests/test_source_monitor_atlas024.py``.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas import source_monitor as sm  # noqa: E402
from atlas.source_monitor import (  # noqa: E402
    AVAILABLE, CHANGED, MISSING, UNREADABLE, SourceRecord, check_source, snapshot, sweep_registry,
)

MIB = 1024 * 1024
NOTES = []  # honest annotations printed at the end (e.g. which permission path ran)


def _weights(path: Path, size: int = 2 * MIB) -> Path:
    path.write_bytes((bytes(range(256)) * (size // 256 + 1))[:size])
    return path


def _flip(path: Path, offset: int) -> None:
    """Flip one byte in place, keeping size, then restore the old mtime
    shifted by +1s so the edit is visible to mtime like a real later write."""
    st = path.stat()
    with path.open("r+b") as f:
        f.seek(offset)
        b = f.read(1)
        f.seek(offset)
        f.write(bytes([b[0] ^ 0xFF]))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): p.stat().st_size for p in sorted(root.rglob("*")) if p.is_file()}


def _shard_dir(root: Path) -> Path:
    d = root / "sharded"
    d.mkdir()
    a = _weights(d / "model-00001.safetensors", 300_000)
    b = _weights(d / "model-00002.safetensors", 300_000)
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w1": a.name, "w2": b.name}}), encoding="utf-8")
    return d


# --- AVAILABLE -------------------------------------------------------------

def test_untouched_file_is_available():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        res = check_source(snapshot(f))
        assert res.state == AVAILABLE and res.ok and not res.reasons
        assert res.size == 2 * MIB


def test_untouched_directory_is_available():
    with tempfile.TemporaryDirectory() as tmp:
        d = _shard_dir(Path(tmp))
        assert check_source(snapshot(d)).state == AVAILABLE


# --- MISSING (the acceptance test: moving a fixture) ------------------------

def test_moving_fixture_goes_missing_then_back():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        rec = snapshot(f)
        elsewhere = Path(tmp) / "elsewhere.gguf"
        f.rename(elsewhere)
        res = check_source(rec)
        assert res.state == MISSING and "does not exist" in res.reasons[0]
        elsewhere.rename(f)
        assert check_source(rec).state == AVAILABLE


def test_deleted_file_and_directory_are_missing():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        d = _shard_dir(Path(tmp))
        rf, rd = snapshot(f), snapshot(d)
        f.unlink()
        shutil.rmtree(d)
        assert check_source(rf).state == MISSING
        assert check_source(rd).state == MISSING


def test_parent_replaced_by_file_is_missing_not_a_crash():
    with tempfile.TemporaryDirectory() as tmp:
        sub = Path(tmp) / "sub"
        sub.mkdir()
        f = _weights(sub / "m.gguf")
        rec = snapshot(f)
        shutil.rmtree(sub)
        sub.write_text("now a file")  # path component is a file -> NotADirectoryError
        assert check_source(rec).state == MISSING


# --- CHANGED (the acceptance test: modifying a fixture) ---------------------

def test_head_edit_is_changed_with_fingerprint_reason():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        rec = snapshot(f)
        _flip(f, 10)
        res = check_source(rec)
        assert res.state == CHANGED
        assert any("fingerprint drift" in r for r in res.reasons)


def test_tail_edit_is_changed():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        rec = snapshot(f)
        _flip(f, 2 * MIB - 5)
        assert check_source(rec).state == CHANGED


def test_size_change_is_changed_with_size_reason():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        rec = snapshot(f)
        with f.open("ab") as h:
            h.write(b"x" * 1000)
        res = check_source(rec)
        assert res.state == CHANGED
        assert any(r.startswith("size changed") for r in res.reasons)


def test_kind_change_file_to_directory_is_changed():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m")
        rec = snapshot(f)
        f.unlink()
        (Path(tmp) / "m").mkdir()
        res = check_source(rec)
        assert res.state == CHANGED and "kind changed" in res.reasons[0]


# --- mtime + the unsampled-middle blind spot --------------------------------

def test_middle_edit_without_full_hash_is_changed_not_available():
    """The partial fingerprint cannot see the middle; mtime must not be ignored."""
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf", 4 * MIB)
        rec = snapshot(f)  # no full hash
        _flip(f, 2 * MIB)  # far from both 64 KiB samples
        # prove the premise: size and fingerprint really are identical
        fp_now = sm.fingerprint_path(f)
        assert fp_now.fingerprint_id == rec.fingerprint_id
        res = check_source(rec)
        assert res.state == CHANGED and not res.escalated_full_hash
        assert any("unsampled region" in r for r in res.reasons)


def test_middle_edit_with_full_hash_is_confirmed_by_escalation():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf", 4 * MIB)
        rec = snapshot(f, full_hash=True)
        _flip(f, 2 * MIB)
        res = check_source(rec)
        assert res.state == CHANGED and res.escalated_full_hash
        assert any("full SHA-256 differs" in r for r in res.reasons)


def test_touch_only_with_full_hash_is_cleared_to_available():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf", 4 * MIB)
        rec = snapshot(f, full_hash=True)
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))  # touch, no content change
        res = check_source(rec)
        assert res.state == AVAILABLE
        assert res.escalated_full_hash and res.mtime_drift_cleared


def test_touch_only_without_full_hash_is_conservatively_changed():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        rec = snapshot(f)
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        res = check_source(rec)
        assert res.state == CHANGED and "mtime changed" in res.reasons


def test_record_without_mtime_gets_no_mtime_check():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        rec = snapshot(f)
        loose = SourceRecord(path=rec.path, size=rec.size, fingerprint_id=rec.fingerprint_id)
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        assert check_source(loose).state == AVAILABLE


# --- sharded directories ----------------------------------------------------

def test_directory_shard_changes_are_changed():
    for mutate, label in (
        (lambda d: (d / "model-00002.safetensors").unlink(), "shard deleted"),
        (lambda d: (d / "model-00002.safetensors").rename(d / "renamed.safetensors"), "shard renamed"),
        (lambda d: _flip(d / "model-00001.safetensors", 7), "shard head edited"),
        (lambda d: (d / "model-00001.safetensors").write_bytes(b"short"), "shard resized"),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            d = _shard_dir(Path(tmp))
            rec = snapshot(d)
            mutate(d)
            res = check_source(rec)
            assert res.state == CHANGED, f"{label}: got {res.state} {res.reasons}"


def test_directory_shard_touch_is_changed_conservatively():
    with tempfile.TemporaryDirectory() as tmp:
        d = _shard_dir(Path(tmp))
        rec = snapshot(d)
        shard = d / "model-00001.safetensors"
        st = shard.stat()
        os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        res = check_source(rec)
        assert res.state == CHANGED and any("shard mtime changed" in r for r in res.reasons)


def test_broken_index_is_changed_not_a_crash():
    with tempfile.TemporaryDirectory() as tmp:
        d = _shard_dir(Path(tmp))
        rec = snapshot(d)
        (d / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
        assert check_source(rec).state == CHANGED


# --- permissions ------------------------------------------------------------

def _deny_read(path: Path) -> bool:
    """Try a real OS-level read denial. Returns True only if reads now fail."""
    try:
        if os.name == "nt":
            user = os.environ.get("USERNAME", "")
            subprocess.run(["icacls", str(path), "/deny", f"{user}:(R)"], check=True, capture_output=True)
        else:
            os.chmod(path, 0)
        try:
            with path.open("rb"):
                pass
        except PermissionError:
            return True
        return False
    except (OSError, subprocess.CalledProcessError):
        return False


def _restore(path: Path) -> None:
    if os.name == "nt":
        user = os.environ.get("USERNAME", "")
        subprocess.run(["icacls", str(path), "/remove:d", user], capture_output=True)
        subprocess.run(["icacls", str(path), "/grant", f"{user}:(F)"], capture_output=True)
    else:
        os.chmod(path, 0o644)


def test_unreadable_file_is_unreadable_not_missing():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        rec = snapshot(f)
        if _deny_read(f):
            try:
                res = check_source(rec)
            finally:
                _restore(f)
            NOTES.append("permissions: REAL OS read-denial exercised")
            assert res.state == UNREADABLE, res
            assert "not readable" in res.reasons[0]
        else:
            _restore(f)
            real_open = Path.open

            def deny(self, *a, **k):
                if self == f:
                    raise PermissionError(13, "Permission denied")
                return real_open(self, *a, **k)

            with mock.patch.object(Path, "open", deny):
                res = check_source(rec)
            NOTES.append("permissions: OS denial unavailable here; SIMULATED PermissionError via mock")
            assert res.state == UNREADABLE, res


# --- no copying, speed ------------------------------------------------------

def test_checking_creates_and_copies_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        f = _weights(root / "m.gguf")
        d = _shard_dir(root)
        recs = [snapshot(f, full_hash=True), snapshot(d)]
        before = _tree(root)
        for _ in range(3):
            for r in recs:
                check_source(r)
        assert _tree(root) == before  # same files, same sizes: nothing written or duplicated


def test_check_is_fast_on_a_large_sparse_weight_file():
    with tempfile.TemporaryDirectory() as tmp:
        big = Path(tmp) / "big.gguf"
        with big.open("wb") as h:
            h.truncate(512 * MIB)  # lazily allocated; a full read would be visibly slow
        rec = snapshot(big)
        started = time.perf_counter()
        res = check_source(rec)
        wall_ms = (time.perf_counter() - started) * 1000.0
        assert res.state == AVAILABLE and res.size == 512 * MIB
        assert wall_ms < 250.0, f"check took {wall_ms:.1f} ms; a full read must have happened"


# --- registry sweep ---------------------------------------------------------

def test_sweep_registry_updates_source_status():
    from atlas.registry_db import init_db

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        keep = _weights(root / "keep.gguf")
        gone = _weights(root / "gone.gguf")
        edit = _weights(root / "edit.gguf")
        db = str(root / "reg.db")
        init_db(db)
        conn = sqlite3.connect(db)
        for mid, p in (("keep", keep), ("gone", gone), ("edit", edit)):
            rec = snapshot(p)
            conn.execute(
                "INSERT INTO models (id, canonical_path, name, format, size_bytes) VALUES (?,?,?,?,?)",
                (mid, rec.path, mid, "gguf", rec.size))
            conn.execute(
                "INSERT INTO fingerprints (model_id, algorithm, digest, sample_bytes) VALUES (?,?,?,?)",
                (mid, sm.FINGERPRINT_VERSION, rec.fingerprint_id, 2 * 65536))
        conn.commit()
        conn.close()

        first = sweep_registry(db)
        assert {k: v.state for k, v in first.items()} == {"keep": AVAILABLE, "gone": AVAILABLE, "edit": AVAILABLE}

        gone.unlink()
        _flip(edit, 3)
        second = sweep_registry(db)
        assert second["keep"].state == AVAILABLE
        assert second["gone"].state == MISSING
        assert second["edit"].state == CHANGED

        conn = sqlite3.connect(db)
        stored = dict(conn.execute("SELECT id, source_status FROM models").fetchall())
        conn.close()
        assert stored == {"keep": AVAILABLE, "gone": MISSING, "edit": CHANGED}

        # read-only sweep reports but must not rewrite status
        edit.write_bytes(_weights(root / "tmp.bin").read_bytes())
        sweep_registry(db, update=False)
        conn = sqlite3.connect(db)
        assert conn.execute("SELECT source_status FROM models WHERE id='edit'").fetchone()[0] == CHANGED
        conn.close()


# --- record/CLI plumbing ----------------------------------------------------

def test_record_round_trips_through_json_and_cli():
    with tempfile.TemporaryDirectory() as tmp:
        f = _weights(Path(tmp) / "m.gguf")
        rec = snapshot(f, full_hash=True)
        assert SourceRecord.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec
        rec_file = Path(tmp) / "rec.json"
        rec_file.write_text(json.dumps(rec.to_dict()), encoding="utf-8")
        assert sm.main(["check", str(rec_file)]) == 0
        _flip(f, 4)
        assert sm.main(["check", str(rec_file)]) == 2


def test_module_self_check_passes():
    # _self_check is the ATLAS-024 self-check; main([]) also runs the ATLAS-025
    # safety self-test that another agent appended to this module, which must
    # not be able to fail this ticket.
    assert sm._self_check() == 0


# --- runner -----------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:  # report every failure, not just the first
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
    for note in NOTES:
        print(f"  note: {note}")
    if failed:
        print(f"ATLAS-024 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-024 PASS: {len(tests)}/{len(tests)} source monitor tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

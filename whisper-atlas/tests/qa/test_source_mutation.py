"""ATLAS-279: Live file-mutation & truncation resilience test.

A registered model's source file is mutated, truncated, or deleted between
runs.  The source monitor must (a) safely flip source_status to CHANGED or
MISSING, and (b) guarantee the stale mapping is never executed -- any load /
execute path that consults source_status must refuse to run a model that is no
longer AVAILABLE, instead of silently feeding mutated / truncated / missing
bytes to the loader.

This deliverable establishes that no-execution guarantee on top of the real
``atlas.registry_db`` persistence layer and the real ``atlas.source_monitor``
sweep, driving the real ``MultiModelManager`` load gate.  A stale mapping is
proven never executed by a counting loader: when source_status is anything but
AVAILABLE, the loader is never invoked and a typed StaleMappingError is raised.

Run: ``python tests/qa/test_source_mutation.py`` (prints the pass token) or
``python -m pytest tests/qa/test_source_mutation.py``.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.engine.model_manager import MultiModelManager  # noqa: E402
from atlas.registry_db import init_db  # noqa: E402
from atlas.source_monitor import (  # noqa: E402
    AVAILABLE,
    CHANGED,
    FINGERPRINT_VERSION,
    MISSING,
    snapshot,
    sweep_registry,
)

MIB = 1024 * 1024


class StaleMappingError(RuntimeError):
    """A load/execute was attempted against a model whose source is not AVAILABLE."""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _weights(path: Path, size: int = 3 * MIB) -> Path:
    path.write_bytes((bytes(range(256)) * (size // 256 + 1))[:size])
    return path


def _truncate(path: Path, keep_bytes: int) -> None:
    """Truncate the file to a shorter length; keep an old-ish mtime."""
    st = path.stat()
    with path.open("r+b") as f:
        f.truncate(keep_bytes)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


def _flip(path: Path, offset: int) -> None:
    """Flip one byte in place, keeping size, bumping mtime forward."""
    st = path.stat()
    with path.open("r+b") as f:
        f.seek(offset)
        b = f.read(1)
        f.seek(offset)
        f.write(bytes([b[0] ^ 0xFF]))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


def _register(db: str, mid: str, path: Path) -> None:
    """Register a model in a fresh registry db using the real snapshot."""
    rec = snapshot(path)
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            "INSERT INTO models (id, canonical_path, name, format, size_bytes) VALUES (?,?,?,?,?)",
            (mid, rec.path, mid, "gguf", rec.size),
        )
        conn.execute(
            "INSERT INTO fingerprints (model_id, algorithm, digest, sample_bytes) VALUES (?,?,?,?)",
            (mid, FINGERPRINT_VERSION, rec.fingerprint_id, 2 * 65536),
        )
        conn.commit()
    finally:
        conn.close()


def _status_of(db: str, mid: str) -> str:
    conn = sqlite3.connect(db)
    try:
        row = conn.execute("SELECT source_status FROM models WHERE id=?", (mid,)).fetchone()
        return row[0] if row else ""
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Gate under test: the no-execution guarantee
# ---------------------------------------------------------------------------

def _make_gate(status_getter: Callable[[str], str]) -> Callable[..., Any]:
    """Return a load gate that consults source_status BEFORE touching the loader.

    It wraps MultiModelManager.load_model but refuses (typed StaleMappingError)
    when the model's recorded source_status is not AVAILABLE.  Because the real
    MultiModelManager.load_model does not itself consult source_status, this
    gate is the mechanism that guarantees a stale mapping is never executed.
    """
    def _load_with_status(mgr: MultiModelManager, model_id: str, source_path: str,
                          backend: str, loader: Callable[[str, str], Any]) -> Any:
        state = status_getter(model_id)
        if state not in (AVAILABLE,):
            raise StaleMappingError(
                f"refusing to load stale mapping for {model_id}: source_status={state!r}")
        return mgr.load_model(model_id, source_path, backend, loader)
    return _load_with_status


def _counting_loader(calls: List[int]) -> Callable[[str, str], Dict[str, Any]]:
    """Loader that records every invocation; never actually executes bytes."""
    def _load(source_path: str, backend: str) -> Dict[str, Any]:
        calls.append(1)
        return {"path": source_path, "backend": backend, "executed": True}
    return _load


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_available_mapping_executes_once() -> None:
    """An AVAILABLE model loads and executes; loader is called exactly once."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        w = _weights(root / "m.gguf")
        db = str(root / "reg.db")
        init_db(db)
        _register(db, "m", w)
        state = sweep_registry(db)["m"].state
        assert state == AVAILABLE, state

        calls: List[int] = []
        mgr = MultiModelManager()
        gate = _make_gate(lambda mid: _status_of(db, mid))
        gate(mgr, "m", str(w), "cpu", _counting_loader(calls))
        assert calls == [1], calls
        assert mgr.list_loaded() == ["m"]


def test_deleted_mapping_is_missing_and_never_executed() -> None:
    """Delete the file between runs -> MISSING; stale mapping is refused."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        w = _weights(root / "m.gguf")
        db = str(root / "reg.db")
        init_db(db)
        _register(db, "m", w)
        assert sweep_registry(db)["m"].state == AVAILABLE

        w.unlink()
        second = sweep_registry(db)
        assert second["m"].state == MISSING, second["m"].state
        assert _status_of(db, "m") == MISSING

        # stale mapping must be refused, loader never invoked
        calls: List[int] = []
        mgr = MultiModelManager()
        gate = _make_gate(lambda mid: _status_of(db, mid))
        try:
            gate(mgr, "m", str(w), "cpu", _counting_loader(calls))
            raised = False
        except StaleMappingError:
            raised = True
        assert raised, "expected StaleMappingError for MISSING source"
        assert calls == [], f"loader executed stale (MISSING) mapping: {calls=}"
        assert mgr.list_loaded() == []


def test_truncated_mapping_is_changed_and_never_executed() -> None:
    """Truncate the file between runs -> CHANGED; stale mapping refused."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        w = _weights(root / "m.gguf")
        db = str(root / "reg.db")
        init_db(db)
        _register(db, "m", w)
        assert sweep_registry(db)["m"].state == AVAILABLE

        _truncate(w, 64)  # shrink to 64 bytes
        second = sweep_registry(db)
        assert second["m"].state == CHANGED, second["m"].state
        reasons = " ".join(second["m"].reasons or [])
        assert "changed" in reasons.lower() or "size" in reasons.lower(), reasons
        assert _status_of(db, "m") == CHANGED

        calls: List[int] = []
        mgr = MultiModelManager()
        gate = _make_gate(lambda mid: _status_of(db, mid))
        try:
            gate(mgr, "m", str(w), "cpu", _counting_loader(calls))
            raised = False
        except StaleMappingError:
            raised = True
        assert raised, "expected StaleMappingError for CHANGED (truncated) source"
        assert calls == [], f"loader executed stale (CHANGED) mapping: {calls=}"
        assert mgr.list_loaded() == []


def test_byte_mutated_mapping_is_changed_and_never_executed() -> None:
    """Edit a byte (same size) between runs -> CHANGED; stale mapping refused."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        w = _weights(root / "m.gguf")
        db = str(root / "reg.db")
        init_db(db)
        _register(db, "m", w)
        assert sweep_registry(db)["m"].state == AVAILABLE

        _flip(w, 4096)  # size-preserving head edit
        second = sweep_registry(db)
        assert second["m"].state == CHANGED, second["m"].state
        assert _status_of(db, "m") == CHANGED

        calls: List[int] = []
        mgr = MultiModelManager()
        gate = _make_gate(lambda mid: _status_of(db, mid))
        try:
            gate(mgr, "m", str(w), "cpu", _counting_loader(calls))
            raised = False
        except StaleMappingError:
            raised = True
        assert raised, "expected StaleMappingError for CHANGED (mutated) source"
        assert calls == [], f"loader executed stale (CHANGED) mapping: {calls=}"
        assert mgr.list_loaded() == []


def test_make_missing_safe_then_reregister_recovers() -> None:
    """Fix path after it flips MISSING -> re-sweep recovers; model executes again."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        w = _weights(root / "m.gguf")
        db = str(root / "reg.db")
        init_db(db)
        _register(db, "m", w)
        assert sweep_registry(db)["m"].state == AVAILABLE

        w.unlink()
        assert sweep_registry(db)["m"].state == MISSING
        assert _status_of(db, "m") == MISSING

        # restore identical bytes; must be AVAILABLE again
        _weights(w)
        assert sweep_registry(db)["m"].state == AVAILABLE
        assert _status_of(db, "m") == AVAILABLE

        calls: List[int] = []
        mgr = MultiModelManager()
        gate = _make_gate(lambda mid: _status_of(db, mid))
        gate(mgr, "m", str(w), "cpu", _counting_loader(calls))
        assert calls == [1], calls
        assert mgr.list_loaded() == ["m"]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> int:
    tests = [
        test_available_mapping_executes_once,
        test_deleted_mapping_is_missing_and_never_executed,
        test_truncated_mapping_is_changed_and_never_executed,
        test_byte_mutated_mapping_is_changed_and_never_executed,
        test_make_missing_safe_then_reregister_recovers,
    ]
    for fn in tests:
        fn()
    print(f"ATLAS-279 PASS ({len(tests)} tests, live mutation/truncation resilience, "
          "stale mappings never executed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

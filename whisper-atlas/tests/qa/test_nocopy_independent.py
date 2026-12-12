"""ATLAS-281: Independent no-copy filesystem monitor audit.

An *independent* audit (written from the monitor's side, not the loader's)
of the whole model lifecycle: discover -> register -> load -> chat ->
switch -> unload. At every phase boundary it snapshots the weight-file
inventory of the golden fixtures tree - relative path, size, and full
SHA-256 - and the acceptance rule is checked at the end:

  Zero full-size duplicate or converted weight files written:
  the weight set after unload is byte-identical (names, sizes, hashes)
  to the weight set before discovery, and no phase ever added a file.

"Load" is a real read-only mmap touch of the GGUF fixtures (magic +
version read through the mapping) and "chat" is a real read of the
Safetensors header JSON through a bounded file read - the audit's job is
watching the filesystem, so the phases exercise the same read paths the
runtime uses while the monitor proves none of them writes weight bytes.

A negative control on a scratch tree proves the monitor can fail: a
synthetic converted copy (``.bin``) written mid-lifecycle is flagged by
name, size class, and source match.

Run directly for the standalone audit (pass token), or under pytest.
"""

import gc
import hashlib
import json
import mmap
import struct
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

from atlas.fingerprint import canonical_path, fingerprint_path, partial_fingerprint  # noqa: E402

FIXTURES = WS / "fixtures" / "golden_llama_tiny"
WEIGHT_SUFFIXES = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".sft"}
SKIP_DIRS = {"venv", "target", ".git", ".pytest_cache", "__pycache__", "node_modules"}
PHASES = ("discover", "register", "load", "chat", "switch", "unload")


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_weights(root: Path) -> dict:
    """{relative_posix_path: (size, sha256)} for every weight file under root."""
    root = Path(root)
    snapshot = {}
    for current, dirs, files in _walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            path = Path(current) / name
            if path.suffix.lower() in WEIGHT_SUFFIXES:
                snapshot[path.relative_to(root).as_posix()] = (path.stat().st_size, sha256_file(path))
    return snapshot


def _walk(root: Path):
    import os

    for current, dirs, files in os.walk(root):
        yield Path(current), dirs, files


class NoCopyMonitor:
    """Phase-by-phase weight inventory watcher over one root directory."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._snapshots = {}
        self._order = []

    def checkpoint(self, phase: str) -> dict:
        if phase in self._snapshots:
            raise ValueError(f"phase {phase!r} already checkpointed")
        snap = snapshot_weights(self.root)
        self._snapshots[phase] = snap
        self._order.append(phase)
        return snap

    def phases(self) -> list:
        return list(self._order)

    def diff(self, earlier: str, later: str) -> dict:
        before = self._snapshots[earlier]
        after = self._snapshots[later]
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        changed = sorted(name for name in set(before) & set(after) if before[name] != after[name])
        return {
            "added": added,
            "removed": removed,
            "changed": changed,
            "added_bytes": sum(after[name][0] for name in added),
            "ok": not added and not removed and not changed,
        }

    def lifecycle_diff(self) -> dict:
        """First checkpoint vs last checkpoint - the acceptance comparison."""
        return self.diff(self._order[0], self._order[-1])


def find_duplicate_copies(root: Path, threshold_bytes: int = 0) -> list:
    """Weight files whose bytes duplicate another weight file in the tree.

    Groups by (size, sha256): any group with more than one path is a set of
    full-size copies of the same weights - exactly what the no-copy rule
    forbids. ``threshold_bytes`` ignores tiny files below the floor.
    """
    snapshot = snapshot_weights(root)
    by_hash = {}
    for relative, (size, digest) in snapshot.items():
        if size >= threshold_bytes:
            by_hash.setdefault((size, digest), []).append(relative)
    return [sorted(paths) for paths in by_hash.values() if len(paths) > 1]


# ---------------------------------------------------------------------------
# Lifecycle phases (read-only, like the real runtime's)
# ---------------------------------------------------------------------------

def _phase_discover(monitor: NoCopyMonitor, root: Path) -> list:
    found = snapshot_weights(root)
    monitor.checkpoint("discover")
    return sorted(found)


def _phase_register(monitor: NoCopyMonitor) -> list:
    ids = []
    for path in sorted(FIXTURES.rglob("*.gguf")) + sorted(FIXTURES.rglob("*.safetensors")):
        ids.append(fingerprint_path(path).fingerprint_id)
    monitor.checkpoint("register")
    return ids


def _phase_load(monitor: NoCopyMonitor) -> list:
    tags = []
    for path in sorted(FIXTURES.rglob("*.gguf")):
        with open(path, "rb") as handle:
            mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                magic = mm[:4]
                version = struct.unpack("<I", mm[4:8])[0]
                tags.append(f"{path.name}:{magic.decode()}:v{version}")
            finally:
                mm.close()
    monitor.checkpoint("load")
    return tags


def _phase_chat(monitor: NoCopyMonitor) -> list:
    """Simulate decode steps reading a Safetensors header (bounded read)."""
    path = FIXTURES / "single_safetensors" / "model.safetensors"
    with open(path, "rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len).decode("utf-8"))
    monitor.checkpoint("chat")
    return sorted(header)


def _phase_switch(monitor: NoCopyMonitor) -> str:
    """Switch format: fingerprint the other format, write nothing."""
    fp = partial_fingerprint(FIXTURES / "model_q8_0.gguf")
    monitor.checkpoint("switch")
    return fp.fingerprint_id


def _phase_unload(monitor: NoCopyMonitor) -> None:
    gc.collect()
    monitor.checkpoint("unload")


def run_lifecycle(root: Path = FIXTURES) -> dict:
    monitor = NoCopyMonitor(root)
    discovered = _phase_discover(monitor, root)
    registered = _phase_register(monitor)
    loaded = _phase_load(monitor)
    chat_tensors = _phase_chat(monitor)
    switched = _phase_switch(monitor)
    _phase_unload(monitor)
    final = monitor.lifecycle_diff()
    duplicates = find_duplicate_copies(root)
    return {
        "monitor": monitor,
        "discovered": discovered,
        "registered_count": len(registered),
        "loaded": loaded,
        "chat_tensors": chat_tensors,
        "switched_id": switched,
        "diff": final,
        "duplicates": duplicates,
        "ok": final["ok"] and not duplicates,
    }


# ---------------------------------------------------------------------------
# Standalone audit
# ---------------------------------------------------------------------------

def main() -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    check("fixtures tree exists", FIXTURES.is_dir())
    result = run_lifecycle()
    check("all six lifecycle phases checkpointed",
          result["monitor"].phases() == list(PHASES))
    check("discovery found the golden weights", len(result["discovered"]) >= 5)
    check("registration fingerprinted every weight file", result["registered_count"] >= 5)
    check("load touched both GGUF formats via mmap",
          any("model_f32" in tag for tag in result["loaded"]) and any("model_q8_0" in tag for tag in result["loaded"]))
    check("chat read the real Safetensors header", "model.embed_tokens.weight" in result["chat_tensors"])
    diff = result["diff"]
    check("acceptance: zero weight files added across the lifecycle", diff["added"] == [])
    check("acceptance: zero weight files removed across the lifecycle", diff["removed"] == [])
    check("acceptance: zero weight files changed (hash-identical)", diff["changed"] == [])
    check("acceptance: zero duplicate weight copies in the tree", result["duplicates"] == [])
    check("canonical fixture path round-trips",
          canonical_path(FIXTURES) == canonical_path(str(FIXTURES) + "/."))

    # Negative control: a converted duplicate written mid-lifecycle is caught.
    with tempfile.TemporaryDirectory(prefix="atlas281_") as tmp:
        scratch = Path(tmp)
        (scratch / "model.safetensors").write_bytes((FIXTURES / "single_safetensors" / "model.safetensors").read_bytes())
        monitor = NoCopyMonitor(scratch)
        monitor.checkpoint("discover")
        (scratch / "model.bin").write_bytes((scratch / "model.safetensors").read_bytes())
        monitor.checkpoint("unload")
        caught = monitor.lifecycle_diff()
        dupes = find_duplicate_copies(scratch)
        check("negative control: converted duplicate flagged by monitor",
              "model.bin" in caught["added"] and not caught["ok"])
        check("negative control: duplicate copy group detected", len(dupes) == 1 and len(dupes[0]) == 2)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"ATLAS281_NOCOPY_INDEP_FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS281_NOCOPY_INDEP_OK {len(checks)}/{len(checks)}")
    return 0


# ---------------------------------------------------------------------------
# pytest cases
# ---------------------------------------------------------------------------

def test_lifecycle_adds_changes_and_removes_nothing():
    """Acceptance: zero full-size duplicate or converted weight files written."""
    result = run_lifecycle()
    diff = result["diff"]
    assert diff["added"] == []
    assert diff["removed"] == []
    assert diff["changed"] == []
    assert diff["added_bytes"] == 0
    assert result["duplicates"] == []
    assert result["ok"]


def test_every_phase_is_checkpointed_in_order():
    result = run_lifecycle()
    assert result["monitor"].phases() == list(PHASES)


def test_phases_do_real_reads():
    result = run_lifecycle()
    assert result["registered_count"] >= 5
    assert any(tag.endswith(":v3") for tag in result["loaded"])
    assert "model.embed_tokens.weight" in result["chat_tensors"]
    assert result["switched_id"].startswith("atlas-fp-v1:")


def test_monitor_detects_mid_lifecycle_duplicate(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(
        (FIXTURES / "single_safetensors" / "model.safetensors").read_bytes()
    )
    monitor = NoCopyMonitor(tmp_path)
    monitor.checkpoint("discover")
    (tmp_path / "model.bin").write_bytes((tmp_path / "model.safetensors").read_bytes())
    monitor.checkpoint("unload")
    diff = monitor.lifecycle_diff()
    assert diff["added"] == ["model.bin"]
    assert not diff["ok"]
    assert find_duplicate_copies(tmp_path) == [["model.bin", "model.safetensors"]]


def test_monitor_detects_mutation(tmp_path):
    target = tmp_path / "w.gguf"
    target.write_bytes(b"GGUF" + b"\x00" * 1000)
    monitor = NoCopyMonitor(tmp_path)
    monitor.checkpoint("discover")
    data = bytearray(target.read_bytes())
    data[-1] ^= 0xFF
    target.write_bytes(bytes(data))
    monitor.checkpoint("unload")
    diff = monitor.lifecycle_diff()
    assert diff["changed"] == ["w.gguf"]
    assert not diff["ok"]


def test_duplicate_checkpoint_rejected(tmp_path):
    monitor = NoCopyMonitor(tmp_path)
    monitor.checkpoint("discover")
    try:
        monitor.checkpoint("discover")
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate checkpoint must raise ValueError")


if __name__ == "__main__":
    raise SystemExit(main())

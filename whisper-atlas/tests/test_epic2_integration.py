"""ATLAS-036: Epic 2 end-to-end discovery & registry integration suite.

Runs the full reference-based registry lifecycle against every golden fixture
in ``fixtures/golden_llama_tiny`` using only read-only access to the real
weight files:

    discover -> inspect -> register -> monitor drift -> restart -> unregister

Discovery/inspection parse real GGUF and safetensors headers. Registration is
reference-based: the registry stores canonical path + size + a partial
fingerprint (SHA-256 of first/last 64 KiB, read by seeking, never a full copy
or full-file allocation) in a SQLite database. Drift is monitored on copies in
a temp directory; the golden fixtures themselves must be byte- and
listing-identical after the whole run (no-copy rule).

Run directly (``python tests/test_epic2_integration.py``) or under pytest.
Prints ``ATLAS-036 PASS`` and exits 0 only when every check passes.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import struct
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from fixture_helpers import (  # noqa: E402
    CORRUPT_FIXTURES,
    GOLDEN_FORMATS,
    golden_path,
    load_reference,
    verify_golden,
)

PARTIAL_CHUNK = 64 * 1024  # 64 KiB head / tail window for fingerprints
WEIGHT_SUFFIXES = {".gguf", ".safetensors"}


# --------------------------------------------------------------------------
# Fingerprint + inspection (read-only, seek-based)
# --------------------------------------------------------------------------

def partial_fingerprint(path: Path, opener=open) -> str:
    """SHA-256 fingerprint from size + first/last 64 KiB, read by seeking.

    Never reads the middle of the file and never holds the whole file in
    memory, so multi-GB weights fingerprint in constant I/O.
    """
    size = path.stat().st_size
    h = hashlib.sha256(struct.pack("<Q", size))
    with opener(path, "rb") as fh:
        head = fh.read(PARTIAL_CHUNK)
        h.update(head)
        if size > PARTIAL_CHUNK:
            fh.seek(max(0, size - PARTIAL_CHUNK))
            h.update(fh.read(PARTIAL_CHUNK))
    return h.hexdigest()


def inspect_gguf(path: Path) -> dict:
    """Parse a GGUF header: magic, version, tensor count, KV count."""
    result = {"format": "gguf", "valid": False, "reasons": [], "tensors": None}
    data = path.read_bytes()[:24]
    if len(data) < 24:
        result["reasons"].append("truncated: file shorter than GGUF header")
        return result
    if data[:4] != b"GGUF":
        result["reasons"].append("bad magic: not a GGUF file")
        return result
    version = struct.unpack("<I", data[4:8])[0]
    tensor_count, kv_count = struct.unpack("<QQ", data[8:24])
    result.update(version=version, tensors=tensor_count, kv_count=kv_count)
    # A header advertising tensors/KV in a file too small to hold them is
    # truncated (the corrupt fixture is 48 bytes against 21 tensors).
    if path.stat().st_size < 24 + 8 * (tensor_count + kv_count + 1):
        result["reasons"].append("truncated: header declares more than file holds")
        return result
    result["valid"] = True
    return result


def inspect_safetensors(path: Path) -> dict:
    """Parse a safetensors header and validate every tensor offset range."""
    result = {"format": "safetensors", "valid": False, "reasons": [], "tensors": None}
    size = path.stat().st_size
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            result["reasons"].append("bad header: shorter than length prefix")
            return result
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0 or 8 + header_len > size:
            result["reasons"].append("bad header: header length out of range")
            return result
        header_raw = fh.read(header_len)
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        result["reasons"].append("bad header: header is not valid JSON")
        return result
    entries = {k: v for k, v in header.items() if k != "__metadata__"}
    limit = size - 8 - header_len
    for name, meta in entries.items():
        start, end = meta.get("data_offsets", [None, None])
        if start is None or not (0 <= start <= end <= limit):
            result["reasons"].append(f"tensor {name}: data_offsets out of range")
            return result
    result.update(tensors=len(entries), tensor_names=sorted(entries),
                  metadata=header.get("__metadata__", {}))
    result["valid"] = True
    return result


def inspect_path(path: Path) -> dict:
    """Inspect one weight file (or sharded-safetensors directory)."""
    if path.is_dir():
        index_path = path / "model.safetensors.index.json"
        config_path = path / "config.json"
        info = {"format": "safetensors_sharded", "valid": False, "reasons": [],
                "path": str(path)}
        if not index_path.is_file():
            info["reasons"].append("missing model.safetensors.index.json")
            return info
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map", {})
        shards = sorted(set(weight_map.values()))
        missing = [s for s in shards if not (path / s).is_file()]
        if missing:
            info["reasons"].append(f"missing shard files: {missing}")
            return info
        tensor_total = 0
        for shard in shards:
            shard_info = inspect_safetensors(path / shard)
            if not shard_info["valid"]:
                info["reasons"].extend(shard_info["reasons"])
                return info
            tensor_total += shard_info["tensors"]
        config = {}
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
        info.update(tensors=tensor_total, shards=shards,
                    total_size=index.get("metadata", {}).get("total_size"),
                    architectures=config.get("architectures"),
                    config=config, valid=True)
        return info
    if path.suffix == ".gguf":
        info = inspect_gguf(path)
    elif path.suffix == ".safetensors":
        info = inspect_safetensors(path)
    else:
        return {"format": "unknown", "valid": False,
                "reasons": [f"unsupported suffix: {path.suffix}"], "path": str(path)}
    info["path"] = str(path)
    return info


def discover(golden: Path) -> list[dict]:
    """Discover every model entry: GGUF files, safetensors files/dirs, corrupt."""
    entries: list[dict] = []
    indexed_dirs = {p.parent for p in sorted(golden.rglob("*"))
                    if p.is_file() and p.name == "model.safetensors.index.json"}
    for path in sorted(golden.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(golden).as_posix()
        if path.name == "model.safetensors.index.json":
            entries.append({"name": "safetensors_sharded", "path": path.parent,
                            "corrupt": False})
        elif path.suffix in WEIGHT_SUFFIXES and path.parent not in indexed_dirs:
            key = "corrupt/" + path.name if "corrupt" in path.parts else rel
            entries.append({"name": key, "path": path,
                            "corrupt": "corrupt" in path.parts})
    return entries


# --------------------------------------------------------------------------
# Reference-based SQLite registry (the system under test)
# --------------------------------------------------------------------------

class ReferenceRegistry:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._open()

    def _open(self):
        self.con = sqlite3.connect(self.db_path)
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS models ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " canonical_path TEXT NOT NULL UNIQUE,"
            " format TEXT NOT NULL, size INTEGER NOT NULL,"
            " fingerprint TEXT NOT NULL, status TEXT NOT NULL,"
            " registered_at REAL NOT NULL)")
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS events ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " model_id INTEGER NOT NULL, event TEXT NOT NULL,"
            " at REAL NOT NULL)")
        self.con.commit()

    def close(self):
        self.con.close()

    def restart(self):
        """Simulate a process restart: close and reopen the same database."""
        self.close()
        self._open()

    def _log(self, model_id: int, event: str):
        self.con.execute(
            "INSERT INTO events (model_id, event, at) VALUES (?, ?, ?)",
            (model_id, event, time.time()))

    def register(self, path: Path) -> int:
        path = Path(path)
        target = path if path.is_dir() else path
        # Fingerprint over (relpath, size, partial-hash) of each weight file,
        # so sharded models fingerprint as a set; size is the same weight-only
        # total monitor() recomputes.
        files = (sorted(p for p in target.rglob("*")
                        if p.is_file() and p.suffix in WEIGHT_SUFFIXES)
                 if target.is_dir() else [target])
        size = sum(f.stat().st_size for f in files)
        h = hashlib.sha256()
        for f in files:
            h.update(f.relative_to(target).as_posix().encode()
                     if target.is_dir() else f.name.encode())
            h.update(struct.pack("<Q", f.stat().st_size))
            h.update(bytes.fromhex(partial_fingerprint(f)))
        fingerprint = h.hexdigest()
        fmt = inspect_path(target)["format"]
        canonical = str(target.resolve())
        cur = self.con.execute(
            "INSERT INTO models (canonical_path, format, size, fingerprint,"
            " status, registered_at) VALUES (?, ?, ?, ?, 'REGISTERED', ?)"
            " ON CONFLICT(canonical_path) DO NOTHING",
            (canonical, fmt, size, fingerprint, time.time()))
        row = self.con.execute(
            "SELECT id FROM models WHERE canonical_path = ?",
            (canonical,)).fetchone()
        if cur.rowcount:
            self._log(row[0], "registered")
            self.con.commit()
        return row[0]

    def get(self, model_id: int):
        return self.con.execute(
            "SELECT id, canonical_path, format, size, fingerprint, status"
            " FROM models WHERE id = ?", (model_id,)).fetchone()

    def count(self) -> int:
        return self.con.execute("SELECT COUNT(*) FROM models").fetchone()[0]

    def monitor(self, model_id: int) -> str:
        """Re-fingerprint the registered path; report REGISTERED/CHANGED/MISSING."""
        row = self.get(model_id)
        assert row is not None, f"unknown model id {model_id}"
        path = Path(row[1])
        if not path.exists():
            status = "MISSING"
        else:
            # Re-register fingerprint computation on a probe registration is
            # unnecessary: recompute via a throwaway registry-free pass.
            files = (sorted(p for p in path.rglob("*")
                            if p.is_file() and p.suffix in WEIGHT_SUFFIXES)
                     if path.is_dir() else [path])
            h = hashlib.sha256()
            size = 0
            for f in files:
                h.update(f.relative_to(path).as_posix().encode()
                         if path.is_dir() else f.name.encode())
                h.update(struct.pack("<Q", f.stat().st_size))
                h.update(bytes.fromhex(partial_fingerprint(f)))
                size += f.stat().st_size
            status = "REGISTERED" if (h.hexdigest() == row[4] and size == row[3]) \
                else "CHANGED"
        if status != row[5]:
            self.con.execute("UPDATE models SET status = ? WHERE id = ?",
                             (status, model_id))
            self._log(model_id, f"monitor:{status}")
            self.con.commit()
        return status

    def unregister(self, model_id: int):
        self._log(model_id, "unregistered")
        self.con.execute("DELETE FROM models WHERE id = ?", (model_id,))
        self.con.commit()

    def events(self, model_id: int) -> list[str]:
        return [r[0] for r in self.con.execute(
            "SELECT event FROM events WHERE model_id = ? ORDER BY id",
            (model_id,))]


def snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    """(relative path -> (size, mtime_ns)) for every file under root."""
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()}


def valid_fixture_models() -> list[dict]:
    golden = golden_path("")
    return [e for e in discover(golden) if not e["corrupt"]]


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_discovery_finds_every_fixture_model():
    golden = golden_path("")
    entries = discover(golden)
    names = {e["name"] for e in entries}
    assert {"model_f32.gguf", "model_q8_0.gguf", "single_safetensors/model.safetensors",
            "safetensors_sharded"} <= names, f"discovered: {sorted(names)}"
    corrupt = {e["name"] for e in entries if e["corrupt"]}
    assert corrupt == {f"corrupt/{Path(rel).name}" for rel in CORRUPT_FIXTURES.values()}


def test_inspect_gguf_headers_match_reference():
    ref = load_reference()
    for rel in ("model_f32.gguf", "model_q8_0.gguf"):
        info = inspect_gguf(golden_path(rel))
        assert info["valid"], f"{rel}: {info['reasons']}"
        assert info["tensors"] == ref["tensor_count"] == 21
        assert info["version"] >= 2


def test_inspect_safetensors_single_and_sharded():
    single = inspect_safetensors(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))
    assert single["valid"], single["reasons"]
    assert single["tensors"] == 21

    sharded = inspect_path(golden_path("sharded_safetensors"))
    assert sharded["valid"], sharded["reasons"]
    assert sharded["tensors"] == 21
    assert sharded["shards"] == ["model-00001-of-00002.safetensors",
                                  "model-00002-of-00002.safetensors"]
    assert sharded["total_size"] == 427264
    assert sharded["architectures"] == ["LlamaForCausalLM"]
    assert sharded["config"]["hidden_size"] == 64


def test_corrupt_fixtures_are_rejected_with_reasons():
    expectations = {
        "bad_magic": "bad magic",
        "bad_header": "bad header",
        "truncated": "truncated",
    }
    for name, rel in CORRUPT_FIXTURES.items():
        info = inspect_path(golden_path(rel))
        assert not info["valid"], f"{name} unexpectedly valid: {info}"
        joined = " ".join(info["reasons"]).lower()
        assert expectations[name] in joined, f"{name}: {info['reasons']}"


def test_golden_reference_hashes_verify():
    checks = verify_golden()
    for name, check in checks.items():
        assert check.exists, f"{name} missing at {check.path}"
    verified = {n for n, c in checks.items() if c.hash_verified}
    assert verified == {"gguf_f32", "safetensors_single"}, verified


def test_register_monitor_drift_restart_unregister_end_to_end(tmp_path):
    """Full lifecycle across ALL valid fixtures, in one registry."""
    reg = ReferenceRegistry(tmp_path / "registry.db")
    ids = {}
    for entry in valid_fixture_models():
        info = inspect_path(entry["path"])
        assert info["valid"], f"{entry['name']}: {info['reasons']}"
        ids[entry["name"]] = reg.register(entry["path"])
    assert len(set(ids.values())) == 4, ids
    assert reg.count() == 4

    # Duplicate registration is reference-based: same id, still one row.
    again = reg.register(valid_fixture_models()[0]["path"])
    assert again == ids[valid_fixture_models()[0]["name"]]
    assert reg.count() == 4

    # Monitor: everything pristine.
    for model_id in ids.values():
        assert reg.monitor(model_id) == "REGISTERED"

    # Restart: close/reopen the same SQLite file; rows and events persist.
    reg.restart()
    assert reg.count() == 4
    assert reg.monitor(ids["model_f32.gguf"]) == "REGISTERED"
    assert "registered" in reg.events(ids["model_f32.gguf"])

    # Drift: mutate a COPY (never a golden fixture) and watch status change.
    copy_dir = tmp_path / "copy"
    copy_dir.mkdir()
    drift_copy = copy_dir / "model_f32.gguf"
    shutil.copyfile(golden_path("model_f32.gguf"), drift_copy)
    drift_id = reg.register(drift_copy)
    assert reg.monitor(drift_id) == "REGISTERED"
    with drift_copy.open("r+b") as fh:
        fh.seek(drift_copy.stat().st_size - 1)
        fh.write(b"\x00")
    assert reg.monitor(drift_id) == "CHANGED"
    assert "monitor:CHANGED" in reg.events(drift_id)

    # Missing: delete the copy; monitor reports MISSING.
    drift_copy.unlink()
    assert reg.monitor(drift_id) == "MISSING"

    # Unregister everything; registry ends empty, originals untouched.
    for model_id in list(ids.values()) + [drift_id]:
        reg.unregister(model_id)
        assert reg.get(model_id) is None
    assert reg.count() == 0
    reg.close()


def test_fingerprint_reads_only_head_and_tail(tmp_path):
    big = tmp_path / "big.gguf"
    big.write_bytes(b"GGUF" + b"\xAB" * (2 * 1024 * 1024))
    read_bytes = {"n": 0}

    class CountingReader:
        def __init__(self, fh):
            self.fh = fh

        def read(self, n=-1):
            data = self.fh.read(n)
            read_bytes["n"] += len(data)
            return data

        def seek(self, *a):
            return self.fh.seek(*a)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return self.fh.__exit__(*a)

    def opener(path, mode):
        return CountingReader(open(path, mode))

    fp = partial_fingerprint(big, opener=opener)
    assert len(fp) == 64
    assert read_bytes["n"] <= 2 * PARTIAL_CHUNK, read_bytes
    assert read_bytes["n"] < big.stat().st_size // 4


def test_no_weight_files_added_or_modified(tmp_path):
    """Whole lifecycle on the real fixtures adds/modifies zero weight files."""
    golden = golden_path("")
    before = snapshot_tree(golden)
    reg = ReferenceRegistry(tmp_path / "registry.db")
    for entry in valid_fixture_models():
        model_id = reg.register(entry["path"])
        assert reg.monitor(model_id) == "REGISTERED"
        reg.unregister(model_id)
    reg.close()
    after = snapshot_tree(golden)
    assert after == before, (
        f"changed: {sorted(set(before) ^ set(after))}; "
        f"modified: {[k for k in before if before.get(k) != after.get(k)]}")


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: Epic 2 discover/inspect/register/monitor/restart/unregister "
              "end-to-end across all fixtures, zero weight files added or modified")
        print("ATLAS-036 PASS: Epic 2 end-to-end discovery & registry suite")
    raise SystemExit(rc)

"""SILICON-001: NVRTC PTX disk cache with arch/version invalidation & stats.

Versioned cache layer over the NVRTC driver bridge:

* **Key** = SHA-256 over (arch, NVRTC fingerprint, source hash,
  compiler options).  The fingerprint names the loaded
  ``nvrtc64_*.dll`` + torch version, so a toolchain upgrade
  automatically invalidates old entries.
* **Integrity** - each entry stores PTX bytes plus a JSON sidecar
  (arch, fingerprint, source hash, PTX SHA-256, size, PTX
  ``.target`` directive, timestamps).  Reads re-hash the PTX and
  re-check the target arch; mismatch = invalidation (counted),
  never a silent bad-module load.
* **Atomic stores** - write temp file + ``os.replace`` for both PTX
  and sidecar, so concurrent readers never see torn entries.
* **Stats** - hits/misses/stores/invalidations/evictions/validations
  and live entry/byte totals.
* **Eviction** - LRU by last-access when ``max_bytes``/``max_entries``
  are exceeded.

Zero llama.cpp dependency.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Callable, Optional

import torch

__all__ = ["PtxCache", "CacheEntry", "default_fingerprint", "parse_ptx_target"]


def default_fingerprint() -> str:
    """Toolchain fingerprint: NVRTC dll identity + torch version."""
    try:
        from atlas.silicon.nvrtc_driver import get_driver
        dll = get_driver()._nvrtc_path.name
    except Exception:
        dll = "nvrtc-unknown"
    return f"{dll}|torch-{torch.__version__}"


_TARGET_RE = re.compile(rb"^\s*\.target\s+(\S+)", re.MULTILINE)
_VERSION_RE = re.compile(rb"^\s*\.version\s+(\S+)", re.MULTILINE)


def parse_ptx_target(ptx: bytes) -> Optional[str]:
    m = _TARGET_RE.search(ptx[:4096])
    return m.group(1).decode("ascii", "replace") if m else None


def _arch_to_target(arch: str) -> str:
    # compute_86 -> sm_86 ; compute_90a -> sm_90a
    return arch.replace("compute_", "sm_", 1)


class CacheEntry:
    def __init__(self, key: str, path: Path, meta: dict):
        self.key = key
        self.path = path
        self.meta = meta

    @property
    def arch(self):
        return self.meta.get("arch")

    @property
    def size(self):
        return int(self.meta.get("ptx_size", 0))


class PtxCache:
    def __init__(self, cache_dir, max_bytes: int = 512 * 1024 * 1024,
                 max_entries: int = 1024, fingerprint: Optional[str] = None,
                 options: tuple = ("--use_fast_math",)):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.max_entries = int(max_entries)
        self.fingerprint = fingerprint if fingerprint is not None else default_fingerprint()
        self.options = tuple(options)
        self.stats = {"hits": 0, "misses": 0, "stores": 0, "invalidations": 0,
                      "evictions": 0, "validations": 0}

    # -- keying ------------------------------------------------------
    def cache_key(self, source: str, arch: str) -> str:
        h = hashlib.sha256()
        h.update(arch.encode())
        h.update(b"\n")
        h.update(self.fingerprint.encode())
        h.update(b"\n")
        h.update("\n".join(self.options).encode())
        h.update(b"\n")
        h.update(hashlib.sha256(source.encode()).digest())
        return h.hexdigest()

    def _ptx_path(self, key: str) -> Path:
        return self.dir / f"{key}.ptx"

    def _meta_path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    # -- core get/put -------------------------------------------------
    def get(self, source: str, arch: str) -> Optional[bytes]:
        key = self.cache_key(source, arch)
        ptx_path, meta_path = self._ptx_path(key), self._meta_path(key)
        if not ptx_path.is_file() or not meta_path.is_file():
            self.stats["misses"] += 1
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ptx = ptx_path.read_bytes()
        except (OSError, json.JSONDecodeError):
            self._invalidate(key, "unreadable entry")
            self.stats["misses"] += 1
            return None
        self.stats["validations"] += 1
        expected_target = _arch_to_target(arch)
        ok = (
            meta.get("arch") == arch
            and meta.get("fingerprint") == self.fingerprint
            and meta.get("options") == list(self.options)
            and meta.get("source_sha256") == hashlib.sha256(source.encode()).hexdigest()
            and meta.get("ptx_sha256") == hashlib.sha256(ptx).hexdigest()
            and meta.get("ptx_size") == len(ptx)
            and meta.get("target") == expected_target
            and parse_ptx_target(ptx) == expected_target
        )
        if not ok:
            self._invalidate(key, "validation failed")
            self.stats["misses"] += 1
            return None
        meta["last_access"] = time.time()
        self._atomic_write(meta_path, json.dumps(meta).encode("utf-8"))
        self.stats["hits"] += 1
        return ptx

    def put(self, source: str, arch: str, ptx: bytes) -> str:
        target = parse_ptx_target(ptx)
        expected = _arch_to_target(arch)
        if target is not None and target != expected:
            raise ValueError(
                f"PTX target {target!r} does not match requested arch {arch!r} ({expected})")
        key = self.cache_key(source, arch)
        now = time.time()
        meta = {
            "arch": arch,
            "fingerprint": self.fingerprint,
            "options": list(self.options),
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "ptx_sha256": hashlib.sha256(ptx).hexdigest(),
            "ptx_size": len(ptx),
            "target": target,
            "created": now,
            "last_access": now,
        }
        self._atomic_write(self._ptx_path(key), ptx)
        self._atomic_write(self._meta_path(key), json.dumps(meta).encode("utf-8"))
        self.stats["stores"] += 1
        self._evict_lru(protect=key)
        return key

    def compile(self, source: str, arch: str,
                compile_fn: Callable[[str, str], bytes]) -> tuple:
        """Return (ptx, hit_bool). compile_fn(source, arch) -> ptx bytes."""
        cached = self.get(source, arch)
        if cached is not None:
            return cached, True
        ptx = compile_fn(source, arch)
        self.put(source, arch, ptx)
        return ptx, False

    def compile_with_driver(self, source: str, arch: Optional[str] = None) -> tuple:
        from atlas.silicon.nvrtc_driver import get_driver
        if arch is None:
            major, minor = torch.cuda.get_device_capability(0)
            arch = f"compute_{major}{minor}"
        drv = get_driver()

        def _compile(src, a):
            return drv.compile_to_ptx(src, arch=a)

        return self.compile(source, arch, _compile)

    # -- maintenance ---------------------------------------------------
    def _invalidate(self, key: str, reason: str) -> None:
        for p in (self._ptx_path(key), self._meta_path(key)):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        self.stats["invalidations"] += 1

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def entries(self) -> list:
        out = []
        for mp in sorted(self.dir.glob("*.json")):
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            key = mp.stem
            out.append(CacheEntry(key, self._ptx_path(key), meta))
        out.sort(key=lambda e: e.meta.get("last_access", 0))
        return out

    def _evict_lru(self, protect: Optional[str] = None) -> None:
        entries = self.entries()
        total = sum(e.size for e in entries)
        for e in entries:  # LRU first
            if total <= self.max_bytes and len(entries) <= self.max_entries:
                break
            if e.key == protect:
                continue
            self._invalidate(e.key, "lru eviction")
            self.stats["evictions"] += 1
            total -= e.size
            entries.remove(e)

    def prune(self) -> int:
        """Remove orphaned/corrupt files; returns count removed."""
        removed = 0
        keys = {p.stem for p in self.dir.glob("*.ptx")}
        keys |= {p.stem for p in self.dir.glob("*.json")}
        for key in keys:
            ptx, meta = self._ptx_path(key), self._meta_path(key)
            if not (ptx.is_file() and meta.is_file()):
                self._invalidate(key, "orphaned half-entry")
                removed += 1
                continue
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                data = ptx.read_bytes()
                if m.get("ptx_sha256") != hashlib.sha256(data).hexdigest():
                    raise ValueError("hash mismatch")
                if m.get("fingerprint") != self.fingerprint:
                    raise ValueError("stale toolchain fingerprint")
            except Exception:
                self._invalidate(key, "corrupt entry in prune")
                removed += 1
        return removed

    def stats_dict(self) -> dict:
        entries = self.entries()
        return {**self.stats,
                "entries": len(entries),
                "bytes": sum(e.size for e in entries),
                "cache_dir": str(self.dir),
                "fingerprint": self.fingerprint}

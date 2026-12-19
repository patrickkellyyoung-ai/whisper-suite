"""WHISP-072: Incremental compilation cache & fingerprint invalidator.

Rebuilding an unchanged module is wasted work; rebuilding a changed one
because its cache key ignored a dependency is a wrong binary. This module
keys every cached artifact by a fingerprint over exactly the inputs that
can change its output:

  module name + source SHA-256 + sorted (dependency name, dependency
  fingerprint) pairs + compiler version + build flags + target triple

Because each dependency contributes *its* fingerprint (computed the same
way, recursively), editing a leaf module changes the fingerprint of every
transitive dependent and nothing else - ``plan()`` walks the graph in
topological order and reports hit/miss per module without building
anything, so a driver can skip redundant recompilation of unchanged
modules and rebuild precisely the invalidated cone.

Artifacts are content-addressed files verified by SHA-256 on read: a
corrupted or truncated cache entry is a miss, never a wrong artifact.
The index is one JSON document written atomically (tmp + replace).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

COMPILER_VERSION = "whisper-1.0"
INDEX_NAME = "index.json"


class CacheError(ValueError):
    """Malformed dependency graph (cycle, unknown module) or bad input."""


@dataclass(frozen=True)
class ModuleInput:
    name: str
    source: bytes
    dependencies: Tuple[str, ...] = ()

    @classmethod
    def from_path(cls, name: str, path: Union[str, Path], dependencies: Iterable[str] = ()) -> "ModuleInput":
        return cls(name=name, source=Path(path).read_bytes(), dependencies=tuple(dependencies))


@dataclass(frozen=True)
class BuildStep:
    module: str
    fingerprint: str
    cache_hit: bool
    dependencies: Tuple[str, ...] = ()

    def to_dict(self) -> Dict:
        return {
            "module": self.module,
            "fingerprint": self.fingerprint,
            "cache_hit": self.cache_hit,
            "dependencies": list(self.dependencies),
        }


def fingerprint_module(
    name: str,
    source: bytes,
    dependency_fingerprints: Dict[str, str],
    compiler_version: str = COMPILER_VERSION,
    flags: Sequence[str] = (),
    target: str = "native",
) -> str:
    """Content fingerprint of one module given its inputs and its deps' keys."""
    if not name:
        raise CacheError("module name must be non-empty")
    payload = {
        "module": name,
        "compiler": compiler_version,
        "flags": sorted(flags),
        "target": target,
        "source_sha256": hashlib.sha256(bytes(source)).hexdigest(),
        "dependencies": [
            [dep, dependency_fingerprints[dep]] for dep in sorted(dependency_fingerprints)
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def topological_order(modules: Dict[str, ModuleInput]) -> List[str]:
    """Dependencies-first order; raises CacheError on cycles or unknown deps."""
    order: List[str] = []
    state: Dict[str, int] = {}  # 0=unseen 1=in-stack 2=done

    def visit(name: str, trail: List[str]) -> None:
        mark = state.get(name, 0)
        if mark == 2:
            return
        if mark == 1:
            cycle = " -> ".join(trail + [name])
            raise CacheError(f"dependency cycle: {cycle}")
        module = modules.get(name)
        if module is None:
            raise CacheError(f"unknown module in dependency graph: {name!r}")
        state[name] = 1
        for dep in sorted(module.dependencies):
            if dep not in modules:
                raise CacheError(f"module {name!r} depends on unknown module {dep!r}")
            visit(dep, trail + [name])
        state[name] = 2
        order.append(name)

    for name in sorted(modules):
        visit(name, [])
    return order


class CompilationCache:
    """On-disk content-addressed artifact cache keyed by module fingerprints."""

    def __init__(self, root: Union[str, Path]):
        self.root = Path(root)
        self.artifacts_dir = self.root / "artifacts"
        self.index_path = self.root / INDEX_NAME
        self._lock = threading.RLock()
        self._index: Dict[str, Dict] = {}
        if self.index_path.exists():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(data.get("entries"), dict):
                    self._index = data["entries"]
            except (OSError, json.JSONDecodeError) as exc:
                raise CacheError(f"unreadable cache index {self.index_path}: {exc}") from exc

    # -- persistence ---------------------------------------------------------
    def _save_index(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "entries": self._index}
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.index_path)

    def _artifact_path(self, fingerprint: str) -> Path:
        return self.artifacts_dir / f"{fingerprint}.bin"

    # -- fingerprints & planning ------------------------------------------------
    def fingerprints_for(
        self,
        modules: Dict[str, ModuleInput],
        compiler_version: str = COMPILER_VERSION,
        flags: Sequence[str] = (),
        target: str = "native",
    ) -> Dict[str, str]:
        """Fingerprints for every module, dependencies computed first."""
        result: Dict[str, str] = {}
        for name in topological_order(modules):
            module = modules[name]
            dep_fps = {dep: result[dep] for dep in module.dependencies}
            result[name] = fingerprint_module(
                name, module.source, dep_fps,
                compiler_version=compiler_version, flags=flags, target=target,
            )
        return result

    def plan(
        self,
        modules: Dict[str, ModuleInput],
        compiler_version: str = COMPILER_VERSION,
        flags: Sequence[str] = (),
        target: str = "native",
    ) -> List[BuildStep]:
        """Topological build plan: cache_hit per module, builds nothing."""
        fingerprints = self.fingerprints_for(modules, compiler_version, flags, target)
        steps = []
        for name in topological_order(modules):
            fingerprint = fingerprints[name]
            steps.append(BuildStep(
                module=name,
                fingerprint=fingerprint,
                cache_hit=self.get(fingerprint) is not None,
                dependencies=tuple(sorted(modules[name].dependencies)),
            ))
        return steps

    def changed_modules(
        self,
        modules: Dict[str, ModuleInput],
        previous_fingerprints: Dict[str, str],
        compiler_version: str = COMPILER_VERSION,
        flags: Sequence[str] = (),
        target: str = "native",
    ) -> List[str]:
        """Modules whose fingerprint changed vs a previous run (rebuild set)."""
        current = self.fingerprints_for(modules, compiler_version, flags, target)
        return [name for name in current if previous_fingerprints.get(name) != current[name]]

    # -- artifact store ------------------------------------------------------------
    def get(self, fingerprint: str) -> Optional[bytes]:
        """Artifact bytes for a fingerprint, hash-verified; None on any miss."""
        with self._lock:
            entry = self._index.get(fingerprint)
            if entry is None:
                return None
            path = self._artifact_path(fingerprint)
            if not path.exists():
                return None
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != entry.get("artifact_sha256"):
                return None  # corrupted entry is a miss, never a wrong artifact
            return data

    def put(self, fingerprint: str, artifact: bytes, module: str = "", compiler_version: str = COMPILER_VERSION) -> str:
        """Store an artifact under its fingerprint; returns the artifact path."""
        if not fingerprint:
            raise CacheError("fingerprint must be non-empty")
        with self._lock:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            path = self._artifact_path(fingerprint)
            tmp = path.with_suffix(".bin.tmp")
            tmp.write_bytes(bytes(artifact))
            os.replace(tmp, path)
            self._index[fingerprint] = {
                "module": module,
                "compiler": compiler_version,
                "artifact_sha256": hashlib.sha256(bytes(artifact)).hexdigest(),
                "artifact_size": len(artifact),
                "stored_at": time.time(),
            }
            self._save_index()
            return str(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    import tempfile

    with tempfile.TemporaryDirectory(prefix="whisp072_") as tmp:
        cache = CompilationCache(Path(tmp) / "cache")
        modules = {
            "core": ModuleInput("core", b"pub fn core() {}\n"),
            "lib": ModuleInput("lib", b"pub fn lib() { core() }\n", ("core",)),
            "app": ModuleInput("app", b"pub fn main() { lib() }\n", ("lib",)),
            "unrelated": ModuleInput("unrelated", b"pub fn u() {}\n"),
        }
        first_plan = cache.plan(modules)
        check("cold rebuild: every module is a miss", all(not s.cache_hit for s in first_plan))
        check("plan is topological (deps first)",
              [s.module for s in first_plan][:1] == ["core"] or
              [s.module for s in first_plan].index("core") < [s.module for s in first_plan].index("app"))

        for step in first_plan:
            cache.put(step.fingerprint, f"artifact:{step.module}".encode(), module=step.module)

        second_plan = cache.plan(modules)
        check("clean rebuild: every module is a hit", all(s.cache_hit for s in second_plan))
        check("fingerprints are stable across plans",
              [s.fingerprint for s in first_plan] == [s.fingerprint for s in second_plan])

        previous = {s.module: s.fingerprint for s in first_plan}
        edited = dict(modules)
        edited["core"] = ModuleInput("core", b"pub fn core() { /* edited */ }\n")
        rebuilt = cache.changed_modules(edited, previous)
        check("editing a leaf invalidates its dependent cone only",
              sorted(rebuilt) == ["app", "core", "lib"])
        check("unrelated module stays cached", "unrelated" not in rebuilt)
        edited_plan = {s.module: s for s in cache.plan(edited)}
        check("unrelated module still hits after leaf edit", edited_plan["unrelated"].cache_hit)
        check("edited leaf misses", not edited_plan["core"].cache_hit)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"WHISP072_CACHE_FAIL {failed}/{len(checks)}")
        return 1
    print(f"WHISP072_CACHE_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""WHISP2-074 tests for cache identity, integrity, atomicity, and reuse."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import shutil
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "whisper_lang" / "selfhost" / "inc_cache.wh"
TOKEN = "WHISP2_074_R2_OK"


def _load_cache_module():
    name = "whisper_inc_cache_test_module"
    loader = importlib.machinery.SourceFileLoader(name, str(SOURCE))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


def _cache_dir() -> Path:
    path = ROOT / "state" / "qa" / f"inc-cache-test-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def test_exact_source_and_compiler_identity_produce_a_reusable_entry():
    mod = _load_cache_module()
    directory = _cache_dir()
    try:
        cache = mod.IncrementalCompileCache(directory)
        source = "let a = 17\nlet b = 25\nlet c = a * b\nprint(c)\n"
        cold = cache.compile("math_module", source)
        warm = cache.compile("math_module", source)
        assert cold.output == mod.compile_program(source)
        assert cold.cache_key == warm.cache_key
        assert not cold.hit and warm.hit
        assert cold.source_sha256 and cold.compiler_sha256
        stats = cache.stats()
        assert stats["schema"] == "WHCACHE/1" and stats["entries"] == 1
        assert stats["cache_bytes"] > 0 and stats["hits"] == 1 and stats["misses"] == 1
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_source_and_module_changes_cannot_alias_cached_artifacts():
    mod = _load_cache_module()
    directory = _cache_dir()
    try:
        cache = mod.IncrementalCompileCache(directory)
        original = cache.compile("alpha", "let n = 4\nprint(n)\n")
        changed_source = cache.compile("alpha", "let n = 5\nprint(n)\n")
        changed_module = cache.compile("beta", "let n = 4\nprint(n)\n")
        assert len({original.cache_key, changed_source.cache_key, changed_module.cache_key}) == 3
        assert cache.stats()["entries"] == 3
        assert all(not result.hit for result in (original, changed_source, changed_module))
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_corrupt_entry_is_a_miss_and_rewritten_with_verified_output():
    mod = _load_cache_module()
    directory = _cache_dir()
    try:
        cache = mod.IncrementalCompileCache(directory)
        source = "let x = 12\nprint(x)\n"
        initial = cache.compile("recover", source)
        entry = directory / f"{initial.cache_key}.json"
        entry.write_text('{"schema":"WHCACHE/1","output":"forged"}', encoding="utf-8")
        recovered = cache.compile("recover", source)
        warm = cache.compile("recover", source)
        assert not recovered.hit and warm.hit
        assert recovered.output == initial.output == warm.output
        assert cache.stats()["entries"] == 1
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_compiler_implementation_fingerprint_invalidates_prior_artifacts():
    mod = _load_cache_module()
    directory = _cache_dir()

    def revised_compiler(source: str) -> str:
        return mod.compile_program(source) + "# compiler revision\n"

    try:
        source = "let x = 3\nprint(x)\n"
        first = mod.IncrementalCompileCache(directory).compile("build", source)
        revised = mod.IncrementalCompileCache(directory, revised_compiler).compile("build", source)
        assert first.cache_key != revised.cache_key
        assert first.compiler_sha256 != revised.compiler_sha256
        assert first.output != revised.output and not revised.hit
        assert len(list(directory.glob("*.json"))) == 2
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_concurrent_same_module_compiles_once_and_publishes_one_atomic_record():
    mod = _load_cache_module()
    directory = _cache_dir()
    calls = 0
    calls_lock = threading.Lock()

    def slow_compiler(source: str) -> str:
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.03)
        return mod.compile_program(source)

    try:
        cache = mod.IncrementalCompileCache(directory, compiler=slow_compiler)
        source = "let a = 6\nlet b = 7\nlet c = a * b\nprint(c)\n"
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: cache.compile("parallel", source), range(8)))
        assert calls == 1
        assert sum(not item.hit for item in results) == 1
        assert all(item.output == results[0].output for item in results)
        assert cache.stats()["entries"] == 1
        assert not list(directory.glob("*.tmp"))
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@pytest.mark.parametrize("module,source", [("../escape", "let a = 1\n"),
                                             ("", "let a = 1\n"),
                                             ("valid", "   ")])
def test_rejects_invalid_module_identity_and_empty_source(module, source):
    mod = _load_cache_module()
    directory = _cache_dir()
    try:
        cache = mod.IncrementalCompileCache(directory)
        with pytest.raises(mod.CacheError):
            cache.compile(module, source)
        assert not list(directory.iterdir())
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print(TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())

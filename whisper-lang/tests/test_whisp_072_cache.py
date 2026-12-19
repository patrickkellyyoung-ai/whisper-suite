"""WHISP-072 acceptance tests: incremental compilation cache.

Acceptance: "proves cache hit on clean rebuild and invalidation on edit."
"""

import pytest

from whisper_lang.codegen.cache import (
    CacheError,
    CompilationCache,
    ModuleInput,
    fingerprint_module,
    topological_order,
)


def _modules(core_source=b"pub fn core() {}\n"):
    return {
        "core": ModuleInput("core", core_source),
        "lib": ModuleInput("lib", b"pub fn lib() { core() }\n", ("core",)),
        "app": ModuleInput("app", b"pub fn main() { lib() }\n", ("lib",)),
        "unrelated": ModuleInput("unrelated", b"pub fn u() {}\n"),
    }


def _build_all(cache, modules):
    steps = cache.plan(modules)
    for step in steps:
        cache.put(step.fingerprint, f"obj:{step.module}".encode(), module=step.module)
    return steps


def test_clean_rebuild_hits_everything(tmp_path):
    cache = CompilationCache(tmp_path / "cache")
    modules = _modules()
    _build_all(cache, modules)
    plan = cache.plan(modules)
    assert plan and all(s.cache_hit for s in plan)
    assert [s.module for s in plan].index("core") < [s.module for s in plan].index("app")


def test_cold_cache_misses_everything(tmp_path):
    cache = CompilationCache(tmp_path / "cache")
    plan = cache.plan(_modules())
    assert plan and not any(s.cache_hit for s in plan)


def test_edit_leaf_invalidates_dependent_cone_only(tmp_path):
    cache = CompilationCache(tmp_path / "cache")
    modules = _modules()
    _build_all(cache, modules)
    previous = cache.fingerprints_for(modules)

    edited = _modules(core_source=b"pub fn core() { /* v2 */ }\n")
    rebuilt = cache.changed_modules(edited, previous)
    assert sorted(rebuilt) == ["app", "core", "lib"]

    plan = {s.module: s for s in cache.plan(edited)}
    assert not plan["core"].cache_hit
    assert not plan["lib"].cache_hit
    assert not plan["app"].cache_hit
    assert plan["unrelated"].cache_hit, "unrelated module must stay cached"


def test_edit_middle_module_invalidates_its_dependents_only(tmp_path):
    cache = CompilationCache(tmp_path / "cache")
    modules = _modules()
    _build_all(cache, modules)
    previous = cache.fingerprints_for(modules)
    edited = dict(modules)
    edited["lib"] = ModuleInput("lib", b"pub fn lib() { core(); /*v2*/ }\n", ("core",))
    assert sorted(cache.changed_modules(edited, previous)) == ["app", "lib"]
    assert "core" not in cache.changed_modules(edited, previous)


def test_flag_or_target_change_invalidates(tmp_path):
    cache = CompilationCache(tmp_path / "cache")
    modules = _modules()
    _build_all(cache, modules)
    with_flags = cache.plan(modules, flags=("--opt=2",))
    assert not any(s.cache_hit for s in with_flags)
    other_target = cache.plan(modules, target="wasm")
    assert not any(s.cache_hit for s in other_target)


def test_fingerprint_depends_on_dep_fingerprints_not_names_only():
    fp_a = fingerprint_module("m", b"src", {"d": "a" * 64})
    fp_b = fingerprint_module("m", b"src", {"d": "b" * 64})
    fp_c = fingerprint_module("m", b"src", {})
    assert fp_a != fp_b and fp_a != fp_c
    # Deterministic and order-independent in deps.
    assert fingerprint_module("m", b"src", {"d": "a" * 64}) == fp_a
    assert fingerprint_module("m", b"src", {"d": "a" * 64}, flags=[]) == fp_a


def test_corrupted_artifact_is_a_miss_not_wrong_bytes(tmp_path):
    cache = CompilationCache(tmp_path / "cache")
    modules = _modules()
    steps = _build_all(cache, modules)
    core_fp = {s.module: s.fingerprint for s in steps}["core"]
    artifact = cache.root / "artifacts" / f"{core_fp}.bin"
    data = bytearray(artifact.read_bytes())
    data[0] ^= 0xFF
    artifact.write_bytes(bytes(data))
    assert cache.get(core_fp) is None
    plan = {s.module: s for s in cache.plan(modules)}
    assert not plan["core"].cache_hit


def test_missing_artifact_file_is_a_miss(tmp_path):
    cache = CompilationCache(tmp_path / "cache")
    modules = _modules()
    _build_all(cache, modules)
    plan = cache.plan(modules)
    core_fp = {s.module: s.fingerprint for s in plan}["core"]
    (cache.root / "artifacts" / f"{core_fp}.bin").unlink()
    assert cache.get(core_fp) is None


def test_cache_persists_across_instances(tmp_path):
    root = tmp_path / "cache"
    modules = _modules()
    _build_all(CompilationCache(root), modules)
    reopened = CompilationCache(root)
    assert all(s.cache_hit for s in reopened.plan(modules))
    assert reopened.get(reopened.plan(modules)[0].fingerprint) is not None


def test_cycles_and_unknown_deps_rejected():
    cyclic = {
        "a": ModuleInput("a", b"a", ("b",)),
        "b": ModuleInput("b", b"b", ("a",)),
    }
    with pytest.raises(CacheError, match="cycle"):
        topological_order(cyclic)
    with pytest.raises(CacheError, match="unknown"):
        topological_order({"a": ModuleInput("a", b"a", ("ghost",))})


def test_artifact_round_trip_and_index(tmp_path):
    cache = CompilationCache(tmp_path / "cache")
    fp = fingerprint_module("m", b"src", {})
    path = cache.put(fp, b"compiled-bytes", module="m")
    assert cache.get(fp) == b"compiled-bytes"
    assert cache.get("0" * 64) is None
    import json

    index = json.loads((tmp_path / "cache" / "index.json").read_text(encoding="utf-8"))
    assert index["entries"][fp]["module"] == "m"
    assert path.endswith(f"{fp}.bin")

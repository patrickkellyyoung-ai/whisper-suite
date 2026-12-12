"""Real tests for the pluggable ArchitectureRegistry (ATLAS-079).

Acceptance: a minimal dummy architecture registers and validates cleanly,
checked both with an in-memory source and with the real golden GGUF fixture
read through the real ``GgufTensorSource``. Around that: id canonicalization,
plugin-contract rejection, duplicate/alias/replace rules, atomic registration,
error behaviour, a real multi-thread race, and evidence that plugging in an
architecture does not touch the core runtime (a fresh interpreter importing
the registry loads only ``atlas.errors`` and ``atlas.interfaces`` beside it).

Run: ``python tests/test_arch_registry_atlas079.py`` (prints the pass token)
or ``python -m pytest tests/test_arch_registry_atlas079.py``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.registry import (  # noqa: E402
    ArchitectureRegistry,
    DuplicateArchitectureError,
    InvalidArchitectureError,
    canonical_arch_id,
    default_registry,
    detect_arch_id,
)
from atlas.errors import AtlasError, UnsupportedArchError  # noqa: E402
from atlas.interfaces import (  # noqa: E402
    CompatibilityLevel,
    CompatibilityReport,
    ModelArchitecture,
    TensorInfo,
    TensorSource,
)
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

GOLDEN_GGUF = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"


# --- test doubles: real subclasses of the real ABCs --------------------------

class NamedArch(ModelArchitecture):
    """A minimal architecture: valid when every required tensor is present."""

    def __init__(self, name: str, tensors: Optional[List[str]] = None) -> None:
        self._name = name
        self._tensors = list(tensors) if tensors is not None else ["embed.weight", "out.weight"]

    def arch_name(self) -> str:
        return self._name

    def required_tensors(self, config: dict) -> List[str]:
        return list(self._tensors)

    def validate(self, source: TensorSource) -> CompatibilityReport:
        have = {t.name for t in source.list_tensors()}
        missing = [n for n in self.required_tensors({}) if n not in have]
        return CompatibilityReport(
            format_name=source.format_name(),
            architecture=None if missing else self._name.strip().lower(),
            level=CompatibilityLevel.PARSED if missing else CompatibilityLevel.TENSORS_SUPPORTED,
            supported=not missing,
            reasons=[f"missing {n}" for n in missing],
        )


class MemSource(TensorSource):
    def __init__(self, names: List[str], metadata: Optional[dict] = None) -> None:
        self._names, self._meta = names, dict(metadata or {})

    def format_name(self) -> str:
        return "mem"

    def metadata(self) -> dict:
        return dict(self._meta)

    def list_tensors(self) -> List[TensorInfo]:
        return [TensorInfo(n, (1,), "F32", 0, 4, "mem") for n in self._names]

    def read_tensor_view(self, name: str) -> memoryview:
        return memoryview(b"\x00\x00\x00\x00")

    def close(self):
        self._closed = True


def _snapshot(reg: ArchitectureRegistry):
    return reg.ids(), reg.aliases()


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__}")


# --- acceptance: a minimal dummy architecture registers and validates cleanly -

def test_minimal_dummy_architecture_registers_and_validates_cleanly():
    reg = ArchitectureRegistry()
    arch_id = reg.register(NamedArch("dummy-test"), sample_config={})
    assert arch_id == "dummy-test" and reg.ids() == ["dummy-test"] and len(reg) == 1
    report = reg.validate_source(MemSource(["embed.weight", "out.weight"], {"general.architecture": "dummy-test"}))
    assert report.supported and report.architecture == "dummy-test"
    assert report.level is CompatibilityLevel.TENSORS_SUPPORTED and report.reasons == []


def test_incomplete_source_is_reported_unsupported_with_the_missing_tensor():
    reg = ArchitectureRegistry()
    reg.register(NamedArch("dummy-test"))
    report = reg.validate_source(MemSource(["embed.weight"], {"general.architecture": "dummy-test"}))
    assert not report.supported and report.architecture is None
    assert report.reasons == ["missing out.weight"] and report.level is CompatibilityLevel.PARSED


def test_real_golden_gguf_is_detected_and_validated_by_a_registered_plugin():
    reg = ArchitectureRegistry()
    llama = NamedArch("llama", ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"])
    reg.register(llama, aliases=["LlamaForCausalLM"])
    with GgufTensorSource(GOLDEN_GGUF) as src:
        assert detect_arch_id(src.metadata()) == "llama"  # from real general.architecture
        report = reg.validate_source(src)
        assert report.supported and report.format_name == "gguf" and report.architecture == "llama"
        assert reg.validate_source(src, arch_id="llamaforcausallm").supported  # explicit id via alias
    wrong = ArchitectureRegistry()
    wrong.register(NamedArch("llama", ["token_embd.weight"]))  # llama.cpp-style name the fixture lacks
    with GgufTensorSource(GOLDEN_GGUF) as src:
        report = wrong.validate_source(src)
        assert not report.supported and report.reasons == ["missing token_embd.weight"]


# --- canonical ids -----------------------------------------------------------

def test_canonical_arch_id_normalizes_case_and_whitespace():
    assert canonical_arch_id("  LLaMA ") == canonical_arch_id("llama") == "llama"
    assert canonical_arch_id("Qwen2") == "qwen2"
    assert canonical_arch_id("gpt-neox") == "gpt-neox" and canonical_arch_id("a_b.c-1") == "a_b.c-1"


def test_invalid_ids_are_rejected_with_a_clear_error():
    for bad in ("", "   ", "has space", "../etc", "-leading", "_x", "café", "a/b", "a\nb", None, 7, b"llama", ["llama"]):
        exc = _raises(InvalidArchitectureError, canonical_arch_id, bad)
        assert isinstance(exc, AtlasError) and exc.code == "ARCH_REGISTRY" and exc.subsystem == "ARCH", bad


def test_lookup_is_case_space_and_alias_tolerant():
    reg = ArchitectureRegistry()
    plugin = NamedArch("Qwen2")
    reg.register(plugin, aliases=["Qwen2ForCausalLM"])
    for spelling in ("qwen2", " QWEN2 ", "Qwen2", "qwen2forcausallm", "QWEN2FORCAUSALLM"):
        assert reg.get(spelling) is plugin and spelling in reg
    assert reg.resolve_id("Qwen2ForCausalLM") == "qwen2"
    assert reg.aliases() == {"qwen2forcausallm": "qwen2"}


def test_project_supported_architecture_names_are_already_canonical_ids():
    from atlas.sources.arch_normalize import SUPPORTED_ARCHITECTURES
    for arch in SUPPORTED_ARCHITECTURES.values():
        assert canonical_arch_id(arch) == arch


# --- the plugin contract -----------------------------------------------------

def test_class_instead_of_instance_and_non_plugins_are_rejected():
    reg = ArchitectureRegistry()
    assert "instance" in _raises(InvalidArchitectureError, reg.register, NamedArch).message
    for junk in (object(), "llama", 5, None, {"arch_name": "x"}):
        _raises(InvalidArchitectureError, reg.register, junk)
    assert len(reg) == 0


def test_plugin_with_a_bad_arch_name_is_rejected():
    reg = ArchitectureRegistry()
    for bad in ("", "has space", None, 3):
        _raises(InvalidArchitectureError, reg.register, NamedArch(bad))
    assert len(reg) == 0


def test_sample_config_enforces_the_required_tensors_contract():
    class Returns(NamedArch):
        def __init__(self, value: Any) -> None:
            super().__init__("contract-test")
            self._value = value

        def required_tensors(self, config: dict) -> Any:
            return self._value

    reg = ArchitectureRegistry()
    for bad in (("a", "b"), "ab", None, ["a", ""], ["a", 3], ["a", "a"]):
        _raises(InvalidArchitectureError, reg.register, Returns(bad), sample_config={})
    assert len(reg) == 0
    assert reg.register(Returns(["a", "b"]), sample_config={}) == "contract-test"  # a good one passes
    seen = {}

    class Spy(NamedArch):
        def required_tensors(self, config: dict) -> List[str]:
            seen.update(config)
            return ["x"]

    reg.register(Spy("spy"), sample_config={"num_hidden_layers": 2})
    assert seen == {"num_hidden_layers": 2}  # the sample config really reaches the plugin


# --- duplicates, replace, aliases, atomicity ---------------------------------

def test_duplicate_id_is_rejected_and_leaves_the_original_in_place():
    reg = ArchitectureRegistry()
    first, second = NamedArch("llama"), NamedArch("LLAMA")
    reg.register(first)
    exc = _raises(DuplicateArchitectureError, reg.register, second)
    assert "replace=True" in exc.cause
    assert reg.get("llama") is first and len(reg) == 1


def test_replace_swaps_the_plugin_and_drops_its_old_aliases():
    reg = ArchitectureRegistry()
    old, new = NamedArch("llama"), NamedArch("llama")
    reg.register(old, aliases=["old-alias"])
    assert reg.register(new, aliases=["new-alias"], replace=True) == "llama"
    assert reg.get("llama") is new and reg.get("new-alias") is new
    assert "old-alias" not in reg and reg.aliases() == {"new-alias": "llama"}


def test_alias_collisions_are_rejected():
    reg = ArchitectureRegistry()
    reg.register(NamedArch("llama"), aliases=["l"])
    _raises(DuplicateArchitectureError, reg.register, NamedArch("qwen2"), aliases=["llama"])  # alias == other id
    _raises(DuplicateArchitectureError, reg.register, NamedArch("qwen2"), aliases=["L"])      # alias == other alias
    _raises(DuplicateArchitectureError, reg.register, NamedArch("l"))                          # id == existing alias
    assert "qwen2" not in reg and reg.ids() == ["llama"]


def test_string_aliases_and_self_or_repeated_aliases_are_handled():
    reg = ArchitectureRegistry()
    _raises(InvalidArchitectureError, reg.register, NamedArch("x1"), aliases="not-a-list")
    assert reg.register(NamedArch("x1"), aliases=["x1", "alt", "ALT"]) == "x1"
    assert reg.aliases() == {"alt": "x1"}  # self-alias ignored, repeat collapsed
    _raises(InvalidArchitectureError, reg.register, NamedArch("x2"), aliases=["bad alias"])


def test_failed_registration_changes_nothing_atomic():
    reg = ArchitectureRegistry()
    reg.register(NamedArch("llama"), aliases=["l"])
    before = _snapshot(reg)
    _raises(DuplicateArchitectureError, reg.register, NamedArch("brand-new"), aliases=["fine", "l"])  # 2nd alias collides
    assert _snapshot(reg) == before and "brand-new" not in reg and "fine" not in reg
    _raises(InvalidArchitectureError, reg.register, NamedArch("another"), aliases=["ok-alias", "no good"])
    assert _snapshot(reg) == before and "ok-alias" not in reg

    class BadTensors(NamedArch):
        def required_tensors(self, config: dict) -> Any:
            return "not-a-list"

    # a contract failure found by sample_config must also leave nothing behind (aliases included)
    _raises(InvalidArchitectureError, reg.register, BadTensors("c"), aliases=["c-alias"], sample_config={})
    assert _snapshot(reg) == before and "c" not in reg and "c-alias" not in reg


def test_unregister_removes_the_plugin_and_every_alias():
    reg = ArchitectureRegistry()
    plugin = NamedArch("llama")
    reg.register(plugin, aliases=["l1", "l2"])
    reg.register(NamedArch("qwen2"), aliases=["q"])
    assert reg.unregister("L1") is plugin  # by alias
    assert reg.ids() == ["qwen2"] and reg.aliases() == {"q": "qwen2"}
    _raises(UnsupportedArchError, reg.unregister, "llama")
    assert reg.register(NamedArch("llama")) == "llama"  # the id is free to reuse


# --- lookup errors -----------------------------------------------------------

def test_unknown_lookups_raise_unsupported_arch_and_list_what_is_known():
    reg = ArchitectureRegistry()
    exc = _raises(UnsupportedArchError, reg.get, "mamba")
    assert exc.code == "UNSUPPORTED_ARCH" and "none registered" in exc.cause
    reg.register(NamedArch("llama"))
    reg.register(NamedArch("qwen2"))
    exc = _raises(UnsupportedArchError, reg.get, "mamba")
    assert "'mamba'" in exc.cause and "llama, qwen2" in exc.cause
    for junk in (None, 123, "", "bad id!", ["llama"]):  # never a crash or a stray exception type
        _raises(UnsupportedArchError, reg.get, junk)
        assert reg.find(junk) is None and junk not in reg


def test_validate_source_errors_are_specific():
    reg = ArchitectureRegistry()
    reg.register(NamedArch("llama"))
    no_arch = MemSource(["embed.weight"], {})
    assert "no architecture found" in _raises(UnsupportedArchError, reg.validate_source, no_arch).cause
    unknown = MemSource(["x"], {"general.architecture": "mamba"})
    assert "'mamba'" in _raises(UnsupportedArchError, reg.validate_source, unknown).cause

    class BadReport(NamedArch):
        def validate(self, source: TensorSource) -> Any:
            return {"supported": True}  # not a CompatibilityReport

    reg.register(BadReport("badreport"))
    exc = _raises(InvalidArchitectureError, reg.validate_source, MemSource([], {}), arch_id="badreport")
    assert "CompatibilityReport" in exc.message


def test_detect_arch_id_prefers_gguf_key_then_hf_keys_and_ignores_junk():
    assert detect_arch_id({"general.architecture": "LLaMA", "model_type": "qwen2"}) == "llama"
    assert detect_arch_id({"model_type": "Qwen2"}) == "qwen2"
    assert detect_arch_id({"architecture": "gpt-neox"}) == "gpt-neox"
    assert detect_arch_id({"general.architecture": "bad id", "model_type": "qwen2"}) == "qwen2"  # bad one skipped
    assert detect_arch_id({"general.architecture": 5}) is None and detect_arch_id({}) is None
    assert detect_arch_id(None) is None  # type: ignore[arg-type]


# --- decorator, views, default registry --------------------------------------

def test_plugin_decorator_registers_an_instance_and_returns_the_class():
    reg = ArchitectureRegistry()

    @reg.plugin
    class Alpha(NamedArch):
        def __init__(self) -> None:
            super().__init__("alpha")

    @reg.plugin(aliases=["b"])
    class Beta(NamedArch):
        def __init__(self) -> None:
            super().__init__("beta")

    assert isinstance(Alpha(), ModelArchitecture)  # decorator handed the class back
    assert reg.ids() == ["alpha", "beta"] and isinstance(reg.get("b"), Beta)
    _raises(InvalidArchitectureError, reg.plugin, int)  # not a ModelArchitecture subclass
    assert reg.ids() == ["alpha", "beta"]


def test_ids_and_aliases_are_copies_and_container_protocol_works():
    reg = ArchitectureRegistry()
    reg.register(NamedArch("b-arch"), aliases=["bb"])
    reg.register(NamedArch("a-arch"))
    ids, aliases = reg.ids(), reg.aliases()
    ids.append("hacked")
    aliases["zz"] = "a-arch"
    assert reg.ids() == ["a-arch", "b-arch"] and reg.aliases() == {"bb": "b-arch"}
    assert list(reg) == ["a-arch", "b-arch"] and len(reg) == 2


def test_default_registry_is_a_shared_singleton():
    assert default_registry() is default_registry()
    assert isinstance(default_registry(), ArchitectureRegistry)


# --- concurrency: a real thread race -----------------------------------------

def test_threads_registering_distinct_ids_all_land():
    reg = ArchitectureRegistry()
    errors: List[BaseException] = []

    def work(i: int) -> None:
        try:
            reg.register(NamedArch(f"arch-{i}"), aliases=[f"alias-{i}"])
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(32)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(reg) == 32 and len(reg.aliases()) == 32
    assert all(reg.get(f"alias-{i}") is reg.get(f"arch-{i}") for i in range(32))


def test_threads_racing_for_one_id_exactly_one_wins():
    reg = ArchitectureRegistry()
    barrier = threading.Barrier(24)
    wins: List[NamedArch] = []
    losses: List[BaseException] = []

    def work() -> None:
        plugin = NamedArch("contested")
        barrier.wait()
        try:
            reg.register(plugin)
            wins.append(plugin)
        except DuplicateArchitectureError as exc:
            losses.append(exc)

    threads = [threading.Thread(target=work) for _ in range(24)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(wins) == 1 and len(losses) == 23
    assert reg.get("contested") is wins[0] and len(reg) == 1


# --- "without modifying core runtime" -----------------------------------------

def _tree_hashes() -> dict:
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "atlas").rglob("*.py"))}


def test_registering_a_plugin_modifies_no_source_file():
    before = _tree_hashes()
    reg = ArchitectureRegistry()
    reg.register(NamedArch("plugged-in"), aliases=["pi"])
    reg.validate_source(MemSource(["embed.weight", "out.weight"], {"general.architecture": "plugged-in"}))
    reg.unregister("plugged-in")
    assert _tree_hashes() == before


def test_importing_the_registry_loads_only_errors_and_interfaces_in_a_fresh_interpreter():
    code = (
        "import sys, json; sys.path.insert(0, %r)\n"
        "import atlas.arch.registry as r\n"
        "heavy = [m for m in ('torch', 'numpy', 'atlas.engine', 'atlas.backends', 'atlas.sources') if m in sys.modules]\n"
        "print(json.dumps({'atlas': sorted(m for m in sys.modules if m == 'atlas' or m.startswith('atlas.')),\n"
        "                  'heavy': heavy, 'default_len': len(r.default_registry())}))\n"
    ) % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60, check=True)
    info = json.loads(out.stdout.strip().splitlines()[-1])
    assert set(info["atlas"]) == {"atlas", "atlas.arch", "atlas.arch.registry", "atlas.errors", "atlas.interfaces"}, info
    assert info["heavy"] == [], info
    assert info["default_len"] == 0  # a fresh default registry starts empty


# --- runner -----------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed: List[str] = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
    if failed:
        print(f"ATLAS-079 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-079 PASS: {len(tests)}/{len(tests)} architecture registry tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

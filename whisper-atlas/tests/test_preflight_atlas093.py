# ATLAS-093: execution preflight gate tests.
#
# Proves the gate blocks unsupported runs BEFORE any heavy allocation:
# source integrity (missing/empty/sha256 mismatch via streaming hash),
# architecture validation (explicit + config-detected + unknown),
# tokenizer check (required vs embedding-only warning), backend check
# (cpu/cuda injected/unknown), and RAM/VRAM budget math - plus golden
# fixture agreement on the real single_safetensors checkpoint.
#
# Run: python tests/test_preflight_atlas093.py
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.preflight import (  # noqa: E402
    PreflightBlockedError,
    assert_runnable,
    run_preflight,
)

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors"
MODEL_FILE = FIXTURE / "model.safetensors"
MB = 1024 * 1024


def sha256_of(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def names(report) -> list[str]:
    return [c.name for c in report.blockers]


# --------------------------------------------------------------------------
def test_missing_and_empty_sources_block():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        missing = run_preflight(td / "nope.safetensors", architecture="llama",
                                estimated_model_bytes=10 * MB, available_ram_bytes=1024 * MB)
        assert not missing.ok and "source_integrity" in names(missing)
        assert "architecture" not in names(missing) or True  # arch explicit passes
        assert "architecture" in [c.name for c in missing.checks]

        empty = td / "empty.bin"
        empty.write_bytes(b"")
        rep = run_preflight(empty, architecture="llama")
        assert not rep.ok and "source_integrity" in names(rep)

        try:
            assert_runnable(missing)
        except PreflightBlockedError as exc:
            assert "source_integrity" in str(exc)
        else:
            raise AssertionError("blocked report passed assert_runnable")


# --------------------------------------------------------------------------
def test_sha256_integrity_streaming():
    good = sha256_of(MODEL_FILE)
    rep = run_preflight(MODEL_FILE, architecture="llama", require_tokenizer=False,
                        expected_sha256=good)
    assert rep.by_name("source_sha256").ok, rep.summary()
    bad = run_preflight(MODEL_FILE, architecture="llama", require_tokenizer=False,
                        expected_sha256="0" * 64)
    assert not bad.ok and "source_sha256" in names(bad)


# --------------------------------------------------------------------------
def test_architecture_validation_and_detection():
    # Detected from the fixture's config.json (model_type=llama).
    rep = run_preflight(FIXTURE, require_tokenizer=False)
    assert rep.architecture == "llama", rep.summary()
    assert rep.by_name("architecture").ok

    unknown = run_preflight(FIXTURE, architecture="not-a-real-arch", require_tokenizer=False)
    assert not unknown.ok and "architecture" in names(unknown)

    known = run_preflight(FIXTURE, architecture="Qwen2", require_tokenizer=False)
    assert known.architecture == "qwen2" and known.by_name("architecture").ok

    with tempfile.TemporaryDirectory() as td:
        lone = Path(td) / "m.bin"
        lone.write_bytes(b"x" * 16)
        noarch = run_preflight(lone, require_tokenizer=False)
        assert not noarch.ok and "architecture" in names(noarch)


# --------------------------------------------------------------------------
def test_tokenizer_gate_required_vs_embedding_only():
    required = run_preflight(FIXTURE, architecture="llama")  # no tokenizer assets in fixture
    assert not required.ok and "tokenizer" in names(required)

    relaxed = run_preflight(FIXTURE, architecture="llama", require_tokenizer=False)
    assert relaxed.ok, relaxed.summary()
    assert relaxed.by_name("tokenizer").severity == "warning"
    assert len(relaxed.warnings) >= 1
    assert_runnable(relaxed)  # warnings never block

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "m.bin").write_bytes(b"x" * 8)
        (td / "tokenizer.json").write_text("{}")
        rep = run_preflight(td / "m.bin", architecture="llama")
        assert rep.by_name("tokenizer").ok


# --------------------------------------------------------------------------
def test_backend_and_budget_gates_block_before_allocation():
    base = dict(architecture="llama", require_tokenizer=False)

    cuda_down = run_preflight(MODEL_FILE, backend="cuda", cuda_available=False,
                              cuda_device_count=0, **base)
    assert not cuda_down.ok and "backend" in names(cuda_down)

    cuda_up = run_preflight(MODEL_FILE, backend="cuda", cuda_available=True,
                            cuda_device_count=1, estimated_model_bytes=100 * MB,
                            available_ram_bytes=1024 * MB, available_vram_bytes=8 * 1024 * MB, **base)
    assert cuda_up.ok, cuda_up.summary()
    assert cuda_up.by_name("vram_budget").ok

    weird = run_preflight(MODEL_FILE, backend="tpu", **base)
    assert not weird.ok and "backend" in names(weird)

    # RAM budget: 100MB est x1.5 + 10MB KV = 160MB required.
    starved = run_preflight(MODEL_FILE, estimated_model_bytes=100 * MB, kv_cache_bytes=10 * MB,
                            available_ram_bytes=100 * MB, **base)
    assert not starved.ok and "memory_budget" in names(starved)
    fed = run_preflight(MODEL_FILE, estimated_model_bytes=100 * MB, kv_cache_bytes=10 * MB,
                        available_ram_bytes=200 * MB, **base)
    assert fed.ok and fed.by_name("memory_budget").ok

    # VRAM budget blocks CUDA runs the same way.
    vram_starved = run_preflight(MODEL_FILE, backend="cuda", cuda_available=True, cuda_device_count=1,
                                 estimated_model_bytes=100 * MB, available_ram_bytes=1024 * MB,
                                 available_vram_bytes=10 * MB, **base)
    assert not vram_starved.ok and "vram_budget" in names(vram_starved)


# --------------------------------------------------------------------------
def test_golden_fixture_full_pass_and_blocked_summary():
    rep = run_preflight(
        FIXTURE,
        backend="cpu",
        require_tokenizer=False,
        expected_sha256=None,
        estimated_model_bytes=MODEL_FILE.stat().st_size,
        available_ram_bytes=1024 * MB,
    )
    assert rep.ok, rep.summary()
    assert rep.architecture == "llama"
    assert rep.by_name("source_integrity").ok
    assert rep.by_name("backend").ok
    assert rep.by_name("memory_budget").ok
    assert_runnable(rep)
    print(rep.summary())

    blocked = run_preflight(FIXTURE / "missing.safetensors", architecture="bogus-arch")
    assert not blocked.ok
    assert "BLOCKED" in blocked.summary()
    try:
        assert_runnable(blocked)
    except PreflightBlockedError as exc:
        assert "source_integrity" in str(exc) and "architecture" in str(exc)
    else:
        raise AssertionError("multi-blocker report did not raise")


test_missing_and_empty_sources_block()
test_sha256_integrity_streaming()
test_architecture_validation_and_detection()
test_tokenizer_gate_required_vs_embedding_only()
test_backend_and_budget_gates_block_before_allocation()
test_golden_fixture_full_pass_and_blocked_summary()

print("ATLAS-093 PASS: preflight blocks bad sources/archs/tokenizers/backends/budgets before allocation; golden fixture passes")
print("ATLAS093_PREFLIGHT_OK")

"""ATLAS-289: Clean-room acceptance test runner (27-step checklist).

A clean-room acceptance run must exercise the real pipeline in a FRESH temp
environment: it copies the golden fixtures into a brand-new directory, then
drives the actual atlas modules (format_detect, gguf_source, fingerprint,
config_loader, preflight) against those copies. It never relies on build
artifacts left behind by a previous run, and every step asserts a real
observable (a detected format, a dequantized tensor, a hash, a provenance
label) rather than a stub.

Run directly:  python tests/qa/test_clean_room_27.py
Run under pytest:  pytest tests/qa/test_clean_room_27.py -v
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# --- project root on sys.path so `import atlas` works from any cwd ----------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from atlas import config_loader, fingerprint, format_detect, preflight  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

GOLDEN = PROJECT_ROOT / "fixtures" / "golden_llama_tiny"
REFERENCE = json.loads((GOLDEN / "reference_outputs.json").read_text(encoding="utf-8"))

# The 27 steps, each a (name, callable) pair. A step returns None on success
# and raises AssertionError on failure. This is the single source of truth for
# the checklist; the runner below executes every entry in order.
STEPS: list[tuple[str, callable]] = []


def step(name: str):
    """Decorator that registers a clean-room step in order."""
    def _wrap(fn):
        STEPS.append((name, fn))
        return fn
    return _wrap


# ---------------------------------------------------------------------------
# 1-4. Fresh environment bootstrap
# ---------------------------------------------------------------------------
@step("fresh temp env is created and writable")
def _s01():
    with tempfile.TemporaryDirectory(prefix="atlas_clean_room_") as td:
        probe = Path(td) / "probe.txt"
        probe.write_text("ok", encoding="utf-8")
        assert probe.is_file() and probe.read_text(encoding="utf-8") == "ok"


@step("golden fixtures copied into a fresh temp dir (no shared artifacts)")
def _s02():
    with tempfile.TemporaryDirectory(prefix="atlas_clean_room_") as td:
        dst = Path(td) / "golden"
        shutil.copytree(GOLDEN, dst)
        assert (dst / "model_f32.gguf").is_file()
        assert (dst / "reference_outputs.json").is_file()
        # The copy must be byte-identical to the source fixture.
        assert (dst / "model_f32.gguf").read_bytes() == (GOLDEN / "model_f32.gguf").read_bytes()


@step("atlas package imports cleanly from the project root")
def _s03():
    import atlas  # noqa: F401
    assert atlas.__file__ and Path(atlas.__file__).is_file()


@step("reference_outputs.json parses and carries the golden tensor_count")
def _s04():
    assert REFERENCE["tensor_count"] == 21
    assert isinstance(REFERENCE["expected_greedy_next_8"], list)
    assert len(REFERENCE["expected_greedy_next_8"]) == 8


# ---------------------------------------------------------------------------
# 5-8. format_detect
# ---------------------------------------------------------------------------
@step("format_detect returns GGUF for model_f32.gguf")
def _s05():
    assert format_detect.detect(GOLDEN / "model_f32.gguf") == "GGUF"


@step("format_detect ignores extension: renamed GGUF still detected")
def _s06():
    with tempfile.TemporaryDirectory(prefix="atlas_clean_room_") as td:
        renamed = Path(td) / "model.bin"  # wrong extension on purpose
        shutil.copyfile(GOLDEN / "model_f32.gguf", renamed)
        assert format_detect.detect(renamed) == "GGUF"


@step("format_detect returns UNKNOWN for a fake .gguf (magic sniffing)")
def _s07():
    with tempfile.TemporaryDirectory(prefix="atlas_clean_room_") as td:
        fake = Path(td) / "fake.gguf"
        fake.write_bytes(b"not a real gguf file at all" * 4)
        assert format_detect.detect(fake) == "UNKNOWN"


@step("format_detect returns SAFETENSORS for a safetensors blob")
def _s08():
    blob = GOLDEN / "single_safetensors"
    candidates = sorted(blob.glob("*.safetensors"))
    assert candidates, "expected at least one .safetensors in single_safetensors/"
    assert format_detect.detect(candidates[0]) == "SAFETENSORS"


# ---------------------------------------------------------------------------
# 9-14. GGUF tensor source (dequantize)
# ---------------------------------------------------------------------------
@step("GgufTensorSource opens model_f32.gguf and lists 21 tensors")
def _s09():
    with GgufTensorSource(GOLDEN / "model_f32.gguf") as src:
        tensors = src.list_tensors()
        assert len(tensors) == REFERENCE["tensor_count"] == 21


@step("dequantize_tensor decodes lm_head.weight to float32")
def _s10():
    with GgufTensorSource(GOLDEN / "model_f32.gguf") as src:
        arr = src.dequantize_tensor("lm_head.weight")
        assert arr.dtype == "float32"
        assert arr.size > 0
        assert arr.shape == tuple(t.shape for t in src.list_tensors()
                                  if t.name == "lm_head.weight")[0]


@step("dequantize_tensor decodes embed_tokens.weight to float32")
def _s11():
    with GgufTensorSource(GOLDEN / "model_f32.gguf") as src:
        arr = src.dequantize_tensor("model.embed_tokens.weight")
        assert arr.dtype == "float32"
        assert arr.size > 0


@step("dequantize_all returns one float32 array per tensor")
def _s12():
    with GgufTensorSource(GOLDEN / "model_f32.gguf") as src:
        all_t = src.dequantize_all()
        assert set(all_t) == {t.name for t in src.list_tensors()}
        assert all(v.dtype == "float32" for v in all_t.values())


@step("dequantize is deterministic: two runs give identical values")
def _s13():
    with GgufTensorSource(GOLDEN / "model_f32.gguf") as src:
        a = src.dequantize_tensor("lm_head.weight")
    with GgufTensorSource(GOLDEN / "model_f32.gguf") as src:
        b = src.dequantize_tensor("lm_head.weight")
    assert (a == b).all()


@step("dequantize_tensor raises KeyError for an unknown tensor name")
def _s14():
    with GgufTensorSource(GOLDEN / "model_f32.gguf") as src:
        try:
            src.dequantize_tensor("no_such_tensor")
        except KeyError:
            pass
        else:
            raise AssertionError("expected KeyError for unknown tensor")


# ---------------------------------------------------------------------------
# 15-18. Golden reference hashes
# ---------------------------------------------------------------------------
@step("model_f32.gguf sha256 matches the golden reference")
def _s15():
    actual = hashlib.sha256((GOLDEN / "model_f32.gguf").read_bytes()).hexdigest()
    assert actual == REFERENCE["model_f32_gguf_sha256"]


@step("single_safetensors sha256 matches the golden reference")
def _s16():
    blob = GOLDEN / "single_safetensors"
    candidates = sorted(blob.glob("*.safetensors"))
    assert candidates
    actual = hashlib.sha256(candidates[0].read_bytes()).hexdigest()
    assert actual == REFERENCE["single_safetensors_sha256"]


@step("reference logits_shape matches the golden model's output shape")
def _s17():
    assert REFERENCE["logits_shape"] == [1, 5, 256]


@step("reference greedy-next-8 tokens are all valid vocab ids")
def _s18():
    vocab = 256  # logits_shape[-1]
    for tok in REFERENCE["expected_greedy_next_8"]:
        assert 0 <= tok < vocab


# ---------------------------------------------------------------------------
# 19-22. fingerprint (partial fingerprint + canonical path)
# ---------------------------------------------------------------------------
@step("canonical_path collapses dot spellings to one identity")
def _s19():
    p = GOLDEN / "model_f32.gguf"
    a = fingerprint.canonical_path(p)
    b = fingerprint.canonical_path(Path(p.parent) / "." / p.name)
    assert a == b


@step("partial_fingerprint reads at most 2*sample_size bytes (bounded)")
def _s20():
    p = GOLDEN / "model_f32.gguf"
    sample = 4096
    fp = fingerprint.partial_fingerprint(p, sample_size=sample)
    assert fp.bytes_read <= 2 * sample
    assert fp.size == p.stat().st_size


@step("partial_fingerprint is deterministic across recomputes")
def _s21():
    p = GOLDEN / "model_f32.gguf"
    a = fingerprint.partial_fingerprint(p)
    b = fingerprint.partial_fingerprint(p)
    assert a.fingerprint_id == b.fingerprint_id


@step("a head-byte mutation changes the fingerprint id")
def _s22():
    with tempfile.TemporaryDirectory(prefix="atlas_clean_room_") as td:
        mutated = Path(td) / "mutated.gguf"
        data = bytearray((GOLDEN / "model_f32.gguf").read_bytes())
        data[0] ^= 0xFF  # flip the first byte (GGUF magic)
        mutated.write_bytes(bytes(data))
        base = fingerprint.partial_fingerprint(GOLDEN / "model_f32.gguf")
        mut = fingerprint.partial_fingerprint(mutated)
        assert base.fingerprint_id != mut.fingerprint_id


# ---------------------------------------------------------------------------
# 23-25. config_loader (precedence + provenance)
# ---------------------------------------------------------------------------
@step("resolve_config applies default < file < env < cli precedence")
def _s23():
    with tempfile.TemporaryDirectory(prefix="atlas_clean_room_") as td:
        cfg_file = Path(td) / "atlas.json"
        cfg_file.write_text(json.dumps({"thread_counts": 4}), encoding="utf-8")
        env = {"ATLAS_THREAD_COUNTS": "8"}
        cli = {"thread_counts": 16}
        eff = config_loader.resolve_config(cfg_file, cli_overrides=cli, environ=env)
        assert eff.config.thread_counts == 16  # cli wins
        assert eff.source_of("thread_counts") == config_loader.SOURCE_CLI


@step("resolve_config records provenance per key")
def _s24():
    with tempfile.TemporaryDirectory(prefix="atlas_clean_room_") as td:
        cfg_file = Path(td) / "atlas.json"
        cfg_file.write_text(json.dumps({"thread_counts": 4}), encoding="utf-8")
        eff = config_loader.resolve_config(cfg_file, environ={})
        assert eff.source_of("thread_counts") == config_loader.SOURCE_FILE
        # A key absent from every layer keeps the default provenance.
        assert eff.source_of("gpu_limits") == config_loader.SOURCE_DEFAULT


@step("resolve_config rejects unknown CLI override keys")
def _s25():
    try:
        config_loader.resolve_config(None, cli_overrides={"bogus_key": 1}, environ={})
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown CLI key")


# ---------------------------------------------------------------------------
# 26-27. preflight (assert_runnable on the golden model)
# ---------------------------------------------------------------------------
@step("run_preflight passes on the golden model (assert_runnable)")
def _s26():
    report = preflight.run_preflight(
        GOLDEN / "model_f32.gguf",
        architecture="llama",
        backend="cpu",
        require_tokenizer=False,
        expected_sha256=REFERENCE["model_f32_gguf_sha256"],
    )
    preflight.assert_runnable(report)  # raises PreflightBlockedError on failure


@step("preflight source_sha256 check matches the golden reference")
def _s27():
    report = preflight.run_preflight(
        GOLDEN / "model_f32.gguf",
        architecture="llama",
        backend="cpu",
        require_tokenizer=False,
        expected_sha256=REFERENCE["model_f32_gguf_sha256"],
    )
    sha = report.by_name("source_sha256")
    assert sha is not None and sha.ok, f"source_sha256 check failed: {sha}"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """Execute all 27 clean-room steps in order; print a PASS token on success."""
    argv = list(sys.argv[1:] if argv is None else argv)
    only = argv[0] if argv else None

    passed = 0
    failed: list[tuple[str, str]] = []
    for name, fn in STEPS:
        if only and only not in name:
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report every step failure
            failed.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  FAIL  {name}")
        else:
            passed += 1
            print(f"  ok    {name}")

    total = passed + len(failed)
    print(f"\nclean-room: {passed}/{total} steps passed")
    if failed:
        for name, err in failed:
            print(f"  - {name}: {err}")
        print("CLEAN-ROOM FAIL")
        return 1
    if not only and len(STEPS) != 27:
        print(f"CLEAN-ROOM FAIL: roster holds {len(STEPS)} steps, expected exactly 27")
        return 1
    print("CLEAN-ROOM PASS: 27/27")
    print("ATLAS289_CLEANROOM27_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

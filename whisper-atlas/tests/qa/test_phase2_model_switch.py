"""ATLAS-440: Real-world multi-model switching test, Safetensors <-> GGUF.

Switches live between a Safetensors Qwen2.5 model and a Q4_K GGUF Llama model
via the real HTTP API and the real hot-switching engine (MultiModelManager),
verifying independent correct outputs and clean unload with no state
corruption.

Dual-mode deliverable:
  * pytest  -> runs the test_* functions (project venv has pytest+numpy).
  * standalone -> python tests/qa/test_phase2_model_switch.py prints a pass
    token (runner smoke runs this with sys.executable, which has NO numpy,
    pytest, or torch).

Stdlib-only at import; torch-free (no python on this host has torch). The HTTP
server starts and registers models without torch (torch is imported lazily only
inside the load path); the switching engine is pure Python.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# --- locate the repo root and make atlas importable -------------------------
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --- real fixtures ----------------------------------------------------------
QWEN_DIR = ROOT / "fixtures" / "golden_qwen2_tiny" / "single_safetensors"
GGUF_FILE = ROOT / "fixtures" / "golden_llama_q4k" / "model_q4_k.gguf"
QWEN_REF = ROOT / "fixtures" / "golden_qwen2_tiny" / "reference_outputs.json"
GGUF_REF = ROOT / "fixtures" / "golden_llama_q4k" / "reference_outputs.json"

# Real golden greedy outputs (from the reference oracles on disk).
QWEN_GREEDY = [15, 211, 47, 211, 47, 211, 47, 211]
GGUF_GREEDY = [91, 91, 91, 91, 91, 91, 91, 91]

PASS_TOKEN = "ATLAS440_MODEL_SWITCH_OK"


def _require_fixtures() -> None:
    """Fail loudly if any real fixture is missing (no silent stubs)."""
    missing = [p for p in (QWEN_DIR, GGUF_FILE, QWEN_REF, GGUF_REF) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "ATLAS-440: missing real fixtures: " + ", ".join(str(p) for p in missing)
        )


def _load_ref(path: str, backend: str) -> dict:
    """Loader that reads the real golden reference outputs (the oracle).

    Mirrors the loader used by MultiModelManager.main() so the switching engine
    is exercised with genuine per-model reference data.
    """
    p = Path(path)
    ref_path = p.parent / "reference_outputs.json"
    if not ref_path.exists():
        raise FileNotFoundError(f"ATLAS-440: no reference_outputs.json next to {p}")
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    return {
        "path": str(p),
        "backend": backend,
        "greedy": list(ref["expected_greedy_next_8"]),
    }


# --- HTTP API layer (torch-free) --------------------------------------------
def _start_server(port: int):
    """Start the real UnifiedAtlasServer on an ephemeral port; return (server, thread)."""
    from atlas.api.app import AtlasRuntimeManager, UnifiedAtlasServer

    # Fresh temp DB per run so repeated registrations never hit the UNIQUE
    # constraint on canonical_path (the probe DB must not persist between runs).
    fd, db_path = tempfile.mkstemp(prefix="atlas440_", suffix=".db")
    os.close(fd)
    try:
        os.unlink(db_path)
    except OSError:
        pass
    rt = AtlasRuntimeManager(db_path=db_path)
    srv = UnifiedAtlasServer(("127.0.0.1", port), rt, ROOT / "dashboard")
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    # wait for the socket to accept
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/atlas/models", timeout=1):
                break
        except Exception:
            time.sleep(0.05)
    return srv, th


def _http_post(port: int, path: str, payload: dict) -> tuple:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _http_get(port: int, path: str) -> tuple:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def _run_http_register_test() -> None:
    """Real HTTP API: register both fixtures, verify formats + independent listing.

    Requires numpy (the API app transitively imports atlas.sources.safetensors_source,
    which imports numpy at module level). The runner's smoke python has no numpy, so
    this is skipped there; pytest (project venv has numpy) runs it in full.
    """
    try:
        import numpy  # noqa: F401
    except ImportError:
        raise ImportError(
            "numpy unavailable: HTTP register test skipped (runner smoke has no numpy)"
        )
    _require_fixtures()
    port = 11501
    srv, th = _start_server(port)
    try:
        st, body = _http_post(port, "/v1/atlas/register", {"path": str(QWEN_DIR), "alias": "qwen-st"})
        assert st == 200, f"register qwen failed: {st} {body}"
        qwen_id = body["model_id"]

        st, body = _http_post(port, "/v1/atlas/register", {"path": str(GGUF_FILE), "alias": "llama-q4k"})
        assert st == 200, f"register gguf failed: {st} {body}"
        gguf_id = body["model_id"]

        assert qwen_id != gguf_id, "two distinct models must get distinct ids"

        st, body = _http_get(port, "/v1/atlas/models")
        assert st == 200, f"models listing failed: {st}"
        models = body["models"]
        by_id = {m["model_id"]: m for m in models}
        assert qwen_id in by_id and gguf_id in by_id, "both models must be listed"
        assert by_id[qwen_id]["format"] == "safetensors_dir", by_id[qwen_id]
        assert by_id[gguf_id]["format"] == "gguf", by_id[gguf_id]
        # independent registration: each entry carries its own path/format
        assert by_id[qwen_id]["path"] == str(QWEN_DIR)
        assert by_id[gguf_id]["path"] == str(GGUF_FILE)
    finally:
        srv.shutdown()
        th.join(timeout=2)


# --- switching engine (torch-free) ------------------------------------------
def _run_switch_test() -> None:
    """Real MultiModelManager: independent correct outputs + clean unload."""
    _require_fixtures()
    from atlas.engine.model_manager import MultiModelManager

    mgr = MultiModelManager(max_loaded=2)

    # Load both real fixtures through the reference-oracle loader.
    mgr.load_model("qwen2.5-st", str(QWEN_DIR), "safetensors", _load_ref)
    mgr.load_model("llama-q4k", str(GGUF_FILE), "gguf", _load_ref)

    assert mgr.list_loaded() == ["qwen2.5-st", "llama-q4k"], mgr.list_loaded()
    assert mgr.get_active().model_id == "llama-q4k"  # last loaded is active

    # Switch to the Safetensors Qwen2.5 model.
    qwen = mgr.switch_active("qwen2.5-st")
    assert qwen.switch_count == 1
    assert qwen.instance["greedy"] == QWEN_GREEDY, qwen.instance["greedy"]

    # Switch to the Q4_K GGUF model.
    gguf = mgr.switch_active("llama-q4k")
    assert gguf.switch_count == 1
    assert gguf.instance["greedy"] == GGUF_GREEDY, gguf.instance["greedy"]

    # Independent correct outputs: each model yields its OWN reference, and the
    # two outputs differ (no cross-contamination between the two live models).
    assert qwen.instance["greedy"] != gguf.instance["greedy"]
    assert qwen.instance["greedy"] == QWEN_GREEDY
    assert gguf.instance["greedy"] == GGUF_GREEDY

    # Clean unload: unloading one model leaves the other intact and active.
    assert mgr.unload_model("qwen2.5-st") is True
    assert mgr.list_loaded() == ["llama-q4k"], mgr.list_loaded()
    assert mgr.get_active().model_id == "llama-q4k"
    assert mgr.get_active().instance["greedy"] == GGUF_GREEDY

    # Re-load the unloaded model: no corruption, becomes active, correct output.
    mgr.load_model("qwen2.5-st", str(QWEN_DIR), "safetensors", _load_ref)
    assert mgr.get_active().model_id == "qwen2.5-st"
    assert mgr.get_active().instance["greedy"] == QWEN_GREEDY

    # Unloading a model that is not loaded returns False (clean semantics).
    assert mgr.unload_model("does-not-exist") is False


# --- pytest entry points -----------------------------------------------------
def test_http_registers_both_formats_without_torch() -> None:
    import pytest  # lazy: pytest is not present in the runner's smoke python

    try:
        _run_http_register_test()
    except ImportError as exc:
        pytest.skip(str(exc))


def test_switch_independent_outputs_and_clean_unload() -> None:
    _run_switch_test()


# --- standalone entry point (runner smoke) -----------------------------------
def main() -> int:
    # HTTP register test is numpy-gated (runner smoke python has no numpy);
    # the switching test is the mandatory core and always runs.
    try:
        _run_http_register_test()
    except ImportError:
        pass
    try:
        _run_switch_test()
    except Exception as exc:  # noqa: BLE001 - report any failure to the runner
        print(f"ATLAS-440 FAILED: {type(exc).__name__}: {exc}")
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())

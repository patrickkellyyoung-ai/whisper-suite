"""ATLAS3-164: Zero-llama subprocess audit (assert no llama-server spawned).

The v3.0 Zero-Wrapper must never spawn the evicted inference
binary.  This audit proves it three ways:

1. **Static AST scan** of the cutover stack (``atlas/native/``,
   ``atlas/silicon/``): no loader/subprocess calls referencing
   llama binaries, no llama-server/cli string literals outside
   docstrings, no llama/ggml imports.  (Internal ``atlas.*``
   modules such as ``ggml_types`` are pure-silicon code, allowed;
   this audit file itself is exempt from the literal rule since
   its detection patterns are the audit, not a dependency.)
2. **Live process audit**: a full native infer path runs in THIS
   process (engine select -> CUDA add/RMSNorm -> zero-copy GGUF
   read) while ``subprocess.Popen``/``os.system`` are monkeypatched
   to record any spawn; the record must stay empty.
3. **bin/ independence**: the day-0 NVRTC suite passes as a
   subprocess from a foreign cwd with the repo ``bin/`` directory
   scrubbed from PATH.

Run: python atlas/native/cutover/test_zero_llama_spawn.py
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CUTOVER = ROOT / "atlas" / "native"
SILICON = ROOT / "atlas" / "silicon"
_AUDIT_BASENAMES = {"test_zero_llama_spawn.py", "test_silicon_135_zero_llamacpp.py"}


def _docstring_ids(tree) -> set:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) \
                    and isinstance(node.body[0].value, ast.Constant) \
                    and isinstance(node.body[0].value.value, str):
                ids.add(id(node.body[0].value))
    return ids


def _call_strings(node) -> list:
    return [s.value for s in ast.walk(node)
            if isinstance(s, ast.Constant) and isinstance(s.value, str)]


def scan_file(path: Path) -> dict:
    src = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)
    doc_ids = _docstring_ids(tree)
    is_audit = path.name in _AUDIT_BASENAMES
    findings: list = []
    mentions = 0
    loaders = {"CDLL", "WinDLL", "load_library", "Popen", "run", "call",
               "system", "popen", "check_output", "getoutput"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) \
                else ([node.module] if node.module else [])
            for nm in names:
                low = nm.lower()
                if low.startswith("atlas."):
                    continue  # internal pure-silicon modules
                if "llama" in low or "ggml" in low:
                    findings.append((node.lineno, f"llama import: {nm}"))
        elif isinstance(node, ast.Call):
            func = node.func
            fname = func.attr if isinstance(func, ast.Attribute) else (
                func.id if isinstance(func, ast.Name) else "")
            if fname in loaders:
                for text in _call_strings(node):
                    low = text.lower()
                    if "llama" in low or "ggml" in low:
                        findings.append((node.lineno,
                                         f"{fname} references llama/ggml: {text[:80]!r}"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_ids:
                if "llama" in node.value.lower():
                    mentions += 1
                continue
            if is_audit:
                continue
            low = node.value.lower()
            if "llama-server" in low or "llama-cli" in low or "llama.cpp" in low:
                findings.append((node.lineno,
                                 f"llama literal outside docstring: {node.value[:80]!r}"))
    return {"findings": findings, "docstring_mentions": mentions}


def static_scan() -> dict:
    files = [p for p in CUTOVER.rglob("*.py") if "__pycache__" not in p.parts]
    files += [p for p in SILICON.rglob("*.py") if "__pycache__" not in p.parts]
    all_findings: list = []
    mentions = 0
    for f in files:
        r = scan_file(f)
        mentions += r["docstring_mentions"]
        for line, detail in r["findings"]:
            all_findings.append((f"{f.relative_to(ROOT)}:{line}", detail))
    return {"files": len(files), "findings": all_findings, "mentions": mentions}


def test_static_zero_spawn_references():
    r = static_scan()
    assert r["files"] >= 50, r["files"]
    assert r["findings"] == [], r["findings"][:10]
    print(f"static scan: {r['files']} cutover/silicon files, 0 spawn references "
          f"({r['mentions']} docstring claim(s) noted)")


def test_live_inference_spawns_nothing():
    import numpy as np
    import torch
    from atlas.native.cutover.silicon_selector import select_device
    from atlas.silicon.gguf_reader_v2 import GgufReaderV2

    spawned: list = []
    orig_popen = subprocess.Popen
    orig_system = os.system

    class RecordingPopen(orig_popen):  # type: ignore[valid-type, misc]
        def __init__(self, *a, **kw):
            spawned.append(("Popen", a[0] if a else kw.get("args")))
            super().__init__(*a, **kw)

    def recording_system(cmd):
        spawned.append(("system", cmd))
        return orig_system(cmd)

    subprocess.Popen = RecordingPopen  # type: ignore[misc]
    os.system = recording_system
    try:
        sel = select_device(env={})
        eng = sel.engine
        a = torch.randn(4096, device="cuda:0")
        b = torch.randn(4096, device="cuda:0")
        assert (eng.elementwise_add(a, b) - (a + b)).abs().max().item() < 1e-5
        x = torch.randn(4, 128, device="cuda:0")
        w = torch.randn(128, device="cuda:0")
        ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
        assert (eng.rmsnorm(x, w) - ref).abs().max().item() < 1e-5
        # zero-copy GGUF read (existing hardened reader)
        sys.path.insert(0, str(ROOT / "tests" / "silicon"))
        from test_silicon_086_gguf_reader_v2 import build_gguf
        blob, _ = build_gguf(3)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.gguf"
            p.write_bytes(blob)
            with GgufReaderV2(p) as reader:
                assert reader.tensor_names()
    finally:
        subprocess.Popen = orig_popen
        os.system = orig_system
    assert spawned == [], spawned
    print(f"live audit: engine={sel.backend}, 0 subprocess spawns recorded")


def test_day0_passes_with_bin_scrubbed():
    day0 = ROOT / "tests" / "silicon" / "test_day0_nvrtc_cuda.py"
    assert day0.is_file()
    bin_dir = str(ROOT / "bin").lower()
    env = dict(os.environ)
    env["PATH"] = ";".join(p for p in env.get("PATH", "").split(";")
                            if p and p.lower() != bin_dir)
    env["PYTHONPATH"] = str(ROOT)
    with tempfile.TemporaryDirectory() as td:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", str(day0), "-q", "-p", "no:cacheprovider"],
            cwd=td, env=env, capture_output=True, text=True, timeout=900)
        out = (proc.stdout or "") + (proc.stderr or "")
        assert proc.returncode == 0, out[-2000:]
        assert "passed" in out
    llama_bins = [p.name for p in (ROOT / "bin").glob("llama*")] \
        if (ROOT / "bin").is_dir() else []
    print(f"day0 PASS bin-scrubbed ({len(llama_bins)} llama binaries present but unused)")


def test_gpu_bridge_live():
    import torch
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"ATLAS3-164 PASS: zero-llama spawn audit ({len(tests)} tests)")
    print("ATLAS3_164_ZERO_LLAMA_SPAWN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

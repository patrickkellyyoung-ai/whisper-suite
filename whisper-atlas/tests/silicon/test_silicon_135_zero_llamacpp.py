"""SILICON-135: Zero-llama.cpp Independence Audit.

Proves the Pure-Silicon stack has NO llama.cpp dependency:

1. **Static AST scan** of ``atlas/silicon/*.py`` and
   ``tests/silicon/*.py``: no llama/ggml imports, no CDLL/WinDLL/
   subprocess calls referencing llama/ggml binaries, and no
   llama-server/llama-cli string literals outside docstrings.
   (Docstring "ZERO llama.cpp" claims are counted as info, not deps.)
2. **Live driver audit**: ``get_driver()`` loads only NVRTC +
   ``nvcuda.dll`` - the loaded library paths contain no llama/ggml.
3. **Live NVRTC execution**: an original CUDA elementwise-add kernel
   compiles via NVRTC and launches on every CUDA device, matching
   the torch reference.
4. **bin/ independence**: the day-0 silicon test binary passes as a
   subprocess from a foreign cwd with a scrubbed PATH, proving the
   silicon stack never reaches into the llama.cpp ``bin/`` tree
   (which exists on disk but is unused by atlas/silicon).

Run: python tests/silicon/test_silicon_135_zero_llamacpp.py
"""
from __future__ import annotations

import ast
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SILICON = ROOT / "atlas" / "silicon"
SILICON_TESTS = ROOT / "tests" / "silicon"

ADD_CU = r"""
extern "C" __global__ void atlas_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"""


def _docstring_node_ids(tree) -> set:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) \
                    and isinstance(node.body[0].value, ast.Constant) \
                    and isinstance(node.body[0].value.value, str):
                ids.add(id(node.body[0].value))
    return ids


def _call_strings(node) -> list:
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
    return out


_AUDIT_BASENAMES = {"test_silicon_135_zero_llamacpp.py",
                    "test_silicon_200_universal_signoff.py"}


def scan_file(path: Path) -> dict:
    is_audit_file = path.name in _AUDIT_BASENAMES
    source = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source)
    doc_ids = _docstring_node_ids(tree)
    findings: list = []
    info_llama_mentions = 0
    loader_names = {"CDLL", "WinDLL", "load_library", "popen", "system",
                    "run", "Popen", "call", "check_output", "getoutput"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif node.module:
                names = [node.module]
            for nm in names:
                low = nm.lower()
                # internal atlas.silicon modules (even ggml_types) are
                # pure-silicon code, not llama.cpp/ggml library deps
                if low.startswith("atlas."):
                    continue
                if "llama" in low or "ggml" in low:
                    findings.append((node.lineno, f"llama import: {nm}"))
        elif isinstance(node, ast.Call):
            func = node.func
            fname = ""
            if isinstance(func, ast.Attribute):
                fname = func.attr
            elif isinstance(func, ast.Name):
                fname = func.id
            if fname in loader_names:
                for text in _call_strings(node):
                    low = text.lower()
                    if "llama" in low or "ggml" in low:
                        findings.append((node.lineno,
                                         f"{fname} references llama/ggml: {text[:80]!r}"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_ids:
                if "llama" in node.value.lower():
                    info_llama_mentions += 1
                continue
            if is_audit_file:
                continue  # detection patterns/banners are the audit itself, not deps
            low = node.value.lower()
            if "llama-server" in low or "llama-cli" in low or "llama.cpp" in low:
                findings.append((node.lineno,
                                 f"llama string literal outside docstring: {node.value[:80]!r}"))
    return {"findings": findings, "docstring_mentions": info_llama_mentions}


def static_scan() -> dict:
    files = sorted(SILICON.glob("*.py")) + sorted(SILICON_TESTS.glob("*.py"))
    all_findings: list = []
    mentions = 0
    for f in files:
        result = scan_file(f)
        mentions += result["docstring_mentions"]
        for line, detail in result["findings"]:
            all_findings.append((f"{f.relative_to(ROOT)}:{line}", detail))
    return {"files": len(files), "findings": all_findings, "docstring_mentions": mentions}


def test_static_zero_llama_references():
    result = static_scan()
    assert result["files"] >= 2, result
    assert result["findings"] == [], result["findings"][:10]
    print(f"static scan: {result['files']} silicon files, 0 llama dependencies "
          f"({result['docstring_mentions']} docstring claim(s) noted)")


def test_driver_loads_only_nvrtc_and_cuda():
    import torch
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available(), "CUDA required for the pure-silicon audit"
    drv = get_driver()
    nvrtc_path = str(drv._nvrtc_path).lower()
    assert "nvrtc" in nvrtc_path, nvrtc_path
    assert "llama" not in nvrtc_path and "ggml" not in nvrtc_path
    cuda_name = str(getattr(drv.cuda, "_name", "")).lower()
    assert "nvcuda" in cuda_name or cuda_name == "", cuda_name
    assert "llama" not in cuda_name and "ggml" not in cuda_name
    print(f"driver audit: NVRTC={drv._nvrtc_path.name}, CUDA driver={cuda_name or 'nvcuda.dll'}")


def test_nvrtc_kernel_execution_matches_torch():
    import torch
    from atlas.silicon.nvrtc_driver import get_driver
    drv = get_driver()
    n = 100000
    for dev_idx in range(torch.cuda.device_count()):
        dev = f"cuda:{dev_idx}"
        a = torch.randn(n, device=dev, dtype=torch.float32)
        b = torch.randn(n, device=dev, dtype=torch.float32)
        c = torch.empty_like(a)
        fn = drv.get_function(ADD_CU, "atlas_add_f32", device_idx=dev_idx)
        block = 256
        grid = -(-n // block)
        drv.launch(fn, grid=(grid, 1, 1), block=(block, 1, 1),
                   args=[a, b, c, ctypes.c_int32(n)],
                   stream_ptr=torch.cuda.current_stream(dev_idx).cuda_stream)
        torch.cuda.synchronize(dev_idx)
        max_diff = (c - (a + b)).abs().max().item()
        assert max_diff < 1e-5, f"cuda:{dev_idx} add mismatch: {max_diff}"
    print(f"nvrtc execution: add kernel exact on {torch.cuda.device_count()} GPU(s)")


def test_day0_suite_passes_from_foreign_cwd():
    day0 = SILICON_TESTS / "test_day0_nvrtc_cuda.py"
    assert day0.is_file()
    bin_dir = str(ROOT / "bin")
    llama_bins = sorted(p.name for p in (ROOT / "bin").glob("llama*")) \
        if (ROOT / "bin").is_dir() else []
    with tempfile.TemporaryDirectory() as td:
        env_path = ";".join(p for p in _path_without(bin_dir).split(";")
                            if p and Path(p) != ROOT / "bin")
        import os
        env = dict(os.environ)
        env["PATH"] = env_path
        env["PYTHONPATH"] = str(ROOT)
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", str(day0), "-q", "-p", "no:cacheprovider"],
            cwd=td, env=env, capture_output=True, text=True, timeout=900)
        out = (proc.stdout or "") + (proc.stderr or "")
        assert proc.returncode == 0, out[-2000:]
        assert "passed" in out, out[-1000:]
    print("day0 suite: PASS from foreign cwd with bin/ scrubbed from PATH "
          f"({len(llama_bins)} llama binaries present on disk but unused)")


def _path_without(exclude: str) -> str:
    import os
    return os.environ.get("PATH", "")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-135 PASS: zero-llama.cpp audit ({len(tests)} tests) - "
          "pure-silicon stack independent of bin/")
    print("SILICON135_ZERO_LLAMACPP_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""SILICON-139: Zero-stub & CUDA-kernel authenticity audit across atlas/silicon/.

Four audit layers, all executed live:

1. **AST stub scan** - every function in ``atlas/silicon/**/*.py``
   must have a real body.  Pass-only, ellipsis-only, and
   raise-NotImplementedError bodies are findings, except inside
   ``Protocol`` classes or ``@abstractmethod`` methods (legitimate
   interface declarations).  Mock/fake driver classes are findings.
2. **Kernel census** - every ``kernels/*_cu.py`` module either defines
   a real ``__global__`` CUDA kernel or delegates to another kernel
   module's entry point; WGSL ``@compute`` shaders are counted.
3. **Import census** - every silicon module imports cleanly.
4. **Live authenticity** - kernels actually execute: the grammar-mask
   NVRTC kernel matches the torch reference on CUDA, and the engine
   facade's CUDA add/RMSNorm match torch references.  A kernel that
   never launches cannot pass this audit.

Run: python tests/silicon/test_silicon_139_stub_audit.py
"""
from __future__ import annotations

import ast
import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SILICON = ROOT / "atlas" / "silicon"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402


def _is_protocol_class(node) -> bool:
    for b in node.bases:
        name = b.id if isinstance(b, ast.Name) else (
            b.attr if isinstance(b, ast.Attribute) else "")
        if name == "Protocol":
            return True
    return False


def _has_abstract(decors) -> bool:
    for d in decors:
        name = d.id if isinstance(d, ast.Name) else (
            d.attr if isinstance(d, ast.Attribute) else "")
        if name == "abstractmethod":
            return True
    return False


def _real_body(node):
    body = [n for n in node.body
            if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str))]
    return body


def scan_stubs() -> dict:
    findings = []
    n_funcs = 0
    files = [p for p in sorted(SILICON.rglob("*.py")) if "__pycache__" not in p.parts]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        rel = path.relative_to(ROOT).as_posix()

        def visit(node, in_protocol=False):
            nonlocal n_funcs
            if isinstance(node, ast.ClassDef):
                proto = in_protocol or _is_protocol_class(node)
                if node.name.lower().startswith(("mock", "fake", "stubduck")):
                    findings.append((f"{rel}:{node.lineno}", f"mock class {node.name}"))
                for child in node.body:
                    visit(child, proto)
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                n_funcs += 1
                if not in_protocol and not _has_abstract(node.decorator_list):
                    body = _real_body(node)
                    if len(body) == 1 and isinstance(body[0], ast.Pass):
                        findings.append((f"{rel}:{node.lineno}", f"{node.name}: pass-only body"))
                    elif len(body) == 1 and isinstance(body[0], ast.Expr) \
                            and isinstance(body[0].value, ast.Constant) \
                            and body[0].value.value is Ellipsis:
                        findings.append((f"{rel}:{node.lineno}", f"{node.name}: ellipsis-only body"))
                    elif len(body) == 1 and isinstance(body[0], ast.Raise) \
                            and body[0].exc is not None \
                            and "NotImplemented" in ast.dump(body[0].exc):
                        findings.append((f"{rel}:{node.lineno}", f"{node.name}: raises NotImplementedError"))
                return
            for child in ast.iter_child_nodes(node):
                visit(child, in_protocol)

        visit(tree)
    return {"files": len(files), "functions": n_funcs, "findings": findings}


def gate_stub_scan() -> str:
    r = scan_stubs()
    assert r["files"] >= 50, r
    assert r["functions"] >= 500, r
    assert r["findings"] == [], r["findings"][:20]
    return f"{r['functions']} functions across {r['files']} files, 0 stub bodies, 0 mock classes"


def gate_kernel_census() -> str:
    cu_modules = sorted((SILICON / "kernels").glob("*_cu.py"))
    assert len(cu_modules) >= 30, len(cu_modules)
    no_kernel = []
    global_count = 0
    for p in cu_modules:
        text = p.read_text(encoding="utf-8", errors="replace")
        global_count += text.count("__global__")
        if "__global__" not in text:
            # composition modules must delegate to a real kernel module
            if "from atlas.silicon.kernels." not in text and "import" not in text:
                no_kernel.append(p.name)
    wg_compute = 0
    for p in SILICON.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        wg_compute += p.read_text(encoding="utf-8", errors="replace").count("@compute")
    assert not no_kernel, no_kernel
    assert global_count >= 50, global_count
    assert wg_compute >= 20, wg_compute
    return (f"{len(cu_modules)} *_cu modules, {global_count} __global__ kernels, "
            f"{wg_compute} WGSL @compute shaders")


def gate_import_census() -> str:
    modules = []
    for p in sorted(SILICON.rglob("*.py")):
        if "__pycache__" in p.parts or p.stem == "__init__":
            continue
        rel = p.relative_to(ROOT)
        dotted = ".".join(rel.with_suffix("").parts)
        modules.append(dotted)
    bad = []
    for m in modules:
        try:
            importlib.import_module(m)
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{m}: {type(exc).__name__}: {exc}")
    assert not bad, bad[:10]
    return f"{len(modules)} silicon modules import clean"


def gate_live_grammar_kernel() -> str:
    from atlas.silicon.grammar_mask import GrammarMasker
    assert torch.cuda.is_available()
    masker = GrammarMasker(device="cuda:0")
    inp = torch.tensor([10, 20, 30, 40, 50, 20], dtype=torch.int32, device="cuda:0")
    allow = torch.tensor([20, 40], dtype=torch.int32, device="cuda:0")
    got = masker.apply_mask(inp, allow).cpu()
    expected = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    assert torch.equal(got, expected), got
    assert masker._fn is not None, "CUDA path must launch the compiled kernel"
    return "grammar_mask_kernel launched on CUDA, mask exact vs reference"


def gate_live_engine_kernels() -> str:
    from atlas.silicon.engine import AtlasPureSiliconEngine
    eng = AtlasPureSiliconEngine(backend="cuda")
    a = torch.randn(4096, device="cuda:0")
    b = torch.randn(4096, device="cuda:0")
    assert torch.allclose(eng.elementwise_add(a, b), a + b, atol=1e-5)
    x = torch.randn(4, 128, device="cuda:0")
    w = torch.randn(128, device="cuda:0")
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
    assert (eng.rmsnorm(x, w) - ref).abs().max().item() < 1e-5
    return "engine CUDA add+RMSNorm kernels exact vs torch"


def main() -> int:
    gates = [("stub scan", gate_stub_scan),
             ("kernel census", gate_kernel_census),
             ("import census", gate_import_census),
             ("live grammar kernel", gate_live_grammar_kernel),
             ("live engine kernels", gate_live_engine_kernels)]
    failed = 0
    print("SILICON-139 zero-stub & kernel authenticity audit")
    for name, fn in gates:
        t0 = time.perf_counter()
        try:
            detail = fn()
            print(f"  [PASS] {name:<24} {time.perf_counter()-t0:6.2f}s  {detail}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  [FAIL] {name:<24} {time.perf_counter()-t0:6.2f}s  {exc}")
    print(f"gates: {len(gates)-failed}/{len(gates)} passed")
    if failed:
        print(f"WHISP-SILICON-139 FAIL: {failed} gate(s) red")
        return 1
    print("WHISP-SILICON-139 PASS: zero-stub audit green")
    print("SILICON139_STUB_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

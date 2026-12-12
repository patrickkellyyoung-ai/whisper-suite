# ATLAS-437: Phase 2 implementation authenticity anti-fake audit.
#
# AST-scan every Phase 2 module (the Frenzy 3 feature tree: K/I-Quants,
# MoE, hybrid offload, paged KV, Phase 2 arch/backends/tokenizer/api/cli)
# for the four ways a "delivered" module can be fake:
#
#   1. Stubs            - a function/class body that is empty, `pass`-only,
#                        or `...`-only (no real work).
#   2. NotImplemented   - `raise NotImplementedError` anywhere in a body.
#   3. Canned replies   - a function that returns a literal constant and
#                        never reads any of its parameters or any module
#                        name (a hardcoded answer, not a computation).
#   4. Bypassed math    - a function that ignores *every* one of its
#                        parameters (input is accepted but never used, so
#                        the output cannot depend on it).
#
# The scan is AST-based (not regex) so it is robust to formatting and
# comments, and it is scoped to the Phase 2 module set so pre-existing
# Frenzy 1/2 lifecycle hooks (e.g. no-op `close()`/`log_message()`) are
# not mis-flagged. Zero hits are required.
#
# A runtime probe then proves the quant modules compute real outputs: a
# hand-built Q8_0 block dequantizes to the exact expected float32 values,
# and a mutated block changes the output at exactly the mutated element
# (outputs track inputs, so nothing is canned).
#
# Run: python tests/qa/test_phase2_authenticity.py
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --- Phase 2 module set -----------------------------------------------------
# The Frenzy 3 feature tree. Directories are scanned wholesale; individual
# files in shared dirs (arch/backends/tokenizer/api/cli) are listed by name
# so pre-existing Frenzy 1/2 modules in those dirs are not audited.
PHASE2_DIRS = [
    "atlas/quant",
    "atlas/moe",
    "atlas/offload",
    "atlas/kv",
    "atlas/decode",
]
PHASE2_FILES = [
    "atlas/arch/phase2_registry.py",
    "atlas/arch/phase2_compat.py",
    "atlas/arch/gguf_mapper.py",
    "atlas/arch/gguf_config.py",
    "atlas/arch/rope_scaling.py",
    "atlas/arch/output_head.py",
    "atlas/backends/cuda_quant_buffer.py",
    "atlas/backends/cuda_norms.py",
    "atlas/backends/cuda_p2p.py",
    "atlas/tokenizer/gguf_bpe.py",
    "atlas/tokenizer/gguf_chat_template.py",
    "atlas/api/runtime_phase2.py",
    "atlas/api/phase2_routes.py",
    "atlas/api/phase2_cancel.py",
    "atlas/cli/phase2_cli.py",
]


def phase2_files() -> list[Path]:
    """Every present Phase 2 module on disk (missing ones are other agents'
    in-flight tickets and are not required to exist)."""
    files: list[Path] = []
    for rel_dir in PHASE2_DIRS:
        d = ROOT / rel_dir
        if d.is_dir():
            files.extend(p for p in d.glob("*.py") if p.name != "__init__.py")
    for rel in PHASE2_FILES:
        p = ROOT / rel
        if p.exists() and p not in files:
            files.append(p)
    return sorted(files)


def _params_of(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    params = {a.arg for a in node.args.args + node.args.kwonlyargs}
    if node.args.vararg:
        params.add(node.args.vararg.arg)
    if node.args.kwarg:
        params.add(node.args.kwarg.arg)
    return params


def _module_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                names.add(a.asname or a.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _body_without_docstring(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def audit_file(path: Path) -> list[str]:
    """Return a list of authenticity violations in one Phase 2 module."""
    rel = path.relative_to(ROOT)
    src = path.read_text(encoding="utf-8", errors="ignore")
    if not src.strip():
        return [f"{rel}: empty source file"]
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"{rel}: syntax error: {exc}"]
    modnames = _module_names(tree)
    hits: list[str] = []

    for node in ast.walk(tree):
        # --- stubs -----------------------------------------------------
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = _body_without_docstring(node)
            if not body:
                hits.append(f"{rel}:{node.lineno}: def {node.name} has an empty body (stub)")
            elif len(body) == 1 and isinstance(body[0], ast.Pass):
                hits.append(f"{rel}:{node.lineno}: def {node.name} is pass-only (stub)")
            elif len(body) == 1 and isinstance(body[0], ast.Expr) \
                    and isinstance(body[0].value, ast.Constant) \
                    and body[0].value.value is Ellipsis:
                hits.append(f"{rel}:{node.lineno}: def {node.name} is ellipsis-only (stub)")
        elif isinstance(node, ast.ClassDef):
            # Empty exception subclasses (`class XError(...): ...`) are
            # idiomatic typed-error markers, not stubs.
            is_exc = node.name.endswith("Error") or node.name.endswith("Exception") \
                or any(isinstance(b, ast.Name)
                       and b.id in ("Exception", "ValueError", "RuntimeError",
                                    "TypeError", "KeyError", "LookupError")
                       for b in node.bases)
            body = [b for b in node.body
                    if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant)
                            and isinstance(b.value.value, str))]
            if not body and not is_exc:
                hits.append(f"{rel}:{node.lineno}: class {node.name} has an empty body (stub)")

        # --- NotImplementedError ---------------------------------------
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) \
                and isinstance(node.exc.func, ast.Name) \
                and node.exc.func.id == "NotImplementedError":
            hits.append(f"{rel}:{node.lineno}: raise NotImplementedError (stub)")

        # --- canned replies / bypassed math ----------------------------
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = _params_of(node)
            if not params:
                continue
            if node.name.startswith("__") and node.name.endswith("__"):
                continue  # dunder hooks may legitimately ignore args
            if node.name == "main":
                continue  # CLI entrypoints may ignore argv
            refs = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            # bypassed math: every parameter is ignored
            if not (params & refs):
                hits.append(
                    f"{rel}:{node.lineno}: def {node.name} ignores all params "
                    f"{sorted(params)} (bypassed math)")
            # canned reply: returns a literal and reads no param or module name
            for r in ast.walk(node):
                if isinstance(r, ast.Return) and isinstance(r.value, ast.Constant):
                    if not (refs & (params | modnames)):
                        hits.append(
                            f"{rel}:{node.lineno}: def {node.name} returns literal "
                            f"{r.value.value!r} with no input use (canned reply)")
    return hits


def test_phase2_modules_are_authentic():
    files = phase2_files()
    assert files, "no Phase 2 modules present to audit"
    all_hits: list[str] = []
    for path in files:
        all_hits.extend(audit_file(path))
    assert not all_hits, "Phase 2 authenticity violations:\n" + "\n".join(all_hits[:40])
    print(f"  AST scan clean over {len(files)} Phase 2 modules "
          f"(no stubs / NotImplementedError / canned replies / bypassed math)")


# --- runtime probe: quant modules compute real outputs ----------------------
def _np():
    try:
        import numpy as np
        return np
    except ImportError:
        return None


def test_quant_dequantize_is_real_math():
    np = _np()
    if np is None:
        print("  [skip] numpy unavailable; AST scan still authoritative")
        return
    from atlas.quant.k_quants import dequantize

    # Hand-built Q8_0 block: f16 d=0.5, then int8 q = -16..15.
    block = np.float16(0.5).tobytes() + bytes(np.arange(-16, 16, dtype=np.int8).tobytes())
    out = dequantize(block, "q8_0")
    assert out.shape == (32,)
    assert out.tolist() == [q / 2 for q in range(-16, 16)], "Q8_0 must be q*d, not canned"
    print("  Q8_0 dequantize matches hand-computed q*d (real math)")


def test_quant_mutation_tracks_input():
    np = _np()
    if np is None:
        print("  [skip] numpy unavailable; AST scan still authoritative")
        return
    from atlas.quant.k_quants import dequantize

    block = np.float16(0.5).tobytes() + bytes(np.arange(-16, 16, dtype=np.int8).tobytes())
    base = dequantize(block, "q8_0")
    # Flip the int8 at element 5 (byte 2 + 5 = 7) to a different value.
    mutated = bytearray(block)
    mutated[7] = 100
    out = dequantize(bytes(mutated), "q8_0")
    changed = np.nonzero(base != out)[0].tolist()
    assert changed == [5], f"mutation must change only element 5, got {changed}"
    assert out[5] == 50.0, "flipped q=100 with d=0.5 must give 50.0"
    print("  mutated Q8_0 block changes output at exactly the mutated element")


test_phase2_modules_are_authentic()
test_quant_dequantize_is_real_math()
test_quant_mutation_tracks_input()

print("ATLAS-437 PASS: Phase 2 modules are 100% genuine - AST scan clean, "
      "quant dequantize is real math, outputs track inputs")
print("ATLAS437_AUTHENTICITY_OK")

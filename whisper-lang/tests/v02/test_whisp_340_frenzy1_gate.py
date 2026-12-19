"""WHISP-340: end-to-end v0.2 release gate for the available toolchain."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROJECTS = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_unified_parser_full_check_match_try_native_stdlib_and_rust_core():
    from whisper_lang.frontend.unified_parser import MatchExpr, Try, parse_source
    from whisper_lang.sema.full_checker import FullChecker
    from whisper_lang.codegen.native_compiler import build_native_exe

    # Mixed block styles exercise the canonical parser with both requested constructs.
    parsed = parse_source("""fn unwrap_value(r: i64) -> i64 { return r? }
fn choose(n: i64) -> i64 { match n { 0 => 10, _ => 20 } }
""")
    nodes = parsed.items
    fn_nodes = [item for item in nodes if hasattr(item, "body") and item.body]
    nested = [child for fn in fn_nodes for child in fn.body.body]
    expressions = [getattr(item, "expr", getattr(item, "value", item)) for item in nested]
    assert any(isinstance(item, MatchExpr) for item in expressions)
    assert any(isinstance(item, Try) or isinstance(getattr(item, "expr", None), Try) for item in expressions)

    checker = FullChecker()
    valid = checker.check("fn add(a: i64, b: i64) -> i64 { return a + b }\nfn main() -> i64 { return add(20, 22) }")
    assert valid.ok, valid.diagnostics
    invalid = checker.check("""fn main() -> i64 {
    return missing_name
}
""")
    assert not invalid.ok and any(d.code == "E0004" for d in invalid.diagnostics)

    # Check the actual built-in Python stdlib API inventory (40+ exports), not a count fixture.
    from whisper_lang import stdlib
    modules = [p for p in (ROOT / "whisper_lang" / "stdlib").glob("*.py") if p.name != "__init__.py"]
    exports = []
    for module_path in modules:
        module = __import__(f"whisper_lang.stdlib.{module_path.stem}", fromlist=["*"])
        exports.extend(n for n in dir(module) if not n.startswith("_") and callable(getattr(module, n)))
    assert len(set(exports)) >= 40, f"only {len(set(exports))} callable stdlib exports"

    # Build and run a real native artifact; generated files live in the repo's ticket workspace.
    workspace = ROOT / "tests" / "v02" / "_whisp340_native"
    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / "main.wh"
    exe = workspace / ("release_gate.exe" if sys.platform == "win32" else "release_gate")
    source.write_text('''fn main():\n    let total = 19 + 23\n    print(total)\n''', encoding="utf-8")
    try:
        built = build_native_exe(str(source), str(exe), release=True)
        assert Path(built).is_file() and Path(built).stat().st_size > 0
        run = subprocess.run([str(built)], capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, run.stderr
        assert run.stdout.strip() == "42", run.stdout
    finally:
        source.unlink(missing_ok=True)
        exe.unlink(missing_ok=True)
        (workspace / "release_gate.pdb").unlink(missing_ok=True)
        workspace.rmdir()

    cargo = subprocess.run(
        ["cargo", "test", "--offline", "--manifest-path", str(ROOT / "whisper_core" / "Cargo.toml")],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert cargo.returncode == 0, cargo.stdout + "\n" + cargo.stderr
    assert "test result: ok" in cargo.stdout, cargo.stdout


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP340_FRENZY1_RELEASE_GATE_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())

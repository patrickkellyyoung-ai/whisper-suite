"""WHISP-529 acceptance: js_raw/js_import escape hatches compile and run."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.js_compiler import JsCompileError, compile_source

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")


def _run_module(tmp_path, name, js_text, extra_files=None):
    for rel, content in (extra_files or {}).items():
        (tmp_path / rel).write_text(content, encoding="utf-8")
    # .mjs: top-level await (js_import) requires module semantics.
    target = tmp_path / name
    target.write_text(js_text, encoding="utf-8")
    proc = subprocess.run([NODE, str(target)], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_js_raw_statement_and_rhs_shape():
    js = compile_source('js_raw("console.log(\\"raw stmt\\")")\n')
    assert 'console.log("raw stmt");' in js
    rhs = compile_source('let answer = js_raw("20 + 22")\n')
    assert "const answer = (20 + 22);" in rhs
    nested = compile_source('let v = 1 + js_raw("41")\n')
    assert "(41)" in nested


@needs_node
def test_js_raw_runs_under_node(tmp_path):
    out = _run_module(tmp_path, "raw.mjs", compile_source(
        'js_raw("console.log(\\"raw\\" + String(40 + 2))")\n'
        'let answer = js_raw("20 + 22")\n'
        "print(answer)\n"))
    assert out.splitlines() == ["raw42", "42"]


@needs_node
def test_js_import_loads_local_module(tmp_path):
    js = compile_source(
        'let dep = js_import("./dep.mjs")\n'
        'js_raw("console.log(dep.value)")\n')
    assert "await import(" in js
    assert "ES module" in js  # annotated for .mjs/module loading
    out = _run_module(tmp_path, "main.mjs", js,
                      {"dep.mjs": "export const value = 415;\n"})
    assert out.strip() == "415"


@needs_node
def test_js_import_statement_form(tmp_path):
    js = compile_source('js_import("./dep.mjs")\nprint("after")\n')
    assert 'import("./dep.mjs");' in js
    out = _run_module(tmp_path, "stmt.mjs", js,
                      {"dep.mjs": "globalThis.__depLoaded = true;\n"})
    assert out.strip() == "after"


def test_escape_hatch_validation():
    with pytest.raises(JsCompileError, match="string literal"):
        compile_source("let x = js_raw(42)\n")
    with pytest.raises(JsCompileError, match="exactly one"):
        compile_source('js_raw("a", "b")\n')
    with pytest.raises(JsCompileError, match="must not be empty"):
        compile_source('let x = js_raw("")\n')
    with pytest.raises(JsCompileError, match="string literal"):
        compile_source("let x = js_import(some_name)\n")
    with pytest.raises(JsCompileError):
        compile_source('let x = js_import("")\n')


@needs_node
def test_js_raw_inside_fn_body(tmp_path):
    src = (
        "fn main():\n"
        '    js_raw("globalThis.__fromRaw = 6 * 7")\n'
        '    print(js_raw("globalThis.__fromRaw"))\n'
    )
    out = _run_module(tmp_path, "fnraw.mjs", compile_source(src))
    assert out.strip() == "42"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: js_raw splices validated literals; js_import lowers to dynamic import()")
        print("WHISP-529 PASS: JS interop (`js_raw(\"...\")` & `js_import`) escape hatch")
    raise SystemExit(rc)

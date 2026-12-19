"""WHISP-506 acceptance: .wh compiles to ES2022 JS that runs identically."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.main import main as cli_main  # noqa: E402
from whisper_lang.codegen.js_compiler import (  # noqa: E402
    JsCompileError, compile_file, compile_source,
)

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")

FLAT_SRC = """# flat demo
let answer = 40 + 2
var count = 1
count += 41
print(answer)
print(count)
print(answer * 2)
"""

FN_SRC = """fn add(a, b):
    return a + b

fn main():
    let total = add(19, 23)
    print(total)
    return total
"""


def _run_js(tmp_path, name, js_text):
    target = tmp_path / name
    target.write_text(js_text, encoding="utf-8")
    proc = subprocess.run([NODE, str(target)], capture_output=True,
                          text=True, timeout=60, stdin=subprocess.DEVNULL)
    return proc


@needs_node
def test_flat_program_compiles_and_runs(tmp_path):
    js = compile_source(FLAT_SRC)
    assert "const answer = (40 + 2);" in js
    assert "let count = 1;" in js
    assert "count += 41;" in js
    assert "console.log(answer);" in js
    proc = _run_js(tmp_path, "flat.js", js)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["42", "42", "84"]


@needs_node
def test_fn_program_compiles_and_runs(tmp_path):
    js = compile_source(FN_SRC)
    assert "function add(a, b) {" in js
    assert "return (a + b);" in js
    assert "console.log(total);" in js
    proc = _run_js(tmp_path, "fn.js", js)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "42"


def test_operators_pipe_and_null_coalesce():
    js = compile_source("fn main():\n    let x = 5 ?? 9\n    return x\n")
    assert "??" in js
    flat = compile_source("let y = none\nprint(y)\n")
    assert "null" in flat
    pipe_js = compile_source(
        "fn inc(v):\n    return v + 1\n\nfn main():\n    let r = 41 |> inc\n    return r\n")
    assert "inc(41)" in pipe_js
    logic = compile_source("let ok = true and false\nlet either = true or false\n")
    assert "&&" in logic and "||" in logic


def test_strings_and_types_annotations_stripped():
    js = compile_source('fn greet(name: Str) -> Str:\n    return "hi"\n')
    assert "function greet(name)" in js
    assert '"hi"' in js
    flat = compile_source('let s: Str = "a\\"b"\n')
    assert "const s =" in flat


def test_unsupported_constructs_are_typed_errors():
    with pytest.raises(JsCompileError, match="import"):
        compile_source("fn main():\n    import json\n    return 1\n")
    with pytest.raises(JsCompileError):
        compile_source("struct Point:\n    x: Int\n")
    with pytest.raises(JsCompileError):
        compile_source("let x = (1 + 2\n")
    with pytest.raises(JsCompileError):
        compile_file("/no/such/file.wh")


@needs_node
def test_cli_build_js_end_to_end(tmp_path, capsys):
    src = tmp_path / "app.wh"
    src.write_text(FLAT_SRC, encoding="utf-8")
    out = tmp_path / "app.js"
    assert cli_main(["build", str(src), "--js", "-o", str(out)]) == 0
    assert "built JavaScript" in capsys.readouterr().out
    assert out.is_file()
    proc = subprocess.run([NODE, str(out)], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0 and proc.stdout.splitlines()[:2] == ["42", "42"]
    # Default output name is <file>.js next to the source.
    assert cli_main(["build", str(src), "--js"]) == 0
    assert (tmp_path / "app.js").is_file()
    # Missing source is a clean CLI error, exit 1.
    assert cli_main(["build", str(tmp_path / "nope.wh"), "--js"]) == 1


@needs_node
def test_compiled_output_parses_with_node_check(tmp_path):
    js = compile_source(FN_SRC)
    target = tmp_path / "check.js"
    target.write_text(js, encoding="utf-8")
    proc = subprocess.run([NODE, "--check", str(target)], capture_output=True,
                          text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: .wh compiles to clean ES2022 JS; node runs identical output; CLI wired")
        print("WHISP-506 PASS: Whisper -> Clean ES2022 JavaScript compiler (`whisper build --js`)")
    raise SystemExit(rc)

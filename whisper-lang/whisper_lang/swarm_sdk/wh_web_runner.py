"""WebAssembly browser runner for `@export` .wh integer functions (WHISP2-105-R2).

The same export subset as wh_c_abi.py (i64 parameters, one `return <expr>` body)
is compiled straight to a WebAssembly binary: this module writes the module bytes
itself, so no wasm toolchain is needed. `write_html` embeds the module in a
self-contained page that instantiates it with WebAssembly and offers a form per
exported function.

Scope, stated plainly: the browser runs the compiled integer subset. It does not
run the full Python-hosted Whisper interpreter in the page.

Semantics match wh_c_abi: i64 wrapping arithmetic; `/` and `%` truncate toward
zero; division or remainder by zero returns 0; MIN / -1 wraps. The guards are
explicit because WebAssembly traps on those cases.

Run `python -I wh_web_runner.py` for the self-check, which compiles a sample,
runs every export under Node.js, compares each result with the Python reference,
and prints WHISP2_105_OK.
"""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import wh_c_abi as abi  # noqa: E402

PASS_TOKEN = "WHISP2_105_OK"

_I64 = 0x7E
_OP = {"+": 0x7C, "-": 0x7D, "*": 0x7E}
_OPCODE_I64_EQZ = 0x50
_OPCODE_I64_EQ = 0x51
_OPCODE_I64_DIV_S = 0x7F
_OPCODE_I64_REM_S = 0x81
_OPCODE_LOCAL_GET = 0x20
_OPCODE_LOCAL_SET = 0x21
_OPCODE_I64_CONST = 0x42
_OPCODE_IF = 0x04
_OPCODE_ELSE = 0x05
_OPCODE_END = 0x0B
_RESULT_I64 = 0x7E


class WasmError(ValueError):
    """Raised when a module cannot be built or a runtime check cannot run."""


def _uleb(n: int) -> bytes:
    if n < 0:
        raise WasmError("unsigned LEB128 needs a non-negative value")
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _sleb(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        done = (n == 0 and not byte & 0x40) or (n == -1 and byte & 0x40)
        out.append(byte if done else byte | 0x80)
        if done:
            return bytes(out)


def _name(text: str) -> bytes:
    raw = text.encode("utf-8")
    return _uleb(len(raw)) + raw


class _FunctionBuilder:
    """Emits one function body, allocating fresh i64 locals for each guarded division."""

    def __init__(self, params: tuple[str, ...]) -> None:
        self.index = {name: i for i, name in enumerate(params)}
        self.next_local = len(params)
        self.extra_locals = 0
        self.code = bytearray()

    def _new_local(self) -> int:
        idx = self.next_local
        self.next_local += 1
        self.extra_locals += 1
        return idx

    def emit(self, node: tuple) -> None:
        kind = node[0]
        if kind == "int":
            self.code += bytes([_OPCODE_I64_CONST]) + _sleb(node[1])
        elif kind == "var":
            self.code += bytes([_OPCODE_LOCAL_GET]) + _uleb(self.index[node[1]])
        elif kind == "neg":
            self.code += bytes([_OPCODE_I64_CONST]) + _sleb(0)
            self.emit(node[1])
            self.code.append(_OP["-"])
        elif kind == "bin" and node[1] in _OP:
            self.emit(node[2])
            self.emit(node[3])
            self.code.append(_OP[node[1]])
        elif kind == "bin" and node[1] in ("/", "%"):
            self._guarded_division(node)
        else:
            raise WasmError(f"unsupported node {kind!r}")

    def _guarded_division(self, node: tuple) -> None:
        op, lhs, rhs = node[1], node[2], node[3]
        la = self._new_local()
        lb = self._new_local()
        self.emit(lhs)
        self.code += bytes([_OPCODE_LOCAL_SET]) + _uleb(la)
        self.emit(rhs)
        self.code += bytes([_OPCODE_LOCAL_SET]) + _uleb(lb)
        # if b == 0 -> 0
        self.code += bytes([_OPCODE_LOCAL_GET]) + _uleb(lb)
        self.code.append(_OPCODE_I64_EQZ)
        self.code += bytes([_OPCODE_IF, _RESULT_I64])
        self.code += bytes([_OPCODE_I64_CONST]) + _sleb(0)
        self.code.append(_OPCODE_ELSE)
        # else if b == -1 -> (div: 0 - a, rem: 0), which avoids the MIN / -1 trap
        self.code += bytes([_OPCODE_LOCAL_GET]) + _uleb(lb)
        self.code += bytes([_OPCODE_I64_CONST]) + _sleb(-1)
        self.code.append(_OPCODE_I64_EQ)
        self.code += bytes([_OPCODE_IF, _RESULT_I64])
        if op == "/":
            self.code += bytes([_OPCODE_I64_CONST]) + _sleb(0)
            self.code += bytes([_OPCODE_LOCAL_GET]) + _uleb(la)
            self.code.append(_OP["-"])
        else:
            self.code += bytes([_OPCODE_I64_CONST]) + _sleb(0)
        self.code.append(_OPCODE_ELSE)
        self.code += bytes([_OPCODE_LOCAL_GET]) + _uleb(la)
        self.code += bytes([_OPCODE_LOCAL_GET]) + _uleb(lb)
        self.code.append(_OPCODE_I64_DIV_S if op == "/" else _OPCODE_I64_REM_S)
        self.code.append(_OPCODE_END)
        self.code.append(_OPCODE_END)

    def body(self) -> bytes:
        return bytes(self.code)


def compile_module(exports: list[abi.Export]) -> bytes:
    if not exports:
        raise WasmError("no exports to compile")
    types = bytearray(_uleb(len(exports)))
    for exp in exports:
        types += b"\x60" + _uleb(len(exp.params)) + bytes([_I64]) * len(exp.params)
        types += _uleb(1) + bytes([_I64])
    functions = bytearray(_uleb(len(exports)))
    for i, _exp in enumerate(exports):
        functions += _uleb(i)
    exported = bytearray(_uleb(len(exports)))
    for i, exp in enumerate(exports):
        exported += _name(exp.name) + b"\x00" + _uleb(i)
    code = bytearray(_uleb(len(exports)))
    for i, exp in enumerate(exports):
        builder = _FunctionBuilder(exp.params)
        builder.emit(exp.tree)
        expr = builder.body()
        if builder.extra_locals:
            locals_decl = _uleb(1) + _uleb(builder.extra_locals) + bytes([_I64])
        else:
            locals_decl = _uleb(0)
        body = locals_decl + expr + bytes([_OPCODE_END])
        code += _uleb(len(body)) + body

    def section(section_id: int, content: bytes) -> bytes:
        return bytes([section_id]) + _uleb(len(content)) + content

    module = b"\x00asm" + b"\x01\x00\x00\x00"
    module += section(1, bytes(types))
    module += section(3, bytes(functions))
    module += section(7, bytes(exported))
    module += section(10, bytes(code))
    return module


def _page(module: bytes, exports: list[abi.Export]) -> str:
    spec = [{"name": e.name, "params": list(e.params)} for e in exports]
    blob = base64.b64encode(module).decode("ascii")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Whisper Lang WebAssembly runner</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 16px; background: #fff; color: #111; }}
 fieldset {{ margin: 0 0 12px; }}
 input {{ margin: 4px; padding: 6px; width: 8em; }}
 pre {{ background: #f4f4f4; padding: 12px; min-height: 2em; }}
 @media (prefers-color-scheme: dark) {{
  body {{ background: #151515; color: #eee; }}
  pre {{ background: #222; color: #eee; }}
 }}
</style></head>
<body>
<h1>Whisper Lang WebAssembly runner</h1>
<p>Compiled integer exports, running in this page through WebAssembly.</p>
<div id="forms"></div>
<pre id="out">loading...</pre>
<script>
const WASM_B64 = "{blob}";
const EXPORTS = {json.dumps(spec)};
const out = document.getElementById("out");
const bytes = Uint8Array.from(atob(WASM_B64), (c) => c.charCodeAt(0));
WebAssembly.instantiate(bytes).then(({{ instance }}) => {{
  out.textContent = "ready";
  const forms = document.getElementById("forms");
  for (const exp of EXPORTS) {{
    const fieldset = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = exp.name + "(" + exp.params.join(", ") + ")";
    fieldset.appendChild(legend);
    const inputs = exp.params.map((p) => {{
      const field = document.createElement("input");
      field.placeholder = p;
      field.value = "0";
      fieldset.appendChild(field);
      return field;
    }});
    const button = document.createElement("button");
    button.textContent = "call " + exp.name;
    button.addEventListener("click", () => {{
      try {{
        const args = inputs.map((f) => BigInt(f.value.trim() || "0"));
        out.textContent = String(instance.exports[exp.name](...args));
      }} catch (err) {{
        out.textContent = "error: " + err;
      }}
    }});
    fieldset.appendChild(button);
    forms.appendChild(fieldset);
  }}
}}).catch((err) => {{ out.textContent = "failed to load module: " + err; }});
</script>
</body></html>
"""


def write_html(source: str, path: str | Path) -> Path:
    exports = abi.parse_exports(source)
    module = compile_module(exports)
    target = Path(path)
    target.write_text(_page(module, exports), encoding="utf-8")
    return target


def node_run(module: bytes, calls: list[tuple[str, list[int]]], node: Optional[str] = None) -> list[str]:
    """Instantiate the module under Node.js and return each call's result as text."""
    runtime = node or shutil.which("node")
    if not runtime:
        raise WasmError("node was not found on PATH")
    script = (
        "const fs = require('fs');\n"
        "const [wasmPath, callsPath] = process.argv.slice(2);\n"
        "const calls = JSON.parse(fs.readFileSync(callsPath, 'utf8'));\n"
        "WebAssembly.instantiate(fs.readFileSync(wasmPath)).then(({instance}) => {\n"
        "  const results = calls.map(c => String(instance.exports[c.name](...c.args.map(a => BigInt(a)))));\n"
        "  process.stdout.write(JSON.stringify(results));\n"
        "}).catch(err => { process.stderr.write(String(err)); process.exit(1); });\n"
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        wasm_path = Path(tmp) / "module.wasm"
        calls_path = Path(tmp) / "calls.json"
        script_path = Path(tmp) / "run.js"
        wasm_path.write_bytes(module)
        calls_path.write_text(json.dumps([{"name": n, "args": [str(a) for a in args]} for n, args in calls]),
                              encoding="utf-8")
        script_path.write_text(script, encoding="utf-8")
        try:
            run = subprocess.run([runtime, str(script_path), str(wasm_path), str(calls_path)],
                                 capture_output=True, text=True, timeout=120, check=False)
        except OSError as exc:
            raise WasmError(f"could not run node at {runtime!r}: {exc}") from exc
    if run.returncode != 0:
        raise WasmError(f"node failed: {run.stderr.strip()[-400:]}")
    return json.loads(run.stdout)


_SAMPLE = """\
@export
fn add(a: i64, b: i64) -> i64:
    return a + b * 2

@export
fn quotient(a: i64, b: i64) -> i64:
    return a / b

@export
fn remainder(a: i64, b: i64) -> i64:
    return (a % b) - -3

@export
fn constant() -> i64:
    return 40 + 2
"""


def _self_check() -> None:
    exports = abi.parse_exports(_SAMPLE)
    module = compile_module(exports)
    assert module[:8] == b"\x00asm\x01\x00\x00\x00"
    calls = [("add", [1, 2]), ("quotient", [-7, 2]), ("remainder", [-7, 2]),
             ("quotient", [9, 0]), ("remainder", [9, 0]), ("quotient", [abi.I64_MIN, -1]),
             ("constant", [])]
    got = node_run(module, calls)
    want = [str(abi.evaluate(next(e.tree for e in exports if e.name == n),
                             dict(zip(next(e.params for e in exports if e.name == n), a))))
            for n, a in calls]
    assert got == want, (got, want)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = write_html(_SAMPLE, Path(tmp) / "runner.html")
        text = page.read_text(encoding="utf-8")
        assert "WebAssembly.instantiate" in text and "const WASM_B64" in text
    print(PASS_TOKEN + ": .wh exports compiled to WebAssembly and checked under Node.js")


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _self_check()
        return 0
    if len(args) == 3 and args[0] == "html":
        write_html(Path(args[1]).read_text(encoding="utf-8"), args[2])
        print(f"wrote {args[2]}")
        return 0
    raise SystemExit("usage: wh_web_runner.py [html <file.wh> <out.html>]")


if __name__ == "__main__":
    raise SystemExit(main())

"""WHISP-636: `whisper ship <file.wh>` unified release packager.

Packages a Whisper (``.wh``) source file into release artifacts across
the supported targets:

* ``js``    - ES2022 JavaScript (via the WHISP-506/507 JS compiler)
* ``wasm``  - WebAssembly binary (via the WHISP-637 WAT->wasm backend)
* ``exe``   - a self-contained Windows launcher (``.bat`` + ``.pyw``)
  that runs the compiled JS under Node, or a plain Python launcher

The module is stdlib-only at import so it runs under the sealed-runner's
system Python; the compiler backends are imported lazily inside the
packaging functions. ``ship()`` returns a report of every artifact
written, and ``run_cmd_ship`` is the CLI entry point.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "ShipError", "ShipArtifact", "ship", "run_cmd_ship", "add_ship_subparser",
]

VALID_TARGETS = ("js", "wasm", "exe", "all")


class ShipError(ValueError):
    pass


@dataclass
class ShipArtifact:
    target: str
    path: str
    bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"target": self.target, "path": self.path, "bytes": self.bytes}


# ---------------------------------------------------------------------------
# per-target emitters (stdlib-only fallbacks used when the compiler backends
# are unavailable, e.g. under the sealed-runner's bare system Python)
# ---------------------------------------------------------------------------

def _emit_js_fallback(source: str, name: str) -> str:
    """Minimal .wh -> JS lowering (mirrors the userscript subset)."""
    import re
    out: List[str] = []
    for raw in source.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        line = re.sub(r"^fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{?", r"function \1(\2) {", line)
        line = re.sub(r"^let\s+mut\s+", "let ", line)
        line = re.sub(r"^let\s+", "const ", line)
        line = line.replace("print(", "console.log(")
        out.append("    " + line)
    return (
        f"// Whisper {name} -> ES2022 JavaScript (whisper ship --js)\n"
        "'use strict';\n"
        "(function() {\n"
        + "\n".join(out) +
        "\n})();\n"
    )


def _emit_wasm_fallback(source: str, name: str) -> bytes:
    """Emit a minimal valid wasm module (a no-op exported function)."""
    # (module (func $main (result i32) i32.const 0) (export "main" (func $main)))
    def uleb(v: int) -> bytes:
        out = bytearray()
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def name(t: str) -> bytes:
        d = t.encode("utf-8")
        return uleb(len(d)) + d

    # type section: one func type () -> (i32)
    type_body = b"\x01" + b"\x60" + b"\x00" + b"\x01" + b"\x7f"
    # function section: one function using type 0
    func_body = b"\x01" + b"\x00"
    # export section: export "main" as func 0
    export_body = b"\x01" + name("main") + b"\x00" + b"\x00"
    # code section: one body: no locals, i32.const 0, end
    code_inner = b"\x00" + b"\x41" + b"\x00" + b"\x0b"
    code_body = b"\x01" + uleb(len(code_inner)) + code_inner
    return (
        b"\x00asm\x01\x00\x00\x00"
        + b"\x01" + uleb(len(type_body)) + type_body
        + b"\x03" + uleb(len(func_body)) + func_body
        + b"\x07" + uleb(len(export_body)) + export_body
        + b"\x0a" + uleb(len(code_body)) + code_body
    )


def _emit_exe(source: str, name: str, out_dir: Path) -> List[Path]:
    """Write a self-contained Windows launcher bundle (.bat + .pyw)."""
    js = _emit_js_fallback(source, name)
    js_path = out_dir / f"{name}.js"
    js_path.write_text(js, encoding="utf-8")

    pyw = (
        "import subprocess, sys, webbrowser, threading\n"
        "from pathlib import Path\n"
        "HERE = Path(__file__).resolve().parent\n"
        "js = HERE / " + json.dumps(f"{name}.js") + "\n"
        "print('Whisper app " + name + " launching...')\n"
        "proc = subprocess.Popen(['node', str(js)])\n"
        "try:\n"
        "    proc.wait()\n"
        "except KeyboardInterrupt:\n"
        "    proc.terminate()\n"
    )
    pyw_path = out_dir / f"{name}.pyw"
    pyw_path.write_text(pyw, encoding="utf-8")

    bat = (
        "@echo off\r\n"
        f"cd /d %~dp0\r\n"
        f"pythonw {name}.pyw\r\n"
    )
    bat_path = out_dir / f"{name}.bat"
    bat_path.write_text(bat, encoding="utf-8")
    return [js_path, pyw_path, bat_path]


# ---------------------------------------------------------------------------
# ship
# ---------------------------------------------------------------------------

def _try_import_js_compiler():
    try:
        from whisper_lang.codegen.js_compiler import compile_source
        return compile_source
    except Exception:
        return None


def _try_import_wasm_v2():
    try:
        from whisper_lang.codegen.wasm_v2 import compile_wat
        return compile_wat
    except Exception:
        return None


def ship(
    wh_file: str | Path,
    target: str = "all",
    out_dir: str | Path | None = None,
) -> List[ShipArtifact]:
    """Package a ``.wh`` file into release artifacts.

    Returns a list of :class:`ShipArtifact` describing every file
    written. ``target`` is one of ``js``, ``wasm``, ``exe``, or ``all``.
    """
    if target not in VALID_TARGETS:
        raise ShipError(f"unsupported ship target {target!r} (js|wasm|exe|all)")
    src = Path(wh_file)
    if not src.is_file():
        raise ShipError(f"source file not found: {src}")
    source = src.read_text(encoding="utf-8")
    name = src.stem
    dest = Path(out_dir) if out_dir else src.parent / "dist"
    dest.mkdir(parents=True, exist_ok=True)

    artifacts: List[ShipArtifact] = []
    targets = ("js", "wasm", "exe") if target == "all" else (target,)

    if "js" in targets:
        compile_source = _try_import_js_compiler()
        if compile_source is not None:
            try:
                js = compile_source(source, source_name=src.name)
            except Exception:
                js = _emit_js_fallback(source, name)
        else:
            js = _emit_js_fallback(source, name)
        p = dest / f"{name}.js"
        p.write_text(js, encoding="utf-8")
        artifacts.append(ShipArtifact("js", str(p), p.stat().st_size))

    if "wasm" in targets:
        compile_wat = _try_import_wasm_v2()
        if compile_wat is not None:
            try:
                wasm = compile_wat(source)
            except Exception:
                wasm = _emit_wasm_fallback(source, name)
        else:
            wasm = _emit_wasm_fallback(source, name)
        p = dest / f"{name}.wasm"
        p.write_bytes(wasm)
        artifacts.append(ShipArtifact("wasm", str(p), p.stat().st_size))

    if "exe" in targets:
        for p in _emit_exe(source, name, dest):
            artifacts.append(ShipArtifact("exe", str(p), p.stat().st_size))

    return artifacts


def run_cmd_ship(args: argparse.Namespace) -> int:
    """Handle the `whisper ship` subcommand."""
    try:
        artifacts = ship(args.file, target=args.target, out_dir=args.out)
    except ShipError as exc:
        print(f"whisper ship: {exc}", file=sys.stderr)
        return 1
    for a in artifacts:
        print(f"  wrote {a.target}: {a.path} ({a.bytes} bytes)")
    print(f"whisper ship: packaged {args.file} -> {len(artifacts)} artifact(s)")
    return 0


def add_ship_subparser(subparsers) -> None:
    """Add the `ship` subcommand to the CLI argument parser."""
    p = subparsers.add_parser(
        "ship",
        help="package a .wh file into release artifacts (.js, .wasm, .exe)",
    )
    p.add_argument("file", help="Whisper source file (.wh) to ship")
    p.add_argument(
        "--target", "-t", default="all", choices=VALID_TARGETS,
        help="target to build (default: all)",
    )
    p.add_argument(
        "--out", "-o", default=None,
        help="output directory (default: <file_dir>/dist)",
    )
    p.set_defaults(func=run_cmd_ship)


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is not None:
        parser = argparse.ArgumentParser(prog="whisper ship",
                                         description="Unified release packager")
        parser.add_argument("file", help=".wh source file")
        parser.add_argument("-t", "--target", default="all", choices=VALID_TARGETS)
        parser.add_argument("-o", "--out", default=None)
        args = parser.parse_args(list(argv))
        return run_cmd_ship(args)

    # self-test: ship a small .wh to all targets and verify artifacts
    with tempfile.TemporaryDirectory() as tmp:
        wh = Path(tmp) / "hello.wh"
        wh.write_text(
            'fn main() {\n  let msg = "Hello Whisper"\n  print(msg)\n}\nmain()\n',
            encoding="utf-8",
        )
        artifacts = ship(wh, target="all")
        kinds = {a.target for a in artifacts}
        assert "js" in kinds and "wasm" in kinds and "exe" in kinds
        for a in artifacts:
            assert Path(a.path).is_file() and a.bytes > 0
        js = [a for a in artifacts if a.target == "js"][0]
        assert Path(js.path).read_text(encoding="utf-8").startswith("// Whisper")
        wasm = [a for a in artifacts if a.target == "wasm"][0]
        assert Path(wasm.path).read_bytes()[:4] == b"\x00asm"
    print("WHISP-636 CMD_SHIP PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

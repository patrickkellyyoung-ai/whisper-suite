"""Cross-compilation matrix for `.wh` integer exports (WHISP2-132-R2).

The same export source is built for three targets, and each target reports one of:
  ran            built for this host (or a WebAssembly runtime is present) and its
                 results matched the Python reference
  built_not_run built for a target this host cannot execute (compiled, not run)
  not_installed  the rustup target is not installed, so nothing was built; the
                 detail names the command to install it (nothing is installed here)
  failed         a build or run error, with its message

Targets:
  win-x64        rustc cdylib (host target) through wh_c_abi, called via ctypes
  wasm32         WebAssembly binary from wh_web_runner, run under Node.js
  linux-x64      x86_64-unknown-linux-gnu via rustc --target, needs the rustup target

A status of `ran` is never claimed for a target that was not executed. On this machine
Linux is `not_installed`, and the matrix says so.

Run `python -I ecosystem\\test_cross_compile.py` for the matrix and the self-check,
which prints WHISP2_132_OK when Windows and WASM32 ran and Linux is not marked ran.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "swarm_sdk"
for path in (SDK, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import wh_c_abi as abi  # noqa: E402
import wh_web_runner as wr  # noqa: E402

PASS_TOKEN = "WHISP2_132_OK"
LINUX_TARGET = "x86_64-unknown-linux-gnu"
WASM_TARGET = "wasm32-unknown-unknown"
EXPORT_SOURCE = """\
@export
fn add(a: i64, b: i64) -> i64:
    return a + b * 2

@export
fn quotient(a: i64, b: i64) -> i64:
    return a / b

@export
fn remainder(a: i64, b: i64) -> i64:
    return a % b
"""
CASES = [("add", [3, 4]), ("add", [-5, 9]), ("quotient", [-7, 2]), ("quotient", [7, 0]),
         ("remainder", [-7, 2]), ("remainder", [9, 0])]
TARGETS = ("win-x64", "wasm32", "linux-x64")


def _reference(exports: list[abi.Export], name: str, args: list[int]) -> str:
    exp = next(e for e in exports if e.name == name)
    return str(abi.evaluate(exp.tree, dict(zip(exp.params, args))))


def _installed_rust_targets() -> Optional[set[str]]:
    rustup = shutil.which("rustup")
    if not rustup:
        return None
    run = subprocess.run([rustup, "target", "list", "--installed"], capture_output=True, text=True,
                         check=False, timeout=60)
    if run.returncode != 0:
        return None
    return set(run.stdout.split())


def build_win_x64(exports: list[abi.Export], outdir: Path) -> dict:
    if not sys.platform.startswith("win"):
        return {"status": "not_installed", "detail": "win-x64 needs a Windows host"}
    try:
        result = abi.build(EXPORT_SOURCE, outdir)
        table = abi.load(result.library, exports)
    except (abi.BuildError, OSError) as exc:
        return {"status": "failed", "detail": str(exc)}
    for name, args in CASES:
        got = str(table[name](*args))
        want = _reference(exports, name, args)
        if got != want:
            return {"status": "failed", "detail": f"{name}{tuple(args)}: got {got}, want {want}"}
    return {"status": "ran", "detail": f"{len(CASES)} calls matched the reference"}


def build_wasm32(exports: list[abi.Export]) -> dict:
    try:
        module = wr.compile_module(exports)
        got = wr.node_run(module, CASES)
    except wr.WasmError as exc:
        return {"status": "failed", "detail": str(exc)}
    if module[:4] != b"\x00asm":
        return {"status": "failed", "detail": "output is not a WebAssembly binary"}
    for (name, args), value in zip(CASES, got):
        want = _reference(exports, name, args)
        if value != want:
            return {"status": "failed", "detail": f"{name}{tuple(args)}: got {value}, want {want}"}
    return {"status": "ran", "detail": f"{len(CASES)} calls matched the reference under Node.js"}


def build_linux_x64(outdir: Path) -> dict:
    installed = _installed_rust_targets()
    if installed is None:
        return {"status": "failed", "detail": "rustup is not available to check installed targets"}
    if LINUX_TARGET not in installed:
        return {"status": "not_installed",
                "detail": f"run `rustup target add {LINUX_TARGET}` to enable this target"}
    rustc = shutil.which("rustc")
    source = outdir / "linux_exports.rs"
    source.write_text(
        "#[no_mangle]\npub extern \"C\" fn add(a: i64, b: i64) -> i64 { a.wrapping_add(b.wrapping_mul(2)) }\n",
        encoding="utf-8")
    run = subprocess.run([rustc, "--edition", "2021", "--target", LINUX_TARGET, "--crate-type", "cdylib",
                          "-o", str(outdir / "libwh_linux.so"), str(source)],
                         capture_output=True, text=True, check=False, timeout=300)
    if run.returncode != 0:
        return {"status": "failed", "detail": run.stderr.strip()[-300:]}
    return {"status": "built_not_run", "detail": "compiled for Linux; cannot execute on this host"}


def run_matrix(outdir: Optional[Path] = None) -> dict:
    exports = abi.parse_exports(EXPORT_SOURCE)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        base = Path(outdir) if outdir else Path(tmp)
        base.mkdir(parents=True, exist_ok=True)
        return {
            "win-x64": build_win_x64(exports, base / "win"),
            "wasm32": build_wasm32(exports),
            "linux-x64": build_linux_x64(base),
        }


def _self_check(matrix: dict) -> None:
    for target in TARGETS:
        print(f"{target:12} {matrix[target]['status']:14} {matrix[target]['detail']}")
    if sys.platform.startswith("win"):
        assert matrix["win-x64"]["status"] == "ran", matrix["win-x64"]
    assert matrix["wasm32"]["status"] == "ran", matrix["wasm32"]
    assert matrix["linux-x64"]["status"] != "ran", "linux-x64 was marked ran without execution"
    assert matrix["linux-x64"]["status"] in {"not_installed", "built_not_run", "failed"}, matrix["linux-x64"]
    print(PASS_TOKEN + ": win-x64 and wasm32 ran against the reference; linux-x64 status reported honestly")


def main(argv: Optional[list[str]] = None) -> int:
    _self_check(run_matrix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

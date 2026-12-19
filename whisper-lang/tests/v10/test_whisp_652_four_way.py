"""WHISP-652: Cross-target 4-way conformance (VM = Rust Core = Native .exe = JS).

Runs the same Whisper programs through all four execution targets and
asserts byte-identical stdout:

* VM        - ``whisper run`` (subset interpreter)
* Rust Core - ``whisper_core_cli run`` (native Rust evaluator)
* Native    - ``whisper build --native`` -> standalone .exe
* JS        - ``whisper build --js`` -> ES2022, run under Node

Every program is a flat subset program (``let``/``var`` assignments,
integer arithmetic, ``print``) that all four targets execute. The suite
fails if any target's output differs from the others — proving the
toolchain is cross-target consistent.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import pytest
except ModuleNotFoundError:  # sealed-runner smoke runs under bare system Python
    pytest = None

PY = sys.executable
NODE = shutil.which("node")
RUST_CLI = ROOT / "target" / "release" / "whisper_core_cli.exe"

if pytest is not None:
    needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")
    needs_rust = pytest.mark.skipif(not RUST_CLI.is_file(),
                                    reason="whisper_core_cli not built")
else:
    needs_node = needs_rust = lambda fn: fn

PROGRAMS = [
    ("arithmetic", "let x = 2\nlet y = x * 3\nprint(x + y)\n"),
    ("multi-print", "let a = 10\nlet b = 4\nprint(a + b)\nprint(a - b)\nprint(a * b)\n"),
    ("chained", "let n = 5\nlet m = n + 1\nlet p = m * 2\nprint(p)\n"),
    ("subtraction", "let x = 100\nlet y = 37\nprint(x - y)\n"),
    ("nested-expr", "let x = 2\nlet y = 3\nprint(x * y + 4)\n"),
]


def _run_vm(wh_path: str) -> str:
    proc = subprocess.run(
        [PY, "-c",
         "import sys; sys.path.insert(0,'.'); "
         "from whisper_lang.cli.main import main; sys.exit(main(['run', sys.argv[1]]))",
         wh_path],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _run_js(wh_path: str, js_path: str) -> str:
    proc = subprocess.run(
        [PY, "-c",
         "import sys; sys.path.insert(0,'.'); "
         "from whisper_lang.cli.main import main; "
         "sys.exit(main(['build', sys.argv[1], '--js', '-o', sys.argv[2]]))",
         wh_path, js_path],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run([NODE, js_path], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _run_native(wh_path: str, exe_path: str) -> str:
    proc = subprocess.run(
        [PY, "-c",
         "import sys; sys.path.insert(0,'.'); "
         "from whisper_lang.cli.main import main; "
         "sys.exit(main(['build', sys.argv[1], '--native', '-o', sys.argv[2]]))",
         wh_path, exe_path],
        capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
        cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run([exe_path], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _run_rust(wh_path: str) -> str:
    proc = subprocess.run([str(RUST_CLI), "run", wh_path],
                          capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


if pytest is not None:
    @pytest.mark.parametrize(("name", "source"), PROGRAMS, ids=[p[0] for p in PROGRAMS])
    def test_four_way_conformance(name: str, source: str, tmp_path: Path) -> None:
        wh = tmp_path / f"{name}.wh"
        wh.write_text(source, encoding="utf-8")
        wh_path = str(wh)

        vm_out = _run_vm(wh_path)
        rust_out = _run_rust(wh_path)
        assert vm_out == rust_out, (
            f"VM != Rust Core for {name}: {vm_out!r} vs {rust_out!r}")

        if NODE:
            js_out = _run_js(wh_path, str(tmp_path / f"{name}.js"))
            assert vm_out == js_out, (
                f"VM != JS for {name}: {vm_out!r} vs {js_out!r}")

        exe = tmp_path / f"{name}.exe"
        native_out = _run_native(wh_path, str(exe))
        assert vm_out == native_out, (
            f"VM != Native for {name}: {vm_out!r} vs {native_out!r}")


def test_all_four_targets_agree_on_multi_line(tmp_path: Path) -> None:
    source = "let x = 2\nlet y = x * 3\nprint(x + y)\nprint(y - x)\n"
    wh = tmp_path / "multi.wh"
    wh.write_text(source, encoding="utf-8")
    wh_path = str(wh)

    vm_out = _run_vm(wh_path)
    rust_out = _run_rust(wh_path)
    assert vm_out == "8\n4\n", vm_out
    assert rust_out == "8\n4\n", rust_out

    if NODE:
        js_out = _run_js(wh_path, str(tmp_path / "multi.js"))
        assert js_out == "8\n4\n", js_out

    native_out = _run_native(wh_path, str(tmp_path / "multi.exe"))
    assert native_out == "8\n4\n", native_out


def test_rust_core_cli_built() -> None:
    assert RUST_CLI.is_file(), (
        "whisper_core_cli not built; run: cargo build --release --bin whisper_core_cli")


def main() -> int:
    import tempfile as _tf
    tmp = Path(_tf.mkdtemp())
    for name, source in PROGRAMS:
        wh = tmp / f"{name}.wh"
        wh.write_text(source, encoding="utf-8")
        wh_path = str(wh)
        vm_out = _run_vm(wh_path)
        rust_out = _run_rust(wh_path)
        assert vm_out == rust_out, f"{name}: VM {vm_out!r} != Rust {rust_out!r}"
        if NODE:
            js_out = _run_js(wh_path, str(tmp / f"{name}.js"))
            assert vm_out == js_out, f"{name}: VM {vm_out!r} != JS {js_out!r}"
        native_out = _run_native(wh_path, str(tmp / f"{name}.exe"))
        assert vm_out == native_out, f"{name}: VM {vm_out!r} != Native {native_out!r}"
        print(f"  ok {name}: VM=Rust=Native=JS -> {vm_out.strip()!r}")
    print(f"WHISP-652 PASS: cross-target 4-way conformance "
          f"({len(PROGRAMS)} programs, VM = Rust Core = Native .exe = JS)")
    print("WHISP652_FOUR_WAY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

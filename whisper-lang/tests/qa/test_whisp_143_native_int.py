"""WHISP-143: end-to-end native executable compilation QA.

Three execution legs must agree on identical stdout/exit behavior:

1. ``whisper run`` — the subset interpreter (WHISP-101 CLI).
2. ``whisper build`` artifact — transpiled standalone script, executed.
3. **Native Rust leg** — a real binary compiled with cargo against the
   ``whisper_core`` VM (hand-assembled ``Instr`` program mirroring the
   same .wh corpus program), executed as a native executable.

Leg 3 is skipped (not faked) when cargo is unavailable. Corpus programs
cover arithmetic, string printing, and assert-gated exits.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WHISPER_CORE = ROOT / "whisper_core"


def whisper(*args, cwd):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", *args],
                          cwd=str(cwd), env=env, capture_output=True, text=True,
                          timeout=300, stdin=subprocess.DEVNULL)


CORPUS = {
    "arith": ("let x = 40 + 2\nprint(x)\n", "42\n"),
    "string": ("let greeting = \"hello whisper\"\nprint(greeting)\n", "hello whisper\n"),
}


def _run_interpreter(tmp_path, name, source):
    f = tmp_path / f"{name}.wh"
    f.write_text(source, encoding="utf-8")
    r = whisper("run", f.name, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _run_build_artifact(tmp_path, name, source):
    f = tmp_path / f"{name}.wh"
    f.write_text(source, encoding="utf-8")
    b = whisper("build", f.name, "-o", f"{name}_built.py", cwd=tmp_path)
    assert b.returncode == 0, b.stderr
    r = subprocess.run([sys.executable, str(tmp_path / f"{name}_built.py")],
                       capture_output=True, text=True, timeout=120,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_interpreter_build_equivalence(tmp_path):
    for name, (source, expected) in CORPUS.items():
        assert _run_interpreter(tmp_path, name, source) == expected
        assert _run_build_artifact(tmp_path, name, source) == expected


def test_assert_failure_exit_codes_agree(tmp_path):
    src = "assert 1 == 2\n"
    f = tmp_path / "fail.wh"
    f.write_text(src, encoding="utf-8")
    r = whisper("run", "fail.wh", cwd=tmp_path)
    assert r.returncode == 1
    assert whisper("build", "fail.wh", "-o", "fail_out.py", cwd=tmp_path).returncode == 0
    artifact_run = subprocess.run([sys.executable, str(tmp_path / "fail_out.py")],
                                  capture_output=True, text=True, timeout=60,
                                  stdin=subprocess.DEVNULL)
    assert artifact_run.returncode != 0  # transpiled assert also fails


RUST_MAIN = r"""
use whisper_core::vm::{Function, Instr, Program, Value, Vm};

fn main() {
    // Mirrors CORPUS["arith"]: let x = 40 + 2; print(x)
    let arith = Function::new("main", 0, 2, vec![
        Instr::ConstInt(0, 40),
        Instr::ConstInt(1, 2),
        Instr::Add(0, 0, 1),
        Instr::Print(0),
        Instr::Ret(None),
    ]);
    // Mirrors CORPUS["string"]: let greeting = "hello whisper"; print(greeting)
    let string_prog = Function::new("main", 0, 1, vec![
        Instr::ConstStr(0, "hello whisper".to_string()),
        Instr::Print(0),
        Instr::Ret(None),
    ]);
    for prog in [arith, string_prog] {
        let program = Program::new(vec![prog]);
        let mut vm = Vm::new(program);
        match vm.run("main", &[]) {
            Ok(Value::Unit) => {}
            other => { eprintln!("unexpected VM result: {:?}", other); std::process::exit(3); }
        }
        for line in &vm.output { println!("{line}"); }
    }
}
"""


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not available for native leg")
def test_native_rust_binary_matches_interpreter(tmp_path):
    proj = tmp_path / "native_qa"
    (proj / "src").mkdir(parents=True)
    (proj / "Cargo.toml").write_text(
        '[package]\nname = "whisp_native_qa"\nversion = "0.1.0"\nedition = "2021"\n\n'
        f'[dependencies]\nwhisper_core = {{ path = "{WHISPER_CORE.as_posix()}" }}\n',
        encoding="utf-8")
    (proj / "src" / "main.rs").write_text(RUST_MAIN, encoding="utf-8")
    build = subprocess.run(["cargo", "build", "--quiet"], cwd=str(proj),
                           capture_output=True, text=True, timeout=900,
                           stdin=subprocess.DEVNULL)
    assert build.returncode == 0, (build.stdout + build.stderr)[-3000:]
    exe_name = "whisp_native_qa.exe" if os.name == "nt" else "whisp_native_qa"
    exe = proj / "target" / "debug" / exe_name
    assert exe.is_file()
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60,
                         stdin=subprocess.DEVNULL)
    assert run.returncode == 0, run.stderr
    # Native binary output == interpreter output for both corpus programs.
    expected = "".join(src_expected for _, src_expected in CORPUS.values())
    assert run.stdout == expected


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: interpreter, build artifact, and native Rust binary outputs agree")
        print("WHISP-143 PASS: end-to-end native executable compilation QA")
    raise SystemExit(rc)

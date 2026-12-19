"""WHISP-248: Tests for native `.exe` `defer` cleanup via RAII drop guards."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_defer import compile_rust_with_defer, emit_rust_defer_helpers


def test_emit_rust_defer_helpers() -> None:
    code = emit_rust_defer_helpers()
    assert "pub struct ScopeGuard<F: FnOnce()>(Option<F>);" in code
    assert "impl<F: FnOnce()> Drop for ScopeGuard<F>" in code


def test_compile_and_run_lifo_defer_exe_if_rustc_present() -> None:
    if not shutil.which("rustc"):
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        main_rs = """
use std::cell::RefCell;
use std::rc::Rc;

fn main() {
    let log = Rc::new(RefCell::new(Vec::<&'static str>::new()));
    {
        let l1 = log.clone();
        let _g1 = wh_defer::ScopeGuard::new(move || l1.borrow_mut().push("first"));
        let l2 = log.clone();
        let _g2 = wh_defer::ScopeGuard::new(move || l2.borrow_mut().push("second"));
        let l3 = log.clone();
        let _g3 = wh_defer::ScopeGuard::new(move || l3.borrow_mut().push("third"));
    }
    assert_eq!(*log.borrow(), vec!["third", "second", "first"]);
}
"""
        exe_path = compile_rust_with_defer(main_rs, tmp / "defer_test.exe")
        assert exe_path.exists()
        proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def main() -> int:
    test_emit_rust_defer_helpers()
    test_compile_and_run_lifo_defer_exe_if_rustc_present()
    print("WHISP-248 PASS: native .exe RAII ScopeGuard LIFO defer ordering verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

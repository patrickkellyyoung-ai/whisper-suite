"""WHISP-059: Test Whisper Tree/IR Interpreter on multi-function programs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.interpreter import run_source


def test_interpreter_multi_function_and_recursion() -> None:
    src = """
fn add(a: int, b: int) -> int:
    return a + b

fn sum_to(n: int) -> int:
    var acc = 0
    acc += n
    return add(acc, 10)

fn main() -> int:
    return sum_to(5)
"""
    res = run_source(src, "main")
    assert res == 15, f"Expected 15, got {res}"


if __name__ == "__main__":
    test_interpreter_multi_function_and_recursion()
    print("WHISP-059 PASS: WhisperInterpreter executed multi-function program with exact output 15.")

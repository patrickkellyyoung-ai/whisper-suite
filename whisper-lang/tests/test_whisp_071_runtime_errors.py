"""Tests for WHISP-071 (whisper_lang/vm/errors.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.vm.errors import StackFrame, WhisperRuntimeError, format_runtime_error


def test_runtime_error_stack_traces() -> None:
    frames = [
        StackFrame("main.wh", 12, "main"),
        StackFrame("math.wh", 4, "divide"),
    ]
    div_err = WhisperRuntimeError("ZeroDivisionError", "division by zero", frames)
    out = format_runtime_error(div_err)
    assert 'File "main.wh", line 12, in main' in out
    assert 'File "math.wh", line 4, in divide' in out
    assert "ZeroDivisionError: division by zero" in out

    idx_err = WhisperRuntimeError("IndexError", "index 5 out of bounds for length 3", frames)
    assert "IndexError: index 5 out of bounds" in format_runtime_error(idx_err)


if __name__ == "__main__":
    test_runtime_error_stack_traces()
    print("WHISP-071 PASS: vm/errors.py formatted .wh file:line stack traces")
"""Tests for WHISP-090 (whisper_lang/runtime/c_ffi.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.runtime.c_ffi import (
    CFFIBridge,
    CFunctionDecl,
    UnsafeFFIError,
    default_c_stdlib,
)


def test_c_ffi_stdlib_call_and_unsafe_boundary() -> None:
    bridge = CFFIBridge()
    bridge.declare(CFunctionDecl(default_c_stdlib(), "abs", ["i32"], "i32"))
    bridge.declare(CFunctionDecl(default_c_stdlib(), "strlen", ["cstr"], "u64"))

    # Safe call without unsafe=True must be rejected
    try:
        bridge.call("abs", -42, unsafe=False)
        raise AssertionError("Expected UnsafeFFIError")
    except UnsafeFFIError:
        pass

    assert bridge.call("abs", -42, unsafe=True) == 42
    assert bridge.call("strlen", b"whisper", unsafe=True) == 7


if __name__ == "__main__":
    test_c_ffi_stdlib_call_and_unsafe_boundary()
    print("WHISP-090 PASS: c_ffi.py invoked C stdlib symbols with unsafe boundary")
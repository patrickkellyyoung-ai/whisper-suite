"""Tests for WHISP-054 (whisper_lang/ir/lower_module.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.ir.lower_module import HIRFunction, HIRModule, lower_module


def test_lower_multi_function_module() -> None:
    hir = HIRModule(
        name="demo",
        functions=[
            HIRFunction("add", ["a", "b"], [("var", ("a",)), ("var", ("b",)), ("add", ()), ("ret", ())]),
            HIRFunction("main", [], [("const", (3,)), ("const", (4,)), ("call", ("add", 2)), ("ret", ())]),
        ],
    )
    wir = lower_module(hir)
    assert set(wir.functions.keys()) == {"add", "main"}
    assert wir.functions["main"].instrs[2].op == "CALL"
    assert wir.functions["add"].instrs[-1].op == "RET"


if __name__ == "__main__":
    test_lower_multi_function_module()
    print("WHISP-054 PASS: lower_module.py lowered multi-function HIR to verified WIR")
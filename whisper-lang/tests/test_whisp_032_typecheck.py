"""Acceptance test for WHISP-032: Static type checker & expected-vs-actual diagnostics."""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from whisper_lang.sema.typecheck import SourceSpan, StaticTypeChecker, TypeEnv  # noqa: E402


def test_typechecker_accepts_valid_program() -> None:
    env = TypeEnv()
    env.structs["Point"] = {"x": "int", "y": "int"}
    env.vars["p"] = "Point"

    stmts = [
        {"kind": "let", "name": "a", "type": "int", "value": {"kind": "lit", "type": "int"}, "span": SourceSpan(1, 1)},
        {
            "kind": "fn",
            "name": "add",
            "params": [("x", "int"), ("y", "int")],
            "return_type": "int",
            "body": [
                {
                    "kind": "return",
                    "value": {
                        "kind": "binop",
                        "op": "+",
                        "left": {"kind": "var", "name": "x"},
                        "right": {"kind": "var", "name": "y"},
                    },
                }
            ],
        },
        {
            "kind": "if",
            "cond": {
                "kind": "binop",
                "op": "<",
                "left": {"kind": "member", "object": {"kind": "var", "name": "p"}, "field": "x"},
                "right": {"kind": "call", "callee": "add", "args": [{"kind": "var", "name": "a"}, {"kind": "lit", "type": "int"}]},
            },
            "then": [],
        },
    ]

    diags = StaticTypeChecker().check_program(stmts, env)
    assert diags == []


def test_typechecker_rejects_mismatches_with_exact_expected_actual_spans() -> None:
    env = TypeEnv()
    env.structs["Point"] = {"x": "int"}
    env.vars["p"] = "Point"

    stmts = [
        # 1. Assignment mismatch
        {"kind": "let", "name": "n", "type": "int", "value": {"kind": "lit", "type": "str"}, "span": SourceSpan(2, 5)},
        # 2. Arithmetic mismatch
        {
            "kind": "expr",
            "expr": {
                "kind": "binop",
                "op": "+",
                "left": {"kind": "lit", "type": "int"},
                "right": {"kind": "lit", "type": "bool"},
                "span": SourceSpan(3, 10),
            },
        },
        # 3. Boolean condition mismatch
        {"kind": "if", "cond": {"kind": "lit", "type": "int", "span": SourceSpan(4, 4)}, "then": []},
        # 4. Return type mismatch + call arg mismatch
        {
            "kind": "fn",
            "name": "f",
            "params": [("a", "int")],
            "return_type": "bool",
            "body": [{"kind": "return", "value": {"kind": "lit", "type": "str"}, "span": SourceSpan(6, 5)}],
        },
        {"kind": "expr", "expr": {"kind": "call", "callee": "f", "args": [{"kind": "lit", "type": "str", "span": SourceSpan(7, 3)}]}},
        # 5. Unknown member access
        {"kind": "expr", "expr": {"kind": "member", "object": {"kind": "var", "name": "p"}, "field": "z", "span": SourceSpan(8, 1)}},
    ]

    diags = StaticTypeChecker().check_program(stmts, env)
    assert len(diags) == 6
    assert (diags[0].code, diags[0].expected, diags[0].actual, diags[0].span) == ("E_TYPE_MISMATCH", "int", "str", SourceSpan(2, 5))
    assert (diags[1].code, diags[1].expected, diags[1].actual, diags[1].span) == ("E_ARITH_TYPE", "int|float", "int,bool", SourceSpan(3, 10))
    assert (diags[2].code, diags[2].expected, diags[2].actual, diags[2].span) == ("E_COND_NOT_BOOL", "bool", "int", SourceSpan(4, 4))
    assert (diags[3].code, diags[3].expected, diags[3].actual, diags[3].span) == ("E_RETURN_MISMATCH", "bool", "str", SourceSpan(6, 5))
    assert (diags[4].code, diags[4].expected, diags[4].actual, diags[4].span) == ("E_ARG_TYPE", "int", "str", SourceSpan(7, 3))
    assert (diags[5].code, diags[5].expected, diags[5].actual, diags[5].span) == ("E_UNKNOWN_FIELD", "field of Point", "z", SourceSpan(8, 1))


if __name__ == "__main__":
    test_typechecker_accepts_valid_program()
    test_typechecker_rejects_mismatches_with_exact_expected_actual_spans()
    print("WHISP-032 PASS: static type checker verified expected/actual diagnostics and spans.")

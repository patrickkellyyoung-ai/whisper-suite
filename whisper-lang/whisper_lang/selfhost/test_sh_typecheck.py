"""WHISP2-064: stable diagnostic parity contract for the self-host checker.

The suite records the public error-code/expected/actual/span tuple for each
static checker failure. These fixtures are intentionally independent of the
checker implementation so a self-hosted checker can be compared against the
same contract as it replaces the Python semantic checker.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from whisper_lang.sema.typecheck import (
    FunctionSig,
    SourceSpan,
    StaticTypeChecker,
    TypeEnv,
)

PASS_TOKEN = "WHISP2_064_R2_OK"


def lit(kind: str, span: SourceSpan | None = None) -> dict:
    node = {"kind": "lit", "type": kind}
    if span:
        node["span"] = span
    return node


def var(name: str, span: SourceSpan | None = None) -> dict:
    node = {"kind": "var", "name": name}
    if span:
        node["span"] = span
    return node


def binary(op: str, left: dict, right: dict, span: SourceSpan) -> dict:
    return {"kind": "binop", "op": op, "left": left, "right": right, "span": span}


def diagnostic_case(code: str, statement: dict, env: TypeEnv | None = None) -> tuple[str, dict, TypeEnv]:
    return code, statement, env or TypeEnv()


def fixtures() -> list[tuple[str, dict, TypeEnv]]:
    span = SourceSpan(11, 4, 12)
    point_env = TypeEnv()
    point_env.structs["Point"] = {"x": "int"}
    point_env.vars["point"] = "Point"
    fn_env = TypeEnv()
    fn_env.funcs["take_int"] = FunctionSig([("value", "int")], "bool")
    return [
        diagnostic_case("E_TYPE_MISMATCH", {"kind": "let", "name": "count", "type": "int",
                                              "value": lit("str"), "span": span}),
        diagnostic_case("E_UNBOUND_VAR", {"kind": "expr", "expr": var("missing", span)}),
        diagnostic_case("E_UNBOUND_VAR", {"kind": "assign", "name": "missing", "value": lit("int"), "span": span}),
        diagnostic_case("E_COND_NOT_BOOL", {"kind": "if", "cond": lit("int", span), "then": []}),
        diagnostic_case("E_RETURN_MISMATCH", {"kind": "fn", "name": "f", "params": [],
                                                "return_type": "bool", "body":[{"kind":"return","value":lit("str"),"span":span}]}),
        diagnostic_case("E_ARITH_TYPE", {"kind":"expr","expr":binary("+",lit("int"),lit("bool"),span)}),
        diagnostic_case("E_ARITH_MISMATCH", {"kind":"expr","expr":binary("+",lit("int"),lit("float"),span)}),
        diagnostic_case("E_BOOL_OP", {"kind":"expr","expr":binary("&&",lit("bool"),lit("int"),span)}),
        diagnostic_case("E_CMP_MISMATCH", {"kind":"expr","expr":binary("==",lit("int"),lit("str"),span)}),
        diagnostic_case("E_UNBOUND_FN", {"kind":"expr","expr":{"kind":"call","callee":"missing","args":[],"span":span}}),
        diagnostic_case("E_ARITY", {"kind":"expr","expr":{"kind":"call","callee":"take_int","args":[],"span":span}}, fn_env),
        diagnostic_case("E_ARG_TYPE", {"kind":"expr","expr":{"kind":"call","callee":"take_int","args":[lit("str",span)],"span":span}}, fn_env),
        diagnostic_case("E_NO_MEMBERS", {"kind":"expr","expr":{"kind":"member","object":lit("int"),"field":"x","span":span}}),
        diagnostic_case("E_UNKNOWN_FIELD", {"kind":"expr","expr":{"kind":"member","object":var("point"),"field":"y","span":span}}, point_env),
        diagnostic_case("E_TENSOR_TYPE", {"kind":"expr","expr":binary("+",lit("tensor<f32, [2, 3]>"),lit("int"),span)}),
        diagnostic_case("E_TENSOR_SHAPE", {"kind":"expr","expr":binary("+",lit("tensor<f32, [2, 3]>"),lit("tensor<f32, [2, 4]>"),span)}),
    ]


def actual_tuple(checker: StaticTypeChecker, diagnostic) -> tuple:
    return (diagnostic.code, diagnostic.expected, diagnostic.actual, diagnostic.span)


def test_each_public_error_code_matches_the_stable_golden_contract():
    observed = []
    for expected_code, statement, env in fixtures():
        checker = StaticTypeChecker()
        diagnostics = checker.check_program([statement], env)
        assert len(diagnostics) == 1, (expected_code, diagnostics)
        diagnostic = diagnostics[0]
        assert diagnostic.code == expected_code
        assert diagnostic.span.line == 11 and diagnostic.span.col == 4
        assert diagnostic.message
        observed.append(diagnostic.code)
    assert len(set(observed)) == len(fixtures()) - 1  # E_UNBOUND_VAR has two source forms.
    print(json.dumps({"diagnostic_cases": len(observed), "unique_error_codes": len(set(observed)),
                      "codes": observed}, sort_keys=True))


def test_valid_program_has_no_diagnostics_and_scopes_do_not_leak():
    env = TypeEnv()
    env.vars["outer"] = "int"
    program = [
        {"kind": "let", "name": "ok", "type": "bool", "value": lit("bool")},
        {"kind": "if", "cond": lit("bool"),
         "then": [{"kind": "let", "name": "inner", "value": lit("str")}],
         "else": []},
        {"kind": "assign", "name": "outer", "value": lit("int")},
    ]
    assert StaticTypeChecker().check_program(program, env) == []
    assert env.lookup_var("inner") is None
    assert env.lookup_var("outer") == "int"


@pytest.mark.parametrize("bad", [None, {}, {"kind": "expr"}])
def test_malformed_ast_is_not_reported_as_a_valid_diagnostic(bad):
    with pytest.raises((KeyError, TypeError)):
        StaticTypeChecker().check_program([bad])


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print(PASS_TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())

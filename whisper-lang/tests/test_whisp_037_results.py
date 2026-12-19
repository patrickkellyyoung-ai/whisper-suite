"""WHISP-037 Result constructors and `?` propagation semantic checks."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.results import (  # noqa: E402
    FunctionResultContext,
    ResultChecker,
    ResultOperation,
    ResultType,
    ResultTypeError,
)


def test_nested_result_types_parse_without_splitting_inner_commas():
    parsed = ResultType.parse("Result<Map<String, Int>, IoError>")
    assert parsed == ResultType("Map<String, Int>", "IoError")
    assert str(parsed) == "Result<Map<String, Int>, IoError>"


def test_ok_and_error_constructors_validate_their_respective_payloads():
    checker = ResultChecker()
    expected = "Result<User, IoError>"
    assert checker.check_constructor("Ok", "User", expected) == []
    assert checker.check_constructor("Error", "IoError", expected) == []
    assert checker.check_constructor("Ok", "IoError", expected)[0].code == "E_RESULT_PAYLOAD_TYPE"
    assert checker.check_constructor("Error", "User", expected)[0].code == "E_RESULT_PAYLOAD_TYPE"
    assert checker.check_constructor("Maybe", "User", expected)[0].code == "E_RESULT_VARIANT"


def test_question_propagation_requires_result_operand_and_result_return():
    checker = ResultChecker()
    assert checker.check_propagation("Result<Int, IoError>", "Result<String, IoError>") == []
    non_result = checker.check_propagation("Result<Int, IoError>", "String", function="plain")
    assert non_result[0].code == "E_TRY_NON_RESULT_RETURN"
    assert "plain" in non_result[0].function
    non_result_operand = checker.check_propagation("Int", "Result<String, IoError>")
    assert non_result_operand[0].code == "E_TRY_NON_RESULT_OPERAND"
    mismatched_error = checker.check_propagation("Result<Int, ParseError>",
                                                 "Result<String, IoError>")
    assert mismatched_error[0].code == "E_TRY_ERROR_TYPE"


def test_function_validation_collects_constructor_and_try_diagnostics():
    function = FunctionResultContext(
        "load_user", "Result<User, IoError>",
        operations=(
            ResultOperation("ok", "User", line=4),
            ResultOperation("error", "ParseError", line=5),
            ResultOperation("try", "Result<Int, ParseError>", line=6, col=18),
        ),
    )
    diagnostics = ResultChecker().check_function(function)
    assert [item.code for item in diagnostics] == ["E_RESULT_PAYLOAD_TYPE", "E_TRY_ERROR_TYPE"]
    assert [item.line for item in diagnostics] == [5, 6]


def test_try_operator_scan_ignores_line_comments_and_quoted_text():
    source = 'let s = "not ? propagation"\nlet x = fetch()? // trailing ?\n// ignored ?\n'
    assert ResultChecker.find_try_operators(source) == [(2, 16)]


def test_invalid_result_type_and_unknown_operation_are_reported():
    with pytest.raises(ResultTypeError, match="exactly two"):
        ResultType.parse("Result<Int, String, Bool>")
    diagnostics = ResultChecker().check_function(FunctionResultContext(
        "bad", "Int", (ResultOperation("unknown", "Int"),)))
    assert diagnostics[0].code == "E_RESULT_OPERATION"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("WHISP-037_RESULTS_TESTS_OK")
    raise SystemExit(rc)

"""Acceptance tests for WHISP-459: ``std.expr_eval`` sandboxed expressions."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.safe_expr import (  # noqa: E402
    SAFE_FUNCTIONS,
    ExprError,
    SafeEvaluator,
    evaluate,
)


def test_arithmetic_and_precedence():
    assert evaluate("1 + 2 * 3") == 7
    assert evaluate("(1 + 2) * 3") == 9
    assert evaluate("7 / 2") == 3.5
    assert evaluate("7 // 2") == 3
    assert evaluate("7 % 2") == 1
    assert evaluate("2 ** 10") == 1024
    assert evaluate("-2 ** 2") == -4
    assert evaluate("-(2 ** 2)") == -4
    assert evaluate("+5") == 5
    assert evaluate("True + True") == 2
    assert evaluate("1_000 + 2") == 1002


def test_variables_comparisons_and_boolean_logic():
    row = {"price": 12.5, "qty": 3, "name": "widget", "tags": ["a", "b"]}
    assert evaluate("price * qty", row) == 37.5
    assert evaluate("qty > 0 and price < 20", row) is True
    assert evaluate("qty == 0 or name == 'widget'", row) is True
    assert evaluate("not qty", row) is False
    assert evaluate("1 < qty < 10", row) is True
    assert evaluate("name in tags", {"name": "a", "tags": ["a"]}) is True
    assert evaluate("'z' not in tags", row) is True
    assert evaluate("price * qty if qty > 0 else 0", row) == 37.5
    assert evaluate("0 if qty > 5 else 1", row) == 1


def test_literals_subscripts_and_slices():
    data = {"items": [10, 20, 30, 40], "meta": {"a": 1, "b": 2}}
    assert evaluate("[1, 2, 3]") == [1, 2, 3]
    assert evaluate("(1, 2) + (3,)") == (1, 2, 3)
    assert evaluate("{'x': 1, 'y': 2}") == {"x": 1, "y": 2}
    assert evaluate("{1, 2, 2}") == {1, 2}
    assert evaluate("items[0] + items[-1]", data) == 50
    assert evaluate("items[1:3]", data) == [20, 30]
    assert evaluate("items[::-1]", data) == [40, 30, 20, 10]
    assert evaluate("meta['a'] + meta['b']", data) == 3
    assert evaluate("'hello'[1:4]") == "ell"
    assert evaluate("None is None") is True
    assert evaluate("'a' + 'b'") == "ab"
    assert evaluate("'ha' * 3") == "hahaha"


def test_whitelisted_functions():
    assert evaluate("abs(-4)") == 4
    assert evaluate("min(3, 1, 2)") == 1
    assert evaluate("max([3, 1, 2])") == 3
    assert evaluate("sum(range(5))") == 10
    assert evaluate("len('abcd')") == 4
    assert evaluate("round(2.567, 2)") == 2.57
    assert evaluate("int('42') + float('0.5')") == 42.5
    assert evaluate("str(12)") == "12"
    assert evaluate("bool(0)") is False
    assert evaluate("any([False, True])") is True
    assert evaluate("all([True, False])") is False
    assert evaluate("sorted([3, 1, 2])") == [1, 2, 3]
    assert evaluate("sorted([3, 1, 2], reverse=True)") == [3, 2, 1]
    assert evaluate("pi") == pytest.approx(3.141592653589793)
    assert evaluate("abs(pi - 3) < 0.2") is True
    assert "abs" in SAFE_FUNCTIONS and "open" not in SAFE_FUNCTIONS


def test_custom_functions_and_reuse():
    evaluator = SafeEvaluator(functions={"double": lambda value: value * 2})
    compiled = evaluator.compile("double(x) + 1")
    assert evaluator.evaluate(compiled, {"x": 4}) == 9
    assert evaluator.evaluate(compiled, {"x": 10}) == 21
    assert evaluator.evaluate("double(price)", {"price": 2.5}) == 5.0
    with pytest.raises(ExprError) as error:
        evaluate("danger()", {"danger": lambda: 1})
    assert error.value.code == "unknown_function"


def test_unsafe_constructs_are_rejected():
    cases = {
        "__import__('os')": "unknown_function",
        "open('/etc/passwd')": "unknown_function",
        "eval('1 + 1')": "unknown_function",
        "exec('print(1)')": "unknown_function",
        "globals()": "unknown_function",
        "getattr(1, 'real')": "unknown_function",
        "().__class__": "unsupported",
        "[].__class__.__bases__": "unsupported",
        "[x for x in [1, 2]]": "unsupported",
        "{x: 1 for x in [1]}": "unsupported",
        "lambda: 1": "unsupported",
        "f'{1}'": "unsupported",
        "(x := 1)": "unsupported",
        "lambda x: x": "unsupported",
        "max(*[1, 2])": "unsupported",
        "abs(**{'x': 1})": "unsupported",
        "__builtins__": "unsupported",
    }
    for expression, code in cases.items():
        with pytest.raises(ExprError) as error:
            evaluate(expression)
        assert error.value.code == code, (expression, error.value.code)
    with pytest.raises(ExprError):
        evaluate("import os")


def test_resource_limits():
    with pytest.raises(ExprError) as error:
        evaluate("10 ** 100000")
    assert error.value.code == "limit"
    with pytest.raises(ExprError):
        evaluate("'x' * 1000000")
    with pytest.raises(ExprError):
        evaluate("[1] * 1000000")
    with pytest.raises(ExprError):
        evaluate("range(1000000)")
    with pytest.raises(ExprError) as error:
        evaluate("1 + " * 6000 + "1")
    assert error.value.code in ("limit", "syntax")
    with pytest.raises(ExprError) as error:
        evaluate("abs(" * 120 + "1" + ")" * 120)
    assert error.value.code == "limit"
    tiny = SafeEvaluator(max_nodes=10)
    with pytest.raises(ExprError) as error:
        tiny.evaluate("1 + 2 + 3 + 4 + 5")
    assert error.value.code == "limit"
    small_power = SafeEvaluator(max_exponent=8)
    assert small_power.evaluate("2 ** 8") == 256
    with pytest.raises(ExprError):
        small_power.evaluate("2 ** 9")


def test_runtime_errors_are_typed():
    with pytest.raises(ExprError) as error:
        evaluate("1 / 0")
    assert error.value.code == "runtime"
    with pytest.raises(ExprError) as error:
        evaluate("missing + 1")
    assert error.value.code == "unknown_name"
    with pytest.raises(ExprError) as error:
        evaluate("len(5)")
    assert error.value.code == "runtime"
    with pytest.raises(ExprError) as error:
        evaluate("sorted(5)")
    assert error.value.code == "type"
    with pytest.raises(ExprError) as error:
        evaluate("")
    assert error.value.code == "syntax"
    with pytest.raises(ExprError) as error:
        evaluate("1 +")
    assert error.value.code == "syntax"
    with pytest.raises(ExprError) as error:
        evaluate(42)
    assert error.value.code == "type"


def test_evaluator_configuration_validation():
    with pytest.raises(ExprError):
        SafeEvaluator(functions={"bad": 3})
    with pytest.raises(ExprError):
        SafeEvaluator(functions={"__x": lambda: 1})
    evaluator = SafeEvaluator(constants={"answer": 42})
    assert evaluator.evaluate("answer + 1") == 43
    with pytest.raises(ExprError) as error:
        evaluator.evaluate("y")
    assert error.value.code == "unknown_name"


def test_filter_expression_workflow():
    rows = [{"name": "a", "score": 9}, {"name": "b", "score": 4}, {"name": "c", "score": 7}]
    evaluator = SafeEvaluator()
    compiled = evaluator.compile("score >= 7 and name != 'a'")
    kept = [row["name"] for row in rows if evaluator.evaluate(compiled, row)]
    assert kept == ["c"]
    total = sum(evaluator.evaluate("score * 2", row) for row in rows)
    assert total == 40


def main() -> None:
    checks = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for check in checks:
        check()
    print("WHISP-459 SAFE_EXPR TESTS PASSED (%d tests)" % len(checks))


if __name__ == "__main__":
    main()

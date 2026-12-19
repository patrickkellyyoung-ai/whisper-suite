"""Run the real Whisper calculator through the function-capable VM."""
from __future__ import annotations

import builtins
import contextlib
import io
from pathlib import Path
from unittest.mock import patch

from whisper_lang.frontend.parser import parse_program
from whisper_lang.vm.interpreter import WhisperInterpreter


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "calculator.wh"


def run_contract() -> str:
    module = parse_program(SOURCE.read_text(encoding="utf-8"))
    interpreter = WhisperInterpreter(module)
    cases = [(7, "+", 5, 12), (7, "-", 5, 2), (7, "*", 5, 35), (7, "/", 2, 3.5),
             (7, "%", 5, 2), (2, "^", 5, 32)]
    for left, operator, right, expected in cases:
        assert interpreter.call("apply", [left, operator, right]) == expected

    output = io.StringIO()
    answers = iter(["7", "+", "5"])
    with patch.object(builtins, "input", side_effect=lambda prompt="": next(answers)), contextlib.redirect_stdout(output):
        assert interpreter.call("main", []) == 0
    assert output.getvalue().strip() == "12.0"

    try:
        interpreter.call("apply", [1, "?", 2])
    except KeyError:
        pass
    else:
        raise AssertionError("unsupported operators must fail instead of returning a fake value")
    try:
        interpreter.call("apply", [1, "/", 0])
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("division by zero must fail")
    return "WHISP-166 PASS"


def test_calculator_operators_interactive_flow_and_errors():
    assert run_contract() == "WHISP-166 PASS"


def main() -> int:
    print(run_contract())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

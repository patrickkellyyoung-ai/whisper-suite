"""Semantic checks for Result constructors and `?` propagation (WHISP-037)."""
from __future__ import annotations

import sys

# The module directory contains `types.py`; when this file is executed by path,
# Python would otherwise import that module instead of the standard-library
# `types` module during startup of dataclasses/typing.
if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

from dataclasses import dataclass, field
from typing import Iterable


class ResultTypeError(ValueError):
    """Raised for malformed `Result<T, E>` type syntax."""


@dataclass(frozen=True)
class ResultType:
    ok: str
    error: str

    def __post_init__(self):
        if not self.ok.strip() or not self.error.strip():
            raise ResultTypeError("Result success and error types must be non-empty")

    def __str__(self) -> str:
        return f"Result<{self.ok}, {self.error}>"

    @classmethod
    def parse(cls, value: str | "ResultType") -> "ResultType | None":
        if isinstance(value, cls):
            return value
        text = str(value).strip()
        if not text.startswith("Result<") or not text.endswith(">"):
            return None
        inner = text[len("Result<"):-1]
        depth = 0
        split_at = None
        for index, char in enumerate(inner):
            if char == "<":
                depth += 1
            elif char == ">":
                depth -= 1
                if depth < 0:
                    raise ResultTypeError(f"unbalanced Result type: {text}")
            elif char == "," and depth == 0:
                if split_at is not None:
                    raise ResultTypeError(f"Result expects exactly two types: {text}")
                split_at = index
        if depth != 0 or split_at is None:
            raise ResultTypeError(f"malformed Result type: {text}")
        return cls(inner[:split_at].strip(), inner[split_at + 1:].strip())


@dataclass(frozen=True)
class ResultDiagnostic:
    code: str
    message: str
    function: str = ""
    line: int = 1
    col: int = 1


@dataclass(frozen=True)
class ResultOperation:
    """Typed semantic operation found while checking a function body."""
    kind: str
    value_type: str
    variant: str = ""
    line: int = 1
    col: int = 1


@dataclass(frozen=True)
class FunctionResultContext:
    name: str
    return_type: str
    operations: tuple[ResultOperation, ...] = field(default_factory=tuple)


class ResultChecker:
    """Validate `Ok`/`Error` payload types and `?` error propagation.

    The front-end's typed pass supplies operations after expression inference.
    Result expressions are represented as `Result<T, E>` strings or `ResultType`
    values, matching the language's existing semantic type naming convention.
    """

    def __init__(self):
        self.diagnostics: list[ResultDiagnostic] = []

    def _report(self, code: str, message: str, *, function: str = "",
                line: int = 1, col: int = 1) -> ResultDiagnostic:
        diagnostic = ResultDiagnostic(code, message, function, line, col)
        self.diagnostics.append(diagnostic)
        return diagnostic

    def check_constructor(self, variant: str, payload_type: str,
                          expected_type: str | ResultType, *, function: str = "",
                          line: int = 1, col: int = 1) -> list[ResultDiagnostic]:
        """Check an `Ok(value)` or `Error(value)` payload against its Result type."""
        expected = ResultType.parse(expected_type)
        if expected is None:
            return [self._report("E_RESULT_CONSTRUCTOR_CONTEXT",
                                 f"{variant} constructor requires an expected Result<T, E> type",
                                 function=function, line=line, col=col)]
        normalized = variant.casefold()
        if normalized not in {"ok", "error"}:
            return [self._report("E_RESULT_VARIANT", f"unknown Result constructor {variant!r}",
                                 function=function, line=line, col=col)]
        wanted = expected.ok if normalized == "ok" else expected.error
        if payload_type.strip() != wanted:
            label = "success" if normalized == "ok" else "error"
            return [self._report("E_RESULT_PAYLOAD_TYPE",
                                 f"{variant} payload has type {payload_type}, expected {label} type {wanted}",
                                 function=function, line=line, col=col)]
        return []

    def check_propagation(self, operand_type: str | ResultType,
                          function_return_type: str | ResultType, *, function: str = "",
                          line: int = 1, col: int = 1) -> list[ResultDiagnostic]:
        """Check that `operand?` can return its error from the containing function."""
        operand = ResultType.parse(operand_type)
        enclosing = ResultType.parse(function_return_type)
        if operand is None:
            return [self._report("E_TRY_NON_RESULT_OPERAND",
                                 f"`?` requires a Result operand, got {operand_type}",
                                 function=function, line=line, col=col)]
        if enclosing is None:
            return [self._report("E_TRY_NON_RESULT_RETURN",
                                 f"`?` propagation is only valid in a Result-returning function; {function_return_type} does not return Result",
                                 function=function, line=line, col=col)]
        if operand.error != enclosing.error:
            return [self._report("E_TRY_ERROR_TYPE",
                                 f"cannot propagate {operand.error} from `{operand_type}` into `{enclosing}` (expected error type {enclosing.error})",
                                 function=function, line=line, col=col)]
        return []

    def check_function(self, function: FunctionResultContext) -> list[ResultDiagnostic]:
        """Check typed Result constructor/try operations in one function."""
        before = len(self.diagnostics)
        for operation in function.operations:
            if operation.kind.casefold() in {"try", "propagate", "question"}:
                self.check_propagation(operation.value_type, function.return_type,
                                       function=function.name, line=operation.line,
                                       col=operation.col)
            elif operation.kind.casefold() in {"ok", "error", "constructor"}:
                variant = operation.variant or operation.kind
                self.check_constructor(variant, operation.value_type,
                                       function.return_type, function=function.name,
                                       line=operation.line, col=operation.col)
            else:
                self._report("E_RESULT_OPERATION", f"unknown Result operation {operation.kind!r}",
                             function=function.name, line=operation.line, col=operation.col)
        return self.diagnostics[before:]

    def check_program(self, functions: Iterable[FunctionResultContext]) -> list[ResultDiagnostic]:
        """Check all supplied function contexts, retaining diagnostics in source order."""
        self.diagnostics.clear()
        for function in functions:
            self.check_function(function)
        return list(self.diagnostics)

    @staticmethod
    def find_try_operators(source: str) -> list[tuple[int, int]]:
        """Return source positions of postfix `?` operators, ignoring comments/strings.

        This lexical helper lets a parser/HIR producer attach source locations to
        semantic `try` operations without treating punctuation in comments or
        string literals as propagation.
        """
        positions: list[tuple[int, int]] = []
        for line_no, raw in enumerate(source.splitlines(), 1):
            text = raw.split("//", 1)[0]
            quote: str | None = None
            escaped = False
            for index, char in enumerate(text, 1):
                if quote:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == quote:
                        quote = None
                    continue
                if char in {"'", '"'}:
                    quote = char
                elif char == "?":
                    positions.append((line_no, index))
        return positions


def validate_result_function(function: FunctionResultContext) -> list[ResultDiagnostic]:
    """Convenience entry point for one function's typed operations."""
    return ResultChecker().check_function(function)


__all__ = ["ResultTypeError", "ResultType", "ResultDiagnostic", "ResultOperation",
           "FunctionResultContext", "ResultChecker", "validate_result_function"]


def main() -> int:
    checker = ResultChecker()
    ok = checker.check_propagation("Result<Int, IoError>", "Result<String, IoError>")
    bad = checker.check_propagation("Result<Int, IoError>", "String", function="plain")
    if ok or not bad or bad[0].code != "E_TRY_NON_RESULT_RETURN":
        raise RuntimeError("Result checker smoke validation failed")
    print("WHISP-037_RESULTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

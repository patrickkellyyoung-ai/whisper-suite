"""WHISP-459: ``std.expr_eval`` -- safe, sandboxed math/filter expression evaluation.

Expressions are parsed with :mod:`ast` and evaluated by an explicit tree walker.  Python's
``eval``/``compile`` execution is never used, so there is no path from an expression to an
attribute, import, comprehension or arbitrary call.

Allowed syntax: literals (int/float/complex-free/str/bool/None), names bound from
``variables``, list/tuple/dict/set literals, subscripts and slices, arithmetic
``+ - * / // % **``, comparisons (including chained), ``in``/``not in``, ``and``/``or``/``not``,
``+x``/``-x`` and the conditional ``a if cond else b``.  Calls are limited to an explicit
allowlist (``abs``, ``min``, ``max``, ``sum``, ``len``, ``round``, ``int``, ``float``,
``str``, ``bool``, ``any``, ``all``, ``sorted``, ``range``) plus functions the caller passes
in; attribute calls, keyword arguments and star-arguments are rejected.

Resource limits guard against accidental DoS: expression length, AST node count, nesting
depth, exponent size, sequence repetition and ``range`` length.  Errors raise ``ExprError``
with a code (``syntax``, ``unsupported``, ``unknown_name``, ``unknown_function``, ``limit``,
``runtime``, ``type``).
"""
from __future__ import annotations

import ast
import math
from typing import Any, Mapping

__all__ = ["ExprError", "SafeEvaluator", "evaluate", "SAFE_FUNCTIONS"]

_MAX_LENGTH = 10_000
_MAX_NODES = 1_000
_MAX_DEPTH = 100
_MAX_EXPONENT = 10_000
_MAX_SEQUENCE = 100_000


class ExprError(ValueError):
    """A rejected or failing expression."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return "%s: %s" % (self.code, self.message)


SAFE_FUNCTIONS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "round": round,
    "int": int, "float": float, "str": str, "bool": bool, "any": any, "all": all,
    "sorted": sorted, "range": range,
}

_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
    ast.Not: lambda a: not a,
}
_COMPARE_OPS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: lambda a, b: a is b,
    ast.IsNot: lambda a, b: a is not b,
}
_ALLOWED_NODES = (
    ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp, ast.BoolOp,
    ast.And, ast.Or, ast.Compare, ast.IfExp, ast.Call, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.keyword,
) + tuple(_BIN_OPS) + tuple(_UNARY_OPS) + tuple(_COMPARE_OPS)


class SafeEvaluator:
    """Compile an expression once, then evaluate it against many variable maps."""

    def __init__(self, functions: Mapping[str, Any] | None = None,
                 constants: Mapping[str, Any] | None = None, *, max_length: int = _MAX_LENGTH,
                 max_nodes: int = _MAX_NODES, max_depth: int = _MAX_DEPTH,
                 max_exponent: int = _MAX_EXPONENT,
                 max_sequence: int = _MAX_SEQUENCE) -> None:
        self.functions = dict(SAFE_FUNCTIONS)
        for name, func in (functions or {}).items():
            if not isinstance(name, str) or not callable(func):
                raise ExprError("type", "custom functions must map names to callables")
            if name.startswith("__"):
                raise ExprError("unsupported", "cannot register dunder function %r" % name)
            self.functions[name] = func
        self.constants = {"pi": math.pi, "e": math.e, "tau": math.tau,
                          "inf": math.inf, "nan": math.nan}
        self.constants.update(constants or {})
        self.max_length = max_length
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self.max_exponent = max_exponent
        self.max_sequence = max_sequence

    # -- compilation --------------------------------------------------------
    def compile(self, expression: str) -> ast.Expression:
        """Parse and validate an expression string."""
        if not isinstance(expression, str):
            raise ExprError("type", "expression must be a string")
        if not expression.strip():
            raise ExprError("syntax", "expression is empty")
        if len(expression) > self.max_length:
            raise ExprError("limit", "expression exceeds %d characters" % self.max_length)
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise ExprError("syntax", "invalid syntax: %s" % exc.msg)
        nodes = 0
        for node in ast.walk(tree):
            nodes += 1
            if nodes > self.max_nodes:
                raise ExprError("limit", "expression exceeds %d AST nodes" % self.max_nodes)
        self._validate(tree.body, 1)
        return tree

    def _validate(self, node: ast.AST, depth: int) -> None:
        if depth > self.max_depth:
            raise ExprError("limit", "expression nesting exceeds %d levels" % self.max_depth)
        if not isinstance(node, _ALLOWED_NODES):
            raise ExprError("unsupported", "%s is not allowed in expressions"
                            % type(node).__name__)
        if isinstance(node, ast.Name):
            if not isinstance(node.id, str) or node.id.startswith("__"):
                raise ExprError("unsupported", "private names are not accessible")
            return
        if isinstance(node, ast.Constant):
            if isinstance(node.value, complex):
                raise ExprError("unsupported", "complex literals are not supported")
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ExprError("unsupported", "only direct function calls are allowed")
            if node.func.id not in self.functions:
                raise ExprError("unknown_function", "function %r is not allowed" % node.func.id)
            if any(keyword.arg is None for keyword in node.keywords):
                raise ExprError("unsupported", "**kwargs are not allowed")
            if any(isinstance(arg, ast.Starred) for arg in node.args):
                raise ExprError("unsupported", "star arguments are not allowed")
            for arg in node.args:
                self._validate(arg, depth + 1)
            for keyword in node.keywords:
                self._validate(keyword.value, depth + 1)
            return
        if isinstance(node, ast.Subscript):
            self._validate(node.value, depth + 1)
            self._validate(node.slice, depth + 1)
            return
        if isinstance(node, ast.Slice):
            for part in (node.lower, node.upper, node.step):
                if part is not None:
                    self._validate(part, depth + 1)
            return
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if key is None:
                    raise ExprError("unsupported", "dictionary unpacking is not allowed")
                self._validate(key, depth + 1)
                self._validate(value, depth + 1)
            return
        for child in ast.iter_child_nodes(node):
            self._validate(child, depth + 1)

    # -- evaluation ---------------------------------------------------------
    def evaluate(self, expression: Any, variables: Mapping[str, Any] | None = None) -> Any:
        """Evaluate a string or a tree returned by :meth:`compile`."""
        tree = self.compile(expression) if isinstance(expression, str) else expression
        if not isinstance(tree, ast.Expression):
            raise ExprError("type", "expected an expression tree")
        environment = dict(variables or {})
        try:
            return self._eval(tree.body, environment)
        except ExprError:
            raise
        except ZeroDivisionError:
            raise ExprError("runtime", "division by zero")
        except (TypeError, ValueError, OverflowError, MemoryError) as exc:
            raise ExprError("runtime", "%s: %s" % (type(exc).__name__, exc))

    def _eval(self, node: ast.AST, env: dict[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in self.constants:
                return self.constants[node.id]
            raise ExprError("unknown_name", "unknown name %r" % node.id)
        if isinstance(node, ast.List):
            return [self._eval(item, env) for item in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval(item, env) for item in node.elts)
        if isinstance(node, ast.Set):
            return {self._eval(item, env) for item in node.elts}
        if isinstance(node, ast.Dict):
            return {self._eval(key, env): self._eval(value, env)
                    for key, value in zip(node.keys, node.values)}
        if isinstance(node, ast.BinOp):
            operator = _BIN_OPS[type(node.op)]
            left = self._eval(node.left, env)
            right = self._eval(node.right, env)
            if isinstance(node.op, ast.Pow):
                self._guard_power(left, right)
            if isinstance(node.op, ast.Mult):
                self._guard_repeat(left, right)
            return operator(left, right)
        if isinstance(node, ast.UnaryOp):
            return _UNARY_OPS[type(node.op)](self._eval(node.operand, env))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                result = True
                for value in node.values:
                    result = self._eval(value, env)
                    if not result:
                        return result
                return result
            result = False
            for value in node.values:
                result = self._eval(value, env)
                if result:
                    return result
            return result
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, env)
            for operator, comparator in zip(node.ops, node.comparators):
                right = self._eval(comparator, env)
                if not _COMPARE_OPS[type(operator)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self._eval(node.body if self._eval(node.test, env) else node.orelse, env)
        if isinstance(node, ast.Subscript):
            target = self._eval(node.value, env)
            if isinstance(node.slice, ast.Slice):
                key = slice(
                    self._eval(node.slice.lower, env) if node.slice.lower is not None else None,
                    self._eval(node.slice.upper, env) if node.slice.upper is not None else None,
                    self._eval(node.slice.step, env) if node.slice.step is not None else None,
                )
            else:
                key = self._eval(node.slice, env)
            return target[key]
        if isinstance(node, ast.Call):
            name = node.func.id
            func = self.functions[name]
            args = [self._eval(arg, env) for arg in node.args]
            keywords = {keyword.arg: self._eval(keyword.value, env)
                        for keyword in node.keywords}
            if name == "range":
                self._guard_range(args)
            if name == "sorted" and args \
                    and not isinstance(args[0], (list, tuple, str, dict, set)):
                raise ExprError("type", "sorted() needs a sequence")
            return func(*args, **keywords)
        raise ExprError("unsupported", "%s is not allowed" % type(node).__name__)

    def _guard_power(self, base: Any, exponent: Any) -> None:
        if isinstance(exponent, bool) or not isinstance(exponent, (int, float)):
            return
        if abs(exponent) > self.max_exponent:
            raise ExprError("limit", "exponent magnitude exceeds %d" % self.max_exponent)
        if isinstance(base, int) and abs(base) > 1 and isinstance(exponent, int) \
                and exponent > 64 and abs(base).bit_length() * exponent > self.max_exponent * 8:
            raise ExprError("limit", "result of ** would be unreasonably large")

    def _guard_repeat(self, left: Any, right: Any) -> None:
        sequence, count = (left, right) if isinstance(left, (str, list, tuple)) else (right, left)
        if isinstance(sequence, (str, list, tuple)) and isinstance(count, int) \
                and not isinstance(count, bool) and count > self.max_sequence:
            raise ExprError("limit", "sequence repetition exceeds %d" % self.max_sequence)

    def _guard_range(self, args: list[Any]) -> None:
        if not 1 <= len(args) <= 3:
            raise ExprError("type", "range() takes 1 to 3 arguments")
        for value in args:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ExprError("type", "range() arguments must be integers")
            if abs(value) > self.max_sequence:
                raise ExprError("limit", "range() argument exceeds %d" % self.max_sequence)
        if len(range(*args)) > self.max_sequence:
            raise ExprError("limit", "range() length exceeds %d" % self.max_sequence)


def evaluate(expression: str, variables: Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
    """One-shot ``SafeEvaluator(...).evaluate(expression, variables)``."""
    return SafeEvaluator(**kwargs).evaluate(expression, variables)


def main() -> None:
    evaluator = SafeEvaluator(functions={"double": lambda value: value * 2})
    row = {"price": 12.5, "qty": 3, "name": "widget"}
    total = evaluator.evaluate("price * qty if qty > 0 else 0", row)
    if total != 37.5:
        raise SystemExit("arithmetic failed: %r" % total)
    if evaluator.evaluate("double(qty) + len(name)", row) != 12:
        raise SystemExit("function call failed")
    for expression in ("__import__('os')", "().__class__", "[x for x in range(3)]",
                       "open('/etc/passwd')", "lambda: 1"):
        try:
            evaluator.evaluate(expression, row)
        except ExprError:
            continue
        raise SystemExit("unsafe expression was accepted: %s" % expression)
    print("WHISP-459 SAFE_EXPR OK: arithmetic, custom function and 5 unsafe rejections")


if __name__ == "__main__":
    main()

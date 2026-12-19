"""Automated Python-to-Whisper (`.py` -> `.wh`) transpiler assistant.

Part of Whisper Lang v2.0 Pillar 3: Swarm Default `.wh` Tooling.
Translates a deterministic, explicit subset of Python source into Whisper code
using Python's own ``ast`` module. Never executes the Python input. Raises
``TranslationError`` (line-aware) for constructs that have no supported
Whisper equivalent, so the translator never silently changes meaning.

Public API:
    translate_source(source, *, filename="<python>") -> str
    translate_file(source, output=None) -> Path
    main(argv=None) -> int
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from typing import Iterable

__all__ = [
    "TranslationError",
    "translate_source",
    "translate_file",
    "main",
]


class TranslationError(ValueError):
    """Line-aware error raised when a Python construct cannot be translated."""

    def __init__(self, message: str, node: ast.AST | None = None):
        line = getattr(node, "lineno", None)
        super().__init__(f"line {line}: {message}" if line else message)
        self.line = line


_TYPE_MAP = {
    "int": "i64",
    "float": "f64",
    "str": "String",
    "bool": "bool",
    "None": "Unit",
    "NoneType": "Unit",
    "list": "List",
    "dict": "Map",
}


class _Translator:
    def __init__(self):
        self.lines: list[str] = []
        self.indent = 0
        self.scopes: list[set[str]] = [set()]

    def emit(self, text: str = "") -> None:
        self.lines.append("    " * self.indent + text if text else "")

    def block(self, body: list[ast.stmt], *, new_scope: bool = False,
              predeclared: Iterable[str] = ()) -> None:
        if not body:
            raise TranslationError(
                "empty blocks are not representable; add a real body", None)
        if new_scope:
            self.scopes.append(set(predeclared))
        self.indent += 1
        for stmt in body:
            self.statement(stmt)
        self.indent -= 1
        if new_scope:
            self.scopes.pop()

    def statement(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                self.emit("# " + node.value.value.replace("\n", " "))
            else:
                self.emit(self.expr(node.value))
        elif isinstance(node, ast.FunctionDef):
            if node.decorator_list or node.type_comment:
                raise TranslationError(
                    "decorators and type comments are not supported", node)
            args = []
            if (node.args.vararg or node.args.kwarg or node.args.kwonlyargs
                    or node.args.posonlyargs or node.args.defaults):
                raise TranslationError(
                    "variadic, keyword-only, positional-only, and default "
                    "arguments are not supported", node)
            for arg in node.args.args:
                args.append(arg.arg + (f": {self.annotation(arg.annotation)}"
                                       if arg.annotation else ""))
            ret = f" -> {self.annotation(node.returns)}" if node.returns else ""
            self.emit(f"fn {node.name}({', '.join(args)}){ret}:")
            self.block(node.body, new_scope=True,
                       predeclared=(arg.arg for arg in node.args.args))
        elif isinstance(node, ast.Assign):
            if len(node.targets) != 1:
                raise TranslationError(
                    "chained assignments are not supported", node)
            name = self.target(node.targets[0], node)
            self.emit(f"{name} = {self.expr(node.value)}")
        elif isinstance(node, ast.AnnAssign):
            if node.value is None:
                raise TranslationError(
                    "declarations without an initial value are not supported",
                    node)
            name = self.target(node.target, node)
            self.emit(f"{name}: {self.annotation(node.annotation)} = "
                      f"{self.expr(node.value)}")
        elif isinstance(node, ast.AugAssign):
            target = self.expr(node.target)
            op = self.operator(node.op, node)
            self.emit(f"{target} {op}= {self.expr(node.value)}")
        elif isinstance(node, ast.Return):
            self.emit("return" if node.value is None
                      else f"return {self.expr(node.value)}")
        elif isinstance(node, ast.If):
            self.if_statement(node)
        elif isinstance(node, ast.For):
            if node.orelse or not isinstance(node.target, ast.Name):
                raise TranslationError(
                    "for-else and destructuring loop targets are not supported",
                    node)
            self.scopes[-1].add(node.target.id)
            self.emit(f"for {node.target.id} in {self.expr(node.iter)}:")
            self.block(node.body)
        elif isinstance(node, ast.While):
            if node.orelse:
                raise TranslationError("while-else is not supported", node)
            self.emit(f"while {self.expr(node.test)}:")
            self.block(node.body)
        elif isinstance(node, ast.Break):
            self.emit("break")
        elif isinstance(node, ast.Continue):
            self.emit("continue")
        elif isinstance(node, ast.Pass):
            raise TranslationError(
                "pass has no executable Whisper equivalent", node)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    raise TranslationError("import aliases are not supported",
                                           node)
                self.emit(f"pyimport {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise TranslationError("relative imports are not supported",
                                       node)
            names = ", ".join(alias.name for alias in node.names)
            if any(alias.asname for alias in node.names):
                raise TranslationError("import aliases are not supported",
                                       node)
            self.emit(f"from {node.module} import {names}")
        else:
            raise TranslationError(
                f"unsupported Python statement {type(node).__name__}", node)

    def if_statement(self, node: ast.If, keyword: str = "if") -> None:
        self.emit(f"{keyword} {self.expr(node.test)}:")
        self.block(node.body)
        if not node.orelse:
            return
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            self.if_statement(node.orelse[0], "elif")
        else:
            self.emit("else:")
            self.block(node.orelse)

    def target(self, node: ast.expr, origin: ast.AST) -> str:
        if not isinstance(node, ast.Name):
            raise TranslationError(
                "only simple variable assignments are supported", origin)
        name = node.id
        if name not in self.scopes[-1]:
            self.scopes[-1].add(name)
            return "let " + name
        return name

    def annotation(self, node: ast.expr | None) -> str:
        if node is None:
            return ""
        if isinstance(node, ast.Name):
            return _TYPE_MAP.get(node.id, node.id)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            base = _TYPE_MAP.get(node.value.id, node.value.id)
            item = self.annotation(node.slice)
            return f"{base}<{item}>"
        if isinstance(node, ast.Constant) and node.value is None:
            return "Unit"
        raise TranslationError("unsupported type annotation", node)

    def expr(self, node: ast.expr) -> str:
        if isinstance(node, ast.Constant):
            if node.value is None:
                return "none"
            if node.value is True:
                return "true"
            if node.value is False:
                return "false"
            if isinstance(node.value, (str, int, float)):
                return repr(node.value)
            raise TranslationError(f"unsupported constant {node.value!r}", node)
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.BinOp):
            return (f"({self.expr(node.left)} {self.operator(node.op, node)} "
                    f"{self.expr(node.right)})")
        if isinstance(node, ast.UnaryOp):
            op = {ast.USub: "-", ast.UAdd: "+", ast.Not: "not "}.get(
                type(node.op))
            if op is None:
                raise TranslationError("unsupported unary operator", node)
            return f"({op}{self.expr(node.operand)})"
        if isinstance(node, ast.BoolOp):
            op = {ast.And: "and", ast.Or: "or"}.get(type(node.op))
            return "(" + f" {op} ".join(self.expr(v) for v in node.values) + ")"
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise TranslationError("chained comparisons are not supported",
                                       node)
            op = self.operator(node.ops[0], node)
            return (f"({self.expr(node.left)} {op} "
                    f"{self.expr(node.comparators[0])})")
        if isinstance(node, ast.Call):
            if any(isinstance(a, ast.Starred) for a in node.args):
                raise TranslationError("star arguments are not supported", node)
            if any(k.arg is None for k in node.keywords):
                raise TranslationError("keyword expansion is not supported",
                                       node)
            args = [self.expr(a) for a in node.args]
            args.extend(f"{k.arg}={self.expr(k.value)}" for k in node.keywords)
            return f"{self.expr(node.func)}({', '.join(args)})"
        if isinstance(node, ast.Attribute):
            return f"{self.expr(node.value)}.{node.attr}"
        if isinstance(node, ast.Subscript):
            return f"{self.expr(node.value)}[{self.expr(node.slice)}]"
        if isinstance(node, ast.List):
            return "[" + ", ".join(self.expr(x) for x in node.elts) + "]"
        if isinstance(node, ast.Dict):
            return ("{" + ", ".join(
                f"{self.expr(k)}: {self.expr(v)}"
                for k, v in zip(node.keys, node.values)) + "}")
        if isinstance(node, ast.IfExp):
            raise TranslationError(
                "conditional expressions are not supported", node)
        if isinstance(node, ast.JoinedStr):
            chunks = []
            for value in node.values:
                if isinstance(value, ast.Constant):
                    literal = (str(value.value).replace("\\", "\\\\")
                               .replace('"', '\\"'))
                    literal = literal.replace("{", "{{").replace("}", "}}")
                    literal = literal.replace("\n", "\\n")
                    chunks.append(literal)
                elif isinstance(value, ast.FormattedValue):
                    if value.conversion != -1 or value.format_spec is not None:
                        raise TranslationError(
                            "f-string conversions and format specs are not "
                            "supported", value)
                    chunks.append("{" + self.expr(value.value) + "}")
                else:
                    raise TranslationError(
                        "unsupported f-string component", value)
            return '"' + "".join(chunks) + '"'
        if isinstance(node, ast.Tuple):
            raise TranslationError(
                "tuple literals are not supported by this transpiler", node)
        raise TranslationError(
            f"unsupported Python expression {type(node).__name__}", node)

    @staticmethod
    def operator(node: ast.AST, origin: ast.AST) -> str:
        ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
               ast.FloorDiv: "//", ast.Mod: "%", ast.Pow: "**",
               ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<",
               ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
               ast.Is: "==", ast.IsNot: "!="}
        op = ops.get(type(node))
        if op is None:
            raise TranslationError(
                f"unsupported Python operator {type(node).__name__}", origin)
        return op


def translate_source(source: str, *, filename: str = "<python>") -> str:
    """Translate Python source into Whisper code or raise a line-aware error."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise TranslationError(exc.msg, _SyntaxNode(exc.lineno)) from exc
    translator = _Translator()
    for stmt in tree.body:
        translator.statement(stmt)
    return "\n".join(translator.lines) + ("\n" if translator.lines else "")


class _SyntaxNode:
    def __init__(self, lineno):
        self.lineno = lineno


def translate_file(source: str | Path, output: str | Path | None = None) -> Path:
    """Translate a Python file into a Whisper file and write it to disk."""
    source_path = Path(source)
    target = Path(output) if output is not None else source_path.with_suffix(".wh")
    translated = translate_source(source_path.read_text(encoding="utf-8"),
                                  filename=str(source_path))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(translated, encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="py2wh-transpile",
        description="Translate supported Python source to Whisper (.wh)")
    parser.add_argument("file")
    parser.add_argument("-o", "--output")
    args = parser.parse_args(argv)
    try:
        target = translate_file(args.file, args.output)
    except (OSError, TranslationError) as exc:
        print(f"py2wh-transpile: {exc}", file=sys.stderr)
        return 1
    print(f"translated {args.file} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

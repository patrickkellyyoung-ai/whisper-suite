"""Conservative opt-in dead-function elimination for parsed Whisper and WIR."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import sys
from typing import Generic, TypeVar

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.parser import ExprStmt, ImportStmt, ModuleAST, ReturnStmt, parse_program
from whisper_lang.frontend.stmt_parser import AssignStmt, VarDeclStmt
from whisper_lang.ir.wir import Module as WIRModule, Operand

M = TypeVar("M", ModuleAST, WIRModule)
_LOG = logging.getLogger(__name__)
_BUILTINS = {"print", "len", "abs", "min", "max", "sum", "int", "float", "str",
             "bool", "round", "range", "enumerate", "zip", "list", "dict", "tuple",
             "set", "sorted"}


@dataclass(frozen=True)
class DCEReport(Generic[M]):
    module: M
    kept: tuple[str, ...]
    removed: tuple[str, ...]
    reasons: tuple[str, ...]


def _roots(names, entrypoints, exports):
    if isinstance(entrypoints, str) or isinstance(exports, str):
        raise TypeError("entrypoints and exports must be collections of function names")
    roots = set(("main",) if "main" in names else names) if entrypoints is None else set(entrypoints)
    roots.update(exports)
    missing = roots - names
    if missing:
        raise ValueError(f"unknown DCE roots: {sorted(missing)}")
    return roots


def _reachable(graph, roots):
    kept, pending = set(), list(roots)
    while pending:
        name = pending.pop()
        if name not in kept:
            kept.add(name)
            pending.extend(graph[name] - kept)
    return kept


def _expressions(statements):
    for statement in statements:
        if isinstance(statement, (ExprStmt, ReturnStmt)):
            yield statement.expr
        elif isinstance(statement, (VarDeclStmt, AssignStmt)):
            yield statement.value_expr
        elif isinstance(statement, ImportStmt):
            yield None
        else:
            raise TypeError(f"unsupported DCE statement: {type(statement).__name__}")


def _references(statements, names):
    references, reasons = set(), []
    for expression in _expressions(statements):
        if expression is None:
            reasons.append("imports can expose function references")
            continue
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError:
            reasons.append("expression outside the Python-compatible analysis subset")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in names:
                references.add(node.id)
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in names | _BUILTINS:
                    reasons.append("dynamic or external callable can expose function references")
    return references, reasons


def eliminate_functions(module: ModuleAST, *, entrypoints=None, exports=()) -> DCEReport[ModuleAST]:
    """Keep roots, exports and transitive references; never mutate the input AST.

    Dynamic/external calls, imports, struct methods or opaque expressions retain
    all functions with an explicit diagnostic, rather than guessing reachability.
    """
    if not isinstance(module, ModuleAST):
        raise TypeError("expected a parsed Whisper ModuleAST")
    names = {function.name for function in module.functions}
    if len(names) != len(module.functions):
        raise ValueError("duplicate function names")
    roots = _roots(names, entrypoints, exports)
    global_refs, reasons = _references(module.statements, names)
    roots.update(global_refs)
    graph = {}
    for function in module.functions:
        graph[function.name], opaque = _references(function.body, names)
        reasons.extend(f"{function.name}: {reason}" for reason in opaque)
    if module.structs:
        reasons.append("struct methods can reference module functions")
    if reasons:
        kept = names
        _LOG.warning("DCE retained all functions: %s", "; ".join(sorted(set(reasons))))
    else:
        kept = _reachable(graph, roots)
    result = ModuleAST(list(module.structs),
                       [function for function in module.functions if function.name in kept],
                       list(module.statements))
    return DCEReport(result, tuple(sorted(kept)), tuple(sorted(names - kept)),
                     tuple(sorted(set(reasons))))


def eliminate_source(source: str, *, entrypoints=None, exports=()) -> str:
    """Prune canonical indentation-style functions while preserving source text."""
    report = eliminate_functions(parse_program(source), entrypoints=entrypoints, exports=exports)
    removed = set(report.removed)
    lines, output = source.splitlines(keepends=True), []
    index = 0
    while index < len(lines):
        header = re.match(r"^\s*fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", lines[index])
        if header and header.group(1) in removed:
            index += 1
            while index < len(lines) and (not lines[index].strip() or lines[index][:1] in (" ", "\t")):
                index += 1
        else:
            output.append(lines[index])
            index += 1
    return "".join(output)


def eliminate_wir(module: WIRModule, *, entrypoints=None, exports=()) -> DCEReport[WIRModule]:
    """Prune direct WIR call graphs; preserve globals and indirect-call modules."""
    if not isinstance(module, WIRModule):
        raise TypeError("expected a WIR Module")
    names = set(module.functions)
    if any(name != function.name for name, function in module.functions.items()):
        raise ValueError("WIR function map keys must match function names")
    roots = _roots(names, entrypoints, exports)
    graph = {name: set() for name in names}
    reasons = ["global initializers can contain function references"] if module.globals else []
    for name, function in module.functions.items():
        for block in function.blocks:
            instructions = list(block.instructions)
            if block.terminator is not None:
                instructions.append(block.terminator)
            for instruction in instructions:
                if instruction.op == "call":
                    if not instruction.args or not isinstance(instruction.args[0], str):
                        reasons.append(f"{name}: indirect call target")
                    else:
                        target = instruction.args[0].removeprefix("@")
                        if target in names:
                            graph[name].add(target)
                        else:
                            reasons.append(f"{name}: external call target")
                elif "call" in instruction.op:
                    reasons.append(f"{name}: indirect call opcode")
                for argument in instruction.args:
                    if isinstance(argument, Operand) and argument.name.startswith("@"):
                        target = argument.name[1:]
                        if target in names:
                            graph[name].add(target)
    if reasons:
        kept = names
        _LOG.warning("WIR DCE retained all functions: %s", "; ".join(sorted(set(reasons))))
    else:
        kept = _reachable(graph, roots)
    result = WIRModule(module.name,
                       {name: function for name, function in module.functions.items() if name in kept},
                       dict(module.structs), list(module.globals))
    return DCEReport(result, tuple(sorted(kept)), tuple(sorted(names - kept)), tuple(sorted(set(reasons))))


def main() -> int:
    import pytest
    result = pytest.main([str(ROOT / "tests" / "v10" / "test_whisp_646_dce.py"), "-q"])
    if result == 0:
        print("WHISP646_DCE_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
